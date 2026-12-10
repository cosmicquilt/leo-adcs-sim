"""Creased film for the satellite's thermal blankets, found by energy minimisation.

A sheet slightly too large for its frame is squeezed between two plates. It is an irregular
triangle mesh that bends easily but hardly stretches, so it buckles, and the bending gathers
into sharp ridges that branch and run into each other. It is solved on a coarse mesh first,
then on finer ones. The sheet is larger than the panel and cropped, so folds run off the edges.

This is for looks only: the stiffnesses are chosen by eye, not measured from a real blanket,
and the attitude simulation does not use it. One sheet takes a few minutes; results are cached.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from scipy.spatial import Delaunay

STRETCH = 2500.0      # N/m, edge springs
BEND = 1.0e-6         # N m; low compared with STRETCH, which makes the ridges sharp
CONTACT = 4.0e5       # N/m^3, plates
EXCESS = 0.045        # extra film, as a fraction of length
GAP = 0.012           # m between the plates
MARGIN = 0.03         # m solved beyond each edge, then cropped
SPACINGS = (0.014, 0.007, 0.0035, 0.0021)   # m, coarse to fine meshes
ITERS = (2500, 2500, 2500, 1800)
CACHE = Path(__file__).parent / "build"


class Film:
    """Triangle mesh of a width x height sheet (metres), with its stretch and bend operators."""

    def __init__(self, width, height, spacing, rng):
        nx, ny = round(width / spacing), round(height / (spacing * 0.866))
        pts = []
        for j in range(ny + 1):
            for i in range(nx + 1):
                x, y = (i + 0.5 * (j % 2) * (0 < i < nx)) * width / nx, j * height / ny
                if 0 < i < nx and 0 < j < ny:
                    x, y = np.array([x, y]) + rng.uniform(-0.28, 0.28, 2) * spacing
                pts.append((min(max(x, 0.0), width), min(max(y, 0.0), height)))
        self.p = p = np.array(pts)
        tri = Delaunay(p).simplices
        a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
        area2 = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
        tri = tri[np.abs(area2) > 0.05 * spacing ** 2]
        n = len(p)
        half = np.concatenate([np.column_stack([tri[:, k], tri[:, (k + 1) % 3], tri[:, (k + 2) % 3]]) for k in range(3)])
        half[:, :2] = np.sort(half[:, :2], axis=1)
        half = half[np.lexsort((half[:, 1], half[:, 0]))]
        same = (half[1:, :2] == half[:-1, :2]).all(axis=1)
        first = np.concatenate([[True], ~same])
        e = half[first][:, :2]
        self.edge = e
        rows = np.arange(len(e))
        self.d = sparse.csr_matrix((np.repeat([-1.0, 1.0], len(e)), (np.tile(rows, 2), e.T.ravel())), (len(e), n))
        self.length = np.linalg.norm(p[e[:, 1]] - p[e[:, 0]], axis=1)
        self.mass = np.bincount(tri.ravel(), np.repeat(np.abs(self._area(p[tri])) / 3, 3), n)
        # bending across each interior edge (isometric bending model, Bergou et al. 2006)
        k = np.flatnonzero(same)
        i0, i1, i2, i3 = half[k, 0], half[k, 1], half[k, 2], half[k + 1, 2]

        def cot(o, s, t):
            u, v = p[s] - p[o], p[t] - p[o]
            return (u * v).sum(1) / np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])

        c1, c2, c3, c4 = cot(i0, i1, i2), cot(i0, i1, i3), cot(i1, i0, i2), cot(i1, i0, i3)
        w = np.concatenate([c3 + c4, c1 + c2, -c1 - c3, -c2 - c4])
        r = np.arange(len(k))
        self.a = (np.abs(self._area(p[np.column_stack([i0, i1, i2])]))
                  + np.abs(self._area(p[np.column_stack([i0, i1, i3])]))) / 3
        self.k = sparse.csr_matrix((w / np.tile(self.a, 4), (np.tile(r, 4), np.concatenate([i0, i1, i2, i3]))), (len(k), n))
        self.dt, self.kt = self.d.T.tocsr(), self.k.T.tocsr()

    @staticmethod
    def _area(t):
        u, v = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        return 0.5 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])

    def relax(self, x, pinned, excess, iters):
        """Lowest-energy shape near x, holding the pinned points. `excess` is per point."""
        free = ~pinned
        rest = self.length * (1 + 0.5 * (excess[self.edge[:, 0]] + excess[self.edge[:, 1]]))
        x = x.copy()

        def energy(flat):
            x[free] = flat.reshape(-1, 3)
            d = self.d @ x
            ln = np.sqrt((d * d).sum(1))
            ext = ln - rest
            s = self.k @ x
            z = x[:, 2]
            out = np.minimum(z, 0.0) + np.maximum(z - GAP, 0.0)
            e = (0.5 * STRETCH * (ext @ ext) + 0.5 * BEND * (self.a @ (s * s).sum(1))
                 + 0.5 * CONTACT * (self.mass @ out ** 2))
            g = self.dt @ ((STRETCH * ext / ln)[:, None] * d) + self.kt @ ((BEND * self.a)[:, None] * s)
            g[:, 2] += CONTACT * self.mass * out
            return e, g[free].ravel()

        r = minimize(energy, x[free].ravel(), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=iters, maxcor=10, maxfun=3 * iters))
        x[free] = r.x.reshape(-1, 3)
        return x


def _solve(width, height, seed, shape):
    rng = np.random.default_rng(seed)
    w, h = width + 2 * MARGIN, height + 2 * MARGIN
    vary = gaussian_filter(rng.standard_normal((300, 300)), 25, mode="wrap")
    vary = (vary - vary.min()) / np.ptp(vary)             # some areas are more creased than others
    prev = x = None
    for spacing, iters in zip(SPACINGS, ITERS):
        f = Film(w, h, spacing, rng)
        flat = np.column_stack([f.p, np.full(len(f.p), GAP / 2)])
        if prev is None:
            x = flat.copy()
            x[:, 2] += rng.normal(0, 0.002, len(x))
        else:
            x = LinearNDInterpolator(prev.p, x)(np.clip(f.p, 1e-9, (w - 1e-9, h - 1e-9)))
            x = np.where(np.isnan(x), flat, x)
        u, v = f.p.T
        pin = np.minimum(np.minimum(u, w - u), np.minimum(v, h - v)) < 1e-6
        x[pin] = flat[pin]
        excess = EXCESS * (0.5 + map_coordinates(vary, (f.p / (w, h))[:, ::-1].T * 299, order=1))
        x = f.relax(x, pin, excess, iters)
        prev = f
    ny, nx = shape
    v, u = np.mgrid[0:ny, 0:nx]
    q = np.column_stack([MARGIN + (u.ravel() + 0.5) / nx * width, MARGIN + (v.ravel() + 0.5) / ny * height])
    g = LinearNDInterpolator(prev.p, x)(q).reshape(ny, nx, 3)
    blur = 0.00096 * nx / width                           # about 1 mm, hides the triangles
    g = np.dstack([gaussian_filter(g[..., c], blur, mode="nearest") for c in range(3)])
    n = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.dstack([n, _openness(g[..., 2], width / nx)])


def _openness(z, pixel, reach=0.03, directions=16, steps=14):
    """Share of the sky seen from each point of the height map z (m): 1 on ridges, lower
    in the folds, where neighbouring film is in the way."""
    seen = np.zeros_like(z)
    for a in 2 * np.pi * np.arange(directions) / directions:
        horizon = np.zeros_like(z)                        # tangent of the highest obstacle
        for r in np.geomspace(1.5 * pixel, reach, steps):
            i, j = round(r * np.sin(a) / pixel), round(r * np.cos(a) / pixel)
            p = np.pad(z, ((abs(i),) * 2, (abs(j),) * 2), mode="edge")
            far = p[abs(i) + i:abs(i) + i + z.shape[0], abs(j) + j:abs(j) + j + z.shape[1]]
            horizon = np.maximum(horizon, (far - z) / (pixel * max(np.hypot(i, j), 1)))
        seen += 1 / (1 + horizon ** 2)                    # cosine-weighted: 1 - sin^2(horizon)
    return seen / directions


def sheet(width, height, seed, shape):
    """Creased width x height (m) sheet sampled on `shape` = (rows, columns) with row 0 at the
    bottom: unit normals (x right, y up, z outward), and how open each point is (0..1)."""
    key = repr((width, height, seed, shape, STRETCH, BEND, CONTACT, EXCESS, GAP, MARGIN, SPACINGS, ITERS, "open"))
    path = CACHE / f"blanket_{seed}_{hashlib.md5(key.encode()).hexdigest()[:8]}.npy"
    if not path.exists():
        print(f"solving blanket {seed} (a few minutes)", flush=True)
        CACHE.mkdir(exist_ok=True)
        np.save(path, _solve(width, height, seed, shape).astype(np.float16))
    s = np.load(path).astype(float)
    return s[..., :3], s[..., 3]


if __name__ == "__main__":                                # solve and cache the four blankets in parallel
    from concurrent.futures import ProcessPoolExecutor
    from satmodel import FOIL_PX, FOIL_SEEDS
    with ProcessPoolExecutor(4) as pool:
        for job in [pool.submit(sheet, 0.5, 0.7, s, FOIL_PX) for s in FOIL_SEEDS]:
            job.result()
