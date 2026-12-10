"""Spacecraft model for the replay: a 50 kg-class bus written as OBJ + MTL with
procedural textures (gold MLI, solar cells, white radiator).

Body axes are model axes, in metres: +z is the camera boresight (nadir in normal
pointing), the solar wings lie along +-x (the direction of flight) and turn about that
axis to face the Sun, the radiator is on the shaded +y side, and the star trackers look
out of the -z (zenith) deck. Faces carry explicit normals, so boxes shade flat and
cylinders shade smooth.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import blanket
import surfaces


# ---------------------------------------------------------------- textures

FOIL_PX = (1024, 732)   # rows, columns: a 0.7 m x 0.5 m blanket; every satellite loads its own copy
FOIL_SEEDS = (21, 22, 23, 24)


FOLDS = (0.2, 0.7, 0.15)      # solved folds kept at 20..70 % of their slope, varying over ~15 cm
BILLOWS = ((0.12, 0.06), (0.04, 0.03))   # rolling slack: feature size (m), rms slope
PILLOW = 0.010                # m: the blanket, held at its edges, puffs out this much at the middle


def _smooth01(rng, shape, metres):
    """Smooth random field, 0..1, with features about `metres` across."""
    from scipy.ndimage import gaussian_filter
    f = gaussian_filter(rng.standard_normal(shape), metres / (0.5 / shape[1]), mode="wrap")
    return (f - f.min()) / np.ptp(f)


def _billow(rng, shape, metres, rms):
    """Slopes (du, dv) of a gently rolling surface with features about `metres` across."""
    from scipy.ndimage import gaussian_filter
    h = gaussian_filter(rng.standard_normal(shape), metres / (0.5 / shape[1]), mode="wrap")
    g = np.dstack([np.gradient(h, axis=1), -np.gradient(h, axis=0)])
    return g * rms / g.std()


def _foil_sheet(seed, flat, folds):
    """Normal map and openness of one creased sheet of film. `flat` (0..1) marks taped areas.
    The solved folds are strong in some areas and faint in others, as on a real blanket, and
    lie on gentle slack and an overall puff, so reflections sweep across the panel."""
    n, openness = blanket.sheet(0.5, 0.7, seed, FOIL_PX)
    n, openness = n[::-1], openness[::-1]                              # image rows run down
    n = n / np.maximum(n[..., 2:], 0.35)                               # limit the steepest folds
    rng = np.random.default_rng(seed + 100)
    amp = folds[0] + (folds[1] - folds[0]) * _smooth01(rng, FOIL_PX, folds[2])
    slope = n[..., :2] * amp[..., None]
    for metres, rms in BILLOWS:
        slope += _billow(rng, FOIL_PX, metres, rms)
    v, u = (np.mgrid[0:FOIL_PX[0], 0:FOIL_PX[1]] + 0.5) / np.array(FOIL_PX)[:, None, None]
    slope += PILLOW * np.pi * np.dstack([np.cos(np.pi * u) * np.sin(np.pi * v) / 0.5,
                                         -np.sin(np.pi * u) * np.cos(np.pi * v) / 0.7])
    n = np.dstack([slope * (1 - 0.7 * flat)[..., None], np.ones(FOIL_PX)])
    openness = 1 - amp * (1 - openness)
    return n / np.linalg.norm(n, axis=2, keepdims=True), openness + (1 - openness) * 0.7 * flat


def _tape(xs, ys, width=0.012):
    """Mask of tape strips at the given fractions of the blanket's width and height."""
    ny, nx = FOIL_PX
    v, u = np.mgrid[0:ny, 0:nx]
    v, u = v / ny * 0.7, u / nx * 0.5
    m = np.zeros(FOIL_PX)
    for x in xs:
        m[np.abs(u - 0.5 * x) < width] = 1
    for y in ys:
        m[np.abs(v - 0.7 * y) < width] = 1
    return m


def tex_foil(path, seed, film_spec, tape_spec, seams, folds=None):
    """Blanket textures for foil_fs.glsl: how open each point is to the sky (<name>.png),
    mirror reflectance (_spec) and wrinkles (_norm). `folds` defaults to FOLDS."""
    t = _tape(*seams)
    n, openness = _foil_sheet(seed, t, folds or FOLDS)
    Image.fromarray(np.round((n * 0.5 + 0.5) * 255).astype(np.uint8)).save(path.with_name(path.stem + "_norm.png"))
    im = Image.fromarray(np.round(np.clip(openness, 0, 1) * 255).astype(np.uint8))
    im.resize((FOIL_PX[1] // 2, FOIL_PX[0] // 2), Image.LANCZOS).convert("RGB").save(path)
    t = t[::4, ::4, None]                                              # flat colours need few pixels
    rgb = np.array(film_spec, float) * (1 - t) + np.array(tape_spec, float) * t
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path.with_name(path.stem + "_spec.png"))


# ---------------------------------------------------------------- geometry

class Mesh:
    def __init__(self, plain=False):
        self.plain = plain  # leave out the bolts
        self.shift = np.zeros(2)  # moves the repeating textures, so that parts differ
        self.v, self.vt, self.vn = [], [], []
        self.faces = []  # (material, [(vi, ti, ni), ...])

    def _add(self, lst, x):
        lst.append(tuple(float(c) for c in x))
        return len(lst)  # OBJ indices are 1-based

    def quad(self, pts, normal, mat, uv=((0, 0), (1, 0), (1, 1), (0, 1)), metres=False):
        """normal: one for the whole face, or one per corner for a smooth surface. uv fills the
        face once; for repeating materials it is stretched to real size, unless already in `metres`."""
        if mat in surfaces.BODY and mat not in surfaces.FITTED:
            p, t = np.asarray(pts, float), np.asarray(uv, float)
            if not metres:
                wide = max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[3])) / max(abs(t[1, 0] - t[0, 0]), 1e-9)
                tall = np.linalg.norm(p[3] - p[0]) / max(abs(t[3, 1] - t[0, 1]), 1e-9)
                t = t * [wide, tall]
            uv = t / surfaces.TILE + self.shift
        ns = [self._add(self.vn, n) for n in normal] if np.ndim(normal) == 2 else [self._add(self.vn, normal)] * 4
        self.faces.append((mat, [(self._add(self.v, p), self._add(self.vt, t), n) for p, t, n in zip(pts, uv, ns)]))

    def _move(self, at):
        self.shift = np.array([at @ (3.7, 8.3, 5.1), at @ (6.1, 2.9, 7.7)]) % 1

    def turn(self, axis, deg, v0=0, n0=0):
        """Rotate everything added after the first v0 points and n0 normals about a line through the origin."""
        a, t = np.eye(3)["xyz".index(axis)], math.radians(deg)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
        for lst, k in ((self.v, v0), (self.vn, n0)):
            lst[k:] = [tuple(p) for p in np.array(lst[k:]) @ R.T]

    def box(self, c, half, mats):
        """mats: one material, or a dict keyed by '+x', '-x', ... (missing -> 'default')."""
        c, h = np.asarray(c, float), np.asarray(half, float)
        self._move(c)
        for axis in range(3):
            for s in (1, -1):
                u, v = [(axis + 1) % 3, (axis + 2) % 3]
                nrm = np.zeros(3)
                nrm[axis] = s
                pts = []
                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = c.copy()
                    p[axis] += s * h[axis]
                    p[u] += a * h[u]
                    p[v] += b * h[v] * s  # keeps the winding outward on both sides
                    pts.append(p)
                key = ("+" if s > 0 else "-") + "xyz"[axis]
                mat = mats if isinstance(mats, str) else mats.get(key, mats["default"])
                if mat is None:      # face drawn separately
                    continue
                self.quad(pts, nrm, mat)

    def foil(self, half, axis, s, mat, cut, steps=4):
        """Blanket over one side of the bus. The wrinkles are in the normal map; its v axis
        runs along z, with u x v outward as the shader's tangent frame needs. The upright edges
        are rounded with radius `cut`, and each blanket carries on to the middle of the corner."""
        h, hz, o = half[axis], half[2], 1 - axis
        w = half[o]
        ku, kv = (1 if (axis, s) == (0, 1) else -1), (-1 if (axis, s) == (1, -1) else 1)
        strips = [((-(w - cut), h, 0.0), (w - cut, h, 0.0))]                  # across the side: (position, height, normal angle)
        sheet = [(-(w - cut), w - cut)]                                       # and where that is on the sheet
        for e in (-1, 1):
            line = [(e * (w - cut + cut * math.sin(a)), h - cut + cut * math.cos(a), e * a)
                    for a in np.linspace(0, math.pi / 4, steps + 1)]
            on = [e * (w - cut + cut * k / steps) for k in range(steps + 1)]
            strips += list(zip(line[:-1], line[1:]))
            sheet += list(zip(on[:-1], on[1:]))
        def at(p, z):
            q = np.zeros(3)
            q[o], q[axis], q[2] = p[0], s * p[1], z
            return q
        def normal(p):
            q = np.zeros(3)
            q[o], q[axis] = math.sin(p[2]), s * math.cos(p[2])
            return q
        for (p, q), (a, b) in zip(strips, sheet):
            pts, ns = [at(p, -hz), at(q, -hz), at(q, hz), at(p, hz)], [normal(p), normal(q), normal(q), normal(p)]
            uv = [(0.5 * (1 + ku * t / w), 0.5 * (1 + kv * z / hz)) for t, z in ((a, -hz), (b, -hz), (b, hz), (a, hz))]
            if np.cross(pts[1] - pts[0], pts[3] - pts[0]) @ (ns[0] + ns[1]) < 0:
                pts, ns, uv = pts[::-1], ns[::-1], uv[::-1]
            self.quad(pts, np.array(ns), mat, uv=uv)

    def deck(self, half, s, mat, cut, steps=4):
        """Top (s = -1) or bottom (s = 1) plate, with its corners rounded like the blankets'."""
        hx, hy, hz = half
        edge = [(hy - cut + cut * math.sin(a), hx - cut + cut * math.cos(a)) for a in np.linspace(0, math.pi / 2, 2 * steps + 1)]
        rows = [(-y, x) for y, x in edge[::-1]] + edge
        for (y0, w0), (y1, w1) in zip(rows[:-1], rows[1:]):
            pts = [(-w0, y0), (w0, y0), (w1, y1), (-w1, y1)][::s]
            self.quad([np.array([x, y, s * hz]) for x, y in pts], np.array([0, 0, float(s)]), mat,
                      uv=[(0.5 + 0.5 * x / hx, 0.5 + 0.5 * s * y / hy) for x, y in pts])

    def cells(self, c, half, rng, cols=6, rows=8, tilt=0.02):
        """Solar face (-z) of a panel, one quad per cell with a slightly tilted normal, so
        cells catch the Sun one by one. The geometry itself stays flat."""
        c, h = np.asarray(c, float), np.asarray(half, float)
        for i in range(cols):
            for j in range(rows):
                uv = [(i / cols, j / rows), (i / cols, (j + 1) / rows),
                      ((i + 1) / cols, (j + 1) / rows), ((i + 1) / cols, j / rows)]
                pts = [c + [(2 * a - 1) * h[0], (2 * b - 1) * h[1], -h[2]] for a, b in uv]
                n = np.array([*rng.normal(0, tilt, 2), -1.0])
                self.quad(pts, n / np.linalg.norm(n), "solar", uv=uv)

    def tube(self, base, axis, length, r0, r1, mat, n=28, cap0=True, cap1=True, inner=None, bore=0.92):
        """Cylinder or truncated cone from `base` along `axis`; optional inner wall at `bore` times the radius."""
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        e1 = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        base = np.asarray(base, float)
        self._move(base)
        top = base + a * length
        ring = [(math.cos(2 * math.pi * k / n), math.sin(2 * math.pi * k / n)) for k in range(n + 1)]
        slope = (r0 - r1) / length
        for k in range(n):
            (c0, s0), (c1, s1) = ring[k], ring[k + 1]
            d0, d1 = c0 * e1 + s0 * e2, c1 * e1 + s1 * e2
            k0, k1 = ((d + slope * a) / math.hypot(1, slope) for d in (d0, d1))
            self.quad([base + r0 * d0, base + r0 * d1, top + r1 * d1, top + r1 * d0], [k0, k1, k1, k0],
                      mat, uv=((k / n, 0), ((k + 1) / n, 0), ((k + 1) / n, 1), (k / n, 1)))
            if inner:
                self.quad([top + r1 * bore * d0, top + r1 * bore * d1, base + r0 * bore * d1, base + r0 * bore * d0],
                          [-d0, -d1, -d1, -d0], inner)
        for cap, centre, r, sgn in ((cap0, base, r0, -1), (cap1, top, r1, 1)):
            if not cap:
                continue
            mat_c = cap if isinstance(cap, str) else mat
            for k in range(0, n, 2):
                pts = [centre, centre + r * (ring[k][0] * e1 + ring[k][1] * e2),
                       centre + r * (ring[k + 1][0] * e1 + ring[k + 1][1] * e2),
                       centre + r * (ring[min(k + 2, n)][0] * e1 + ring[min(k + 2, n)][1] * e2)]
                if sgn < 0:
                    pts = pts[::-1]
                self.quad(pts, sgn * a, mat_c, uv=[(sgn * (q - centre) @ e1, (q - centre) @ e2) for q in pts], metres=True)

    def annulus(self, centre, axis, r0, r1, mat, n=32):
        """Flat ring between radii r0 and r1, facing along `axis`."""
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        e1 = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        e1 /= np.linalg.norm(e1)
        e2, c = np.cross(a, e1), np.asarray(centre, float)
        d = [math.cos(2 * math.pi * k / n) * e1 + math.sin(2 * math.pi * k / n) * e2 for k in range(n + 1)]
        self._move(c)
        for d0, d1 in zip(d[:-1], d[1:]):
            pts = [c + r0 * d0, c + r1 * d0, c + r1 * d1, c + r0 * d1]
            self.quad(pts, a, mat, uv=[((q - c) @ e1, (q - c) @ e2) for q in pts], metres=True)

    def lathe(self, base, axis, profile, mat, n=32, inner=None):
        """Turned part: `profile` lists (distance along axis, radius)."""
        a, base = np.asarray(axis, float) / np.linalg.norm(axis), np.asarray(base, float)
        for (z0, r0), (z1, r1) in zip(profile[:-1], profile[1:]):
            if z1 - z0 > 1e-6:
                self.tube(base + a * z0, a, z1 - z0, r0, r1, mat, n=n, cap0=False, cap1=False, inner=inner)
            else:
                self.annulus(base + a * z0, a if r1 < r0 else -a, min(r0, r1), max(r0, r1), mat, n=n)

    def bolts(self, pts, out, r=0.004, h=0.003):
        for q in [] if self.plain else pts:
            self.tube(q, out, h, r, r, "bolt", n=6, cap0=False)

    def bolt_circle(self, centre, axis, radius, count, r=0.004, h=0.003):
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        e1 = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        ang = 2 * np.pi * (np.arange(count) + 0.5) / count
        self.bolts([np.asarray(centre, float) + radius * (math.cos(t) * e1 + math.sin(t) * e2) for t in ang], a, r, h)

    def cable(self, pts, r, mat="harness"):
        for p, q in zip(pts[:-1], pts[1:]):
            p, q = np.asarray(p, float), np.asarray(q, float)
            self.tube(p, q - p, np.linalg.norm(q - p), r, r, mat, n=8)

    def plug(self, at, out, cable):
        """Connector on a deck with a cable running to it from the points in `cable`."""
        at, out = np.asarray(at, float), np.asarray(out, float)
        self.box(at + out * 0.006, (0.016, 0.009, 0.006), "drive")
        self.bolts([at + out * 0.012 + [t * 0.012, 0, 0] for t in (-1, 1)], out, 0.002, 0.0015)
        self.cable([*cable, at + out * 0.010], 0.0035)

    def torquer(self, foot, axis, out, plug, length=0.22, r=0.011, gap=0.026):
        """Magnetorquer rod: wound core with end flanges, held off the panel by two clamps and
        wired to a connector. `foot` is the point on the panel below its middle, `out` the
        panel's normal, and `plug` where the connector sits; the cable leaves the +axis end."""
        axis, out = np.asarray(axis, float), np.asarray(out, float)
        side = np.abs(np.cross(axis, out))
        foot, plug = np.asarray(foot, float), np.asarray(plug, float)
        mid = foot + gap * out
        size = lambda along, high, wide: along * np.abs(axis) + high * np.abs(out) + wide * side
        self.tube(mid - axis * length / 2, axis, length, r, r, "torquer", n=16, cap0=False, cap1=False)
        for s in (-1, 1):
            end = mid + s * axis * length / 2
            self.tube(end - axis * 0.004, axis, 0.008, 1.3 * r, 1.3 * r, "frame", n=16)         # end flange
            self.tube(end, s * axis, 0.013, 0.55 * r, 0.55 * r, "drive", n=12)                  # core
            c = mid + s * axis * 0.4 * length
            self.tube(c - axis * 0.008, axis, 0.016, 1.28 * r, 1.28 * r, "frame", n=16)         # clamp
            self.box(c - out * gap / 2, size(0.008, gap / 2, 0.8 * r), "frame")                 # post
            self.box(foot + s * axis * 0.4 * length + out * 0.002, size(0.010, 0.002, 0.026), "frame")
            for t in (-1, 1):                                                                   # bolts
                self.tube(foot + s * axis * 0.4 * length + t * side * 0.019 + out * 0.004, out, 0.003,
                          0.0045, 0.0045, "bolt", n=6)
        self.box(plug + out * 0.007, size(0.013, 0.007, 0.011), "drive")                        # connector
        start = mid + axis * (length / 2 - 0.004) + out * 0.2 * r
        end = plug + out * 0.012
        self.cable([start, start + axis * 0.018 - out * 0.004, 0.45 * (start + axis * 0.018) + 0.55 * end, end], 0.0035)

    def write(self, path: Path, mtl_name: str, only=None):
        """Write the faces whose material is in `only` (all faces if None)."""
        faces = [fc for fc in self.faces if only is None or fc[0] in only]
        with open(path, "w") as f:
            f.write(f"mtllib {mtl_name}\n")
            f.writelines(f"v {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in self.v)
            f.writelines(f"vt {u:.4f} {v:.4f}\n" for u, v, *_ in self.vt)
            f.writelines(f"vn {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in self.vn)
            cur = None
            for mat, idx in faces:
                if mat != cur:
                    f.write(f"usemtl {mat}\n")
                    cur = mat
                f.write("f " + " ".join(f"{v}/{t}/{n}" for v, t, n in idx) + "\n")


def build(smooth=False, array=90.0, corner=None) -> Mesh:
    """smooth: no tilt between solar cells and no bolts, for the translucent ghost.
    array: solar array angle, deg; the cells face -z (zenith) at 0 and -y at 90.
    corner: upright edges of the bus: "longeron" (aluminium angle over the blanket edges)
    or "wrap" (blankets folded round a rounded edge, no structure showing).

    The parts are laid out with the wings along +-y and the radiator on -x. A quarter turn
    about z at the end puts them on body axes: layout +x, +y become body -y, +x."""
    m = Mesh(plain=smooth)
    rng = np.random.default_rng(11)
    hx, hy, hz = 0.25, 0.25, 0.35
    corner = corner or CORNER
    cut = 0.016 if corner == "wrap" else 0.003   # radius of the upright edges under the blankets
    # bus: MLI on the four sides (black Kapton outside on layout +-x, amber on +-y, see
    # BLANKETS), aluminium instrument deck (+z), white zenith deck (-z), white radiator on -x
    m.deck((hx, hy, hz), 1, "deck", cut)
    m.deck((hx, hy, hz), -1, "zenith", cut)
    for axis, s, mat in ((0, 1, "mli_xp"), (0, -1, "mli_xn"), (1, 1, "mli_yp"), (1, -1, "mli_yn")):
        m.foil((hx, hy, hz), axis, s, mat, cut)
    m.box((-hx - 0.010, 0, -0.05), (0.010, 0.17, 0.22), {"-x": "radiator", "default": "frame"})
    if corner == "longeron":
        longerons(m, (hx, hy, hz))
    for axis, h, w in ((0, hx, hy), (1, hy, hx)):  # deck edges: 16 mm honeycomb panels, closed out in aluminium
        for s in (1, -1):
            for sz in (1, -1):
                c, half = np.zeros(3), np.array([0.0, 0.0, 0.008])
                c[axis], c[2], half[axis], half[1 - axis] = s * (h + 0.0009), sz * (hz - 0.008), 0.0009, w - max(cut, 0.012)
                m.box(c, half, "frame")
                for t in np.arange(-w + 0.06, w - 0.05, 0.09):
                    q = c.copy(); q[axis] += s * 0.0009; q[1 - axis] = t
                    m.bolts([q], np.eye(3)[axis] * s, 0.0024, 0.0012)
    # solar wings along +-y: a drive and yoke, then two hinged panels each, cells on -z
    for s in (1, -1):
        m.lathe((0, s * hy, 0), (0, s, 0), [(0, 0.056), (0.006, 0.056), (0.006, 0.043), (0.032, 0.043), (0.032, 0.030),
                                            (0.050, 0.030), (0.050, 0.0)], "drive")                     # array drive
        m.bolt_circle((0, s * (hy + 0.006), 0), (0, s, 0), 0.0495, 10)
        v0, n0 = len(m.v), len(m.vn)                                                                   # from here on the wing turns
        for x in (-1, 1):                                                                              # yoke
            m.tube((x * 0.012, s * (hy + 0.042), 0), (x * 0.19, s * 0.026, 0), 0.192, 0.007, 0.007, "frame", n=12)
            m.box((x * 0.20, s * 0.324, 0), (0.016, 0.010, 0.010), "frame")
            m.bolts([(x * 0.20 + t, s * 0.324, -0.010) for t in (-0.008, 0.008)], (0, 0, -1), 0.003, 0.002)
        for y0 in (0.33, 0.95):
            mid = s * (y0 + 0.29)
            m.box((0, mid, 0), (0.27, 0.29, 0.012), {"-z": None, "+z": "panelback", "default": "frame"})
            m.cells((0, mid, 0), (0.27, 0.29, 0.012), rng, tilt=0.0 if smooth else 0.02)
            for x in (-0.18, 0.0, 0.18):                                                               # ribs
                m.box((x, mid, 0.016), (0.01, 0.28, 0.004), "frame")
            for y in (-0.19, 0.19):
                m.box((0, mid + y, 0.0145), (0.26, 0.007, 0.0025), "frame")
            for x in (-0.23, 0.23):                                                                    # hold-downs
                m.box((x, s * (y0 + 0.52), 0.015), (0.022, 0.022, 0.003), "frame")
                m.lathe((x, s * (y0 + 0.52), 0.018), (0, 0, 1), [(0, 0.014), (0.010, 0.011), (0.010, 0.0)], "drive", n=16)
                m.bolts([(x + i * 0.016, s * (y0 + 0.52) + j * 0.016, 0.018) for i in (-1, 1) for j in (-1, 1)],
                        (0, 0, 1), 0.003, 0.002)
            for x in (-0.09, 0.09):                                                                    # wiring, diodes
                m.box((x, mid, 0.0135), (0.005, 0.27, 0.0015), "harness")
                m.box((x, s * (y0 + 0.07), 0.016), (0.030, 0.016, 0.004), "board")
        for x in (-0.2, 0.0, 0.2):                                                                     # panel hinges
            for side, w in ((-1, 0.030), (1, 0.018)):
                m.box((x, s * (0.93 + side * 0.016), -0.013), (w, 0.012, 0.003), "frame")
                m.bolts([(x + t * w * 0.6, s * (0.93 + side * 0.019), -0.016) for t in (-1, 1)], (0, 0, -1), 0.003, 0.002)
            m.tube((x - 0.034, s * 0.93, -0.008), (1, 0, 0), 0.068, 0.007, 0.007, "drive", n=12)
            m.tube((x - 0.014, s * 0.93, -0.008), (1, 0, 0), 0.028, 0.010, 0.010, "ring", n=14)
        for x in (-0.12, 0.12):                                                                        # flex harness
            m.cable([(x, s * 0.905, 0.013), (x, s * 0.92, 0.024), (x, s * 0.94, 0.024), (x, s * 0.955, 0.013)], 0.004)
        m.turn("y", -array, v0, n0)
        for x in (-0.08, 0.08):                                                                        # bus harness
            m.tube((x, s * (hy + 0.008), -0.04), (0, 0, 1), hz + 0.02, 0.007, 0.007, "harness", n=10)
            for z in (0.0, 0.10, 0.18, 0.31):
                m.box((x, s * (hy + 0.008), z), (0.012, 0.0085, 0.004), "frame")
    # camera (+z): flange, barrel, sunshade with a dark inner wall, primary and secondary mirrors
    m.lathe((0, 0, hz), (0, 0, 1), [(0, 0.140), (0.008, 0.140), (0.008, 0.12), (0.045, 0.12), (0.045, 0.125), (0.052, 0.125),
                                    (0.052, 0.12), (0.095, 0.12), (0.095, 0.125), (0.102, 0.125), (0.102, 0.12),
                                    (0.14, 0.12)], "camera", n=48)
    m.bolt_circle((0, 0, hz + 0.008), (0, 0, 1), 0.130, 20)
    m.lathe((0, 0, hz + 0.128), (0, 0, 1), [(0, 0.12), (0, 0.137), (0.014, 0.137), (0.014, 0.13)], "frame", n=48)
    m.tube((0, 0, hz + 0.14), (0, 0, 1), 0.16, 0.13, 0.15, "baffle", n=48, cap0=False, cap1=False, inner="black")
    for z in (0.05, 0.10):                                                                             # shade stiffeners
        r = 0.13 + 0.02 * z / 0.16
        m.lathe((0, 0, hz + 0.14 + z), (0, 0, 1), [(0, r), (0, r + 0.005), (0.006, r + 0.005), (0.006, r)], "camera", n=48)
    m.tube((0, 0, hz + 0.14), (0, 0, 1), 0.004, 0.115, 0.115, "lens", n=48, cap0=False)
    m.annulus((0, 0, hz + 0.302), (0, 0, 1), 0.138, 0.156, "frame", n=48)
    m.tube((0, 0, hz + 0.29), (0, 0, 1), 0.012, 0.156, 0.156, "frame", n=48, cap0=False, cap1=False)
    for ang in (0, 90):                                                                                # spider
        co, sn = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        m.box((0, 0, hz + 0.275), (0.138 * abs(co) + 0.002, 0.138 * abs(sn) + 0.002, 0.010), "black")
    m.lathe((0, 0, hz + 0.255), (0, 0, 1), [(0, 0.0), (0, 0.036), (0.034, 0.036), (0.034, 0.0)], "camera", n=28)
    m.box((0, 0.140, hz + 0.066), (0.034, 0.022, 0.036), "drive")                                      # focus electronics
    m.bolts([(i * 0.027, 0.162, hz + 0.066 + j * 0.029) for i in (-1, 1) for j in (-1, 1)], (0, 1, 0), 0.003, 0.002)
    m.plug((0.07, 0.20, hz), (0, 0, 1), [(0.030, 0.150, hz + 0.04), (0.055, 0.175, hz + 0.035)])
    # two star trackers on the zenith deck, conical sunshades canted fore and aft and away from the Sun
    for sx in (1, -1):
        axis = np.array([-0.25, 0.35 * sx, -1.0])
        axis /= np.linalg.norm(axis)
        base = np.array([sx * 0.13, 0.12, -hz])
        m.box(base + [0, 0, -0.003], (0.052, 0.052, 0.003), "frame")
        m.bolts([base + [i * 0.045, j * 0.045, -0.006] for i in (-1, 1) for j in (-1, 1)], (0, 0, -1))
        m.box(base + [0, 0, -0.032], (0.037, 0.037, 0.026), "tracker")
        for z in np.linspace(-0.050, -0.014, 6):                                                       # cooling fins
            m.box(base + [0, 0, z], (0.041, 0.041, 0.0016), "frame")
        neck = base + [0, 0, -0.052]
        m.lathe(neck, axis, [(0, 0.033), (0.020, 0.033), (0.020, 0.028)], "drive", n=36)
        m.tube(neck + axis * 0.020, axis, 0.105, 0.027, 0.054, "tracker", n=40, cap0="black", cap1=False, inner="baffle", bore=0.84)
        for z in (0.035, 0.060, 0.085):                                                                # light-blocking vanes
            r = 0.027 + 0.027 * z / 0.105
            m.annulus(neck + axis * (0.020 + z), axis, 0.68 * r, 0.85 * r, "camera", n=40)
        m.tube(neck + axis * 0.021, axis, 0.003, 0.017, 0.017, "lens", n=24, cap0=False)
        for z in (0.045, 0.080):                                                                       # stiffening rings
            r = 0.027 + 0.027 * z / 0.105
            m.lathe(neck + axis * (0.020 + z), axis, [(0, r), (0, r + 0.003), (0.004, r + 0.003), (0.004, r)], "frame", n=40)
        m.lathe(neck + axis * 0.115, axis, [(0, 0.052), (0, 0.059), (0.011, 0.059), (0.014, 0.056), (0.014, 0.0445)],
                "tracker", n=40)                                                                       # rolled lip
        m.tube(neck + axis * 0.115, axis, 0.014, 0.053, 0.053, "tracker", n=40, cap0=False, cap1=False, inner="baffle", bore=0.84)
        m.plug(base + [-sx * 0.08, 0.055, 0], (0, 0, -1), [base + [-sx * 0.036, 0.025, -0.02], base + [-sx * 0.06, 0.045, -0.022]])
    # three magnetorquer rods, one per axis: two on the +x side, one on the -y side. Generic,
    # about the size of commercial 5 A m^2 rods (25 cm with the core ends)
    m.torquer((hx, 0.03, -0.275), (0, 1, 0), (1, 0, 0), (hx, 0.205, -0.235))
    m.torquer((hx, 0.17, -0.065), (0, 0, -1), (1, 0, 0), (hx, 0.205, -0.235))
    m.torquer((0.03, -hy, 0.25), (1, 0, 0), (0, -1, 0), (0.205, -hy, 0.25))
    # antennas. S-band patch (+z): ground plane, dielectric, copper patch
    m.box((0.165, -0.165, hz + 0.0025), (0.052, 0.052, 0.0025), "frame")
    m.box((0.165, -0.165, hz + 0.008), (0.042, 0.042, 0.003), "patch")
    m.box((0.165, -0.165, hz + 0.0115), (0.028, 0.028, 0.0005), "copper")
    m.tube((0.172, -0.158, hz + 0.012), (0, 0, 1), 0.002, 0.003, 0.003, "ring", n=10)
    m.bolts([(0.165 + i * 0.047, -0.165 + j * 0.047, hz + 0.005) for i in (-1, 1) for j in (-1, 1)], (0, 0, 1), 0.003, 0.002)
    # X-band downlink horn (+z): waveguide, flange, flared horn
    horn = np.array([-0.165, 0.165, hz])
    m.box(horn + [0, 0, 0.014], (0.020, 0.013, 0.014), "copper")
    m.box(horn + [0, 0, 0.030], (0.027, 0.027, 0.003), "frame")
    m.bolts([horn + [i * 0.021, j * 0.021, 0.033] for i in (-1, 1) for j in (-1, 1)], (0, 0, 1), 0.003, 0.002)
    m.tube(horn + [0, 0, 0.033], (0, 0, 1), 0.060, 0.018, 0.052, "ring", n=40, cap0="black", cap1=False, inner="drive", bore=0.82)
    m.lathe(horn + [0, 0, 0.086], (0, 0, 1), [(0, 0.048), (0, 0.057), (0.007, 0.057), (0.009, 0.055), (0.009, 0.0425)], "frame", n=40)
    m.tube(horn + [0, 0, 0.086], (0, 0, 1), 0.009, 0.0518, 0.0518, "ring", n=40, cap0=False, cap1=False, inner="drive", bore=0.82)
    m.cable([horn + [0.020, 0, 0.012], horn + [0.030, -0.012, 0.010], horn + [0.032, -0.030, 0.0]], 0.003, "copper")
    # GPS antenna (-z): puck on a ground plane
    gps = 0.18
    m.box((gps, -gps, -hz - 0.002), (0.042, 0.042, 0.002), "frame")
    m.lathe((gps, -gps, -hz - 0.004), (0, 0, -1), [(0, 0.034), (0.008, 0.034), (0.014, 0.027), (0.014, 0.0)], "patch", n=32)
    m.bolts([(gps + i * 0.037, -gps + j * 0.037, -hz - 0.004) for i in (-1, 1) for j in (-1, 1)], (0, 0, -1), 0.003, 0.002)
    for sx in (1, -1):                                                                                 # UHF whips
        root, d = np.array([sx * (hx - 0.024), -hy + 0.024, -hz]), np.array([sx * 0.6, -0.6, -0.5])
        d /= np.linalg.norm(d)
        m.lathe(root, (0, 0, -1), [(0, 0.015), (0.005, 0.015), (0.005, 0.010), (0.014, 0.008), (0.014, 0.0)], "drive", n=20)
        for k in range(6):                                                                             # base spring
            m.tube(root + [0, 0, -0.010] + d * (0.004 + 0.006 * k), d, 0.0035, 0.0058, 0.0058, "ring", n=12)
        m.tube(root + [0, 0, -0.010], d, 0.45, 0.0035, 0.0025, "frame", n=10)
        m.tube(root + [0, 0, -0.010] + d * 0.45, d, 0.010, 0.0045, 0.0045, "patch", n=12)
    # launch separation ring on the zenith deck: bolted flange, open middle, push-off springs
    ring = np.array([0, -0.1, -hz])
    m.lathe(ring, (0, 0, -1), [(0, 0.118), (0.005, 0.118), (0.005, 0.10), (0.034, 0.10), (0.034, 0.112), (0.041, 0.112)],
            "ring", n=56)
    m.tube(ring, (0, 0, -1), 0.041, 0.10, 0.10, "ring", n=56, cap0=False, cap1=False, inner="ring")
    m.annulus(ring + [0, 0, -0.041], (0, 0, -1), 0.092, 0.112, "ring", n=56)
    m.bolt_circle(ring + [0, 0, -0.005], (0, 0, -1), 0.109, 24, 0.0035)
    m.bolt_circle(ring + [0, 0, -0.041], (0, 0, -1), 0.102, 24, 0.0025, 0.0015)
    for t in np.radians((45, 135, 225, 315)):
        q = ring + 0.072 * np.array([math.cos(t), math.sin(t), 0])
        m.lathe(q, (0, 0, -1), [(0, 0.012), (0.004, 0.012), (0.004, 0.008), (0.030, 0.008), (0.030, 0.005), (0.038, 0.005),
                                (0.038, 0.0)], "frame", n=18)
    m.box(ring + [0, 0, -0.008], (0.026, 0.013, 0.008), "drive")                                       # umbilical
    m.box(ring + [0, 0, -0.0165], (0.021, 0.008, 0.0005), "copper")
    # magnetometer on a short boom off the -x face, away from the torquers
    foot, d = np.array([-hx, -0.18, -0.25]), np.array([-1, -0.25, -0.15])
    d /= np.linalg.norm(d)
    m.box(foot + [-0.0025, 0, 0], (0.0025, 0.030, 0.030), "frame")
    m.bolts([foot + [-0.005, i * 0.024, j * 0.024] for i in (-1, 1) for j in (-1, 1)], (-1, 0, 0))
    for j in (-1, 1):                                                                                  # hinge
        m.box(foot + [-0.018, 0, j * 0.015], (0.014, 0.013, 0.003), "frame")
    m.tube(foot + [-0.022, 0, -0.021], (0, 0, 1), 0.042, 0.005, 0.005, "drive", n=14)
    m.tube(foot + [-0.022, 0, -0.009], (0, 0, 1), 0.018, 0.010, 0.010, "ring", n=16)
    root = foot + [-0.022, 0, 0]
    m.tube(root, d, 0.42, 0.007, 0.007, "frame", n=16)
    m.cable([root + d * 0.02 + [0, 0, -0.009], root + d * 0.40 + [0, 0, -0.009]], 0.0025)
    for k in (0.06, 0.15, 0.24, 0.33):
        m.tube(root + d * k + [0, 0, -0.002], d, 0.007, 0.0115, 0.0115, "drive", n=14)
    tip = root + d * 0.42
    m.box(tip, (0.028, 0.022, 0.016), "patch")
    m.box(tip + [0, 0, -0.0175], (0.030, 0.024, 0.0015), "frame")
    m.bolts([tip + [i * 0.025, j * 0.019, -0.019] for i in (-1, 1) for j in (-1, 1)], (0, 0, -1), 0.0028, 0.002)
    m.turn("z", -90)
    return m


# Solar array angles (see build), fixed in each scenario: the Sun is near -y in SAT-1's dawn-dusk
# orbit and about 22 deg from zenith toward -y, on average, in the constellation's midday pass.
ARRAY_DAWN_DUSK, ARRAY_NOON = 90.0, 22.0

def longerons(m, half):
    """Corner structure of a small bus: a 20 x 20 x 2 mm aluminium angle down each upright
    edge, milled like the frame parts, with the blanket edges tucked under its legs;
    M3 button-head screws every 90 mm into the side panels; a machined corner fitting where it
    meets each deck, screwed to both the angle and the deck."""
    hx, hy, hz = half
    leg, wall, gap = 0.020, 0.002, 0.0015          # leg width, wall, blanket under the leg
    out = gap + wall                               # outer face of the angle, beyond the bus side
    end = 0.022                                    # the fittings take the last 22 mm
    for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        m.box((sx * (hx + gap + wall / 2), sy * (hy - (leg - out) / 2), 0), (wall / 2, (leg + out) / 2, hz - end), "frame")
        m.box((sx * (hx - leg / 2), sy * (hy + gap + wall / 2), 0), (leg / 2, wall / 2, hz - end), "frame")
        for z in np.linspace(-0.27, 0.27, 7):
            m.bolts([(sx * (hx + out), sy * (hy - leg / 2), z)], (sx, 0, 0), 0.0026, 0.0015)
            m.bolts([(sx * (hx - leg / 2), sy * (hy + out), z)], (0, sy, 0), 0.0026, 0.0015)
        f = 0.014                                  # half width of a fitting
        for sz in (-1, 1):
            c = np.array([sx * (hx + out - f), sy * (hy + out - f), sz * (hz - (end - 0.001) / 2)])
            m.box(c, (f, f, (end + 0.001) / 2), "frame")
            m.bolts([(sx * (hx + out), c[1] - sy * 0.004, c[2])], (sx, 0, 0), 0.0026, 0.0015)
            m.bolts([(c[0] - sx * 0.004, sy * (hy + out), c[2])], (0, sy, 0), 0.0026, 0.0015)
            m.bolts([(c[0], c[1], sz * (hz + 0.001))], (0, 0, sz), 0.0026, 0.0015)


CORNER = "longeron"
FOIL = ("mli_xp", "mli_xn", "mli_yp", "mli_yn")  # one blanket per side, each with its own folds
# Each blanket's outer layer: mirror reflectance of the film and of its tape, and the folds
# (None: FOLDS). Two sides are aluminised amber Kapton. The side the opening shot looks at
# (layout +x) and the side opposite are black Kapton, its folds at full strength, so that they
# catch the light in specks on the dark film.
AMBER = ((255, 180, 66), (205, 144, 53), None)
BLACK = ((45, 46, 50), (30, 30, 32), (1.0, 1.0, 0.15))
BLANKETS = {"mli_xp": BLACK, "mli_xn": BLACK, "mli_yp": AMBER, "mli_yn": AMBER}
MATERIALS = (*FOIL, *surfaces.BODY)
SUFFIXES = {**{m: "_spec" for m in FOIL}, **{m: "_mr" for m in surfaces.BODY}}  # second texture, see the shaders

# The spacecraft is written as two models, because OpenSpace takes one shader per model.
FINISHES = {"body": (tuple(surfaces.BODY), "body_fs.glsl"), "foil": (FOIL, "foil_fs.glsl")}


def write_model(path: Path, mtl_override=None):
    """Write the model next to <path>: one <stem>_<finish>.obj per finish (or a
    single <path> for the flat-coloured MEKF ghost), the shared .mtl and, unless
    every material is overridden, the texture PNGs. <stem>_body_noon.obj is the same
    body with its solar array turned for the constellation's orbit. The constellation is
    only ever seen from far away, so it gets <stem>_far_*.obj: the same meshes with
    32-pixel copies of the textures (in far/), which saves most of their GPU memory."""
    path = Path(path)
    mesh = build(smooth=mtl_override is not None, array=ARRAY_DAWN_DUSK)
    if mtl_override is None:
        noon = build(array=ARRAY_NOON)
        mtl, far_mtl = path.with_suffix(".mtl").name, f"{path.stem}_far.mtl"
        for finish, (mats, _) in FINISHES.items():
            mesh.write(path.with_name(f"{path.stem}_{finish}.obj"), mtl, only=mats)
        noon.write(path.with_name(f"{path.stem}_body_noon.obj"), mtl, only=FINISHES["body"][0])
        mesh.write(path.with_name(f"{path.stem}_far_foil.obj"), far_mtl, only=FINISHES["foil"][0])
        noon.write(path.with_name(f"{path.stem}_far_body_noon.obj"), far_mtl, only=FINISHES["body"][0])
    else:
        mesh.write(path, path.with_suffix(".mtl").name)
    if mtl_override is None:
        folder = path.parent
        for k, name in enumerate(FOIL):
            film, tape, folds = BLANKETS[name]
            tex_foil(folder / f"{name}.png", 21 + k, film, tape, ((0, 1), (0, 1)), folds)
        surfaces.write(folder)
        (folder / "far").mkdir(exist_ok=True)
        for name in MATERIALS:
            for x in ("", SUFFIXES[name], "_norm"):
                im = Image.open(folder / f"{name}{x}.png")
                im.thumbnail((32, 32), Image.LANCZOS)
                im.save(folder / "far" / f"{name}{x}.png")
        _write_mtl(path.with_name(far_mtl), None, "far/")
    _write_mtl(path.with_suffix(".mtl"), mtl_override, "")


def _write_mtl(path, mtl_override, prefix):
    with open(path, "w") as f:
        for name in MATERIALS:
            kd = mtl_override or (1, 1, 1)
            f.write(f"newmtl {name}\nKa 0.1 0.1 0.1\nKd {kd[0]} {kd[1]} {kd[2]}\nKs 0.5 0.5 0.5\nNs 30\n")
            if mtl_override is None:
                f.write(f"map_Kd {prefix}{name}.png\nmap_Ks {prefix}{name}{SUFFIXES[name]}.png\n"
                        f"norm {prefix}{name}_norm.png\n")
            f.write("\n")
