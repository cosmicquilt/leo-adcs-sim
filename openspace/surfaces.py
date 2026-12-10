"""Surface textures for the spacecraft model, used by body_fs.glsl.

Each material gets three images: base colour (<name>.png), a surface map (<name>_mr.png: red =
metal, green = roughness, blue = openness of grooves) and a normal map (<name>_norm.png).
Most of them repeat every TILE metres, so brush marks and weave keep their size on every
part; decks, radiator, solar panels and coils are drawn to fit their face. The values are
chosen for looks, not measured.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

TILE = 0.1875  # m covered by one repeat
N = 384
RNG = np.random.default_rng(5)


def _noise(shape, sy, sx):
    """Repeating smooth noise with unit variance; sy, sx = blur in pixels along rows and columns."""
    fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None, :]
    f = np.fft.rfft2(RNG.standard_normal(shape)) * np.exp(-2 * np.pi ** 2 * ((fy * sy) ** 2 + (fx * sx) ** 2))
    f[0, 0] = 0
    f = np.fft.irfft2(f, shape)
    return f / f.std()


def _save(folder, name, base, metal, rough, openness=1.0, slope=None, height=None, pixel=TILE / N):
    """slope: (du, dv) of the surface, or height in metres. Image rows run down, v runs up."""
    shape = np.broadcast_shapes(np.shape(base)[:2], np.shape(metal), np.shape(rough), np.shape(openness))
    if height is not None:
        du = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * pixel)
        dv = -(np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * pixel)
        slope = (du, dv) if slope is None else (du + slope[0], dv + slope[1])
    n = np.dstack([-np.broadcast_to(slope[0], shape), -np.broadcast_to(slope[1], shape), np.ones(shape)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    mr = np.dstack([np.broadcast_to(np.asarray(c, float), shape) for c in (metal, rough, openness)])
    for suffix, a in (("", np.broadcast_to(base, (*shape, 3))), ("_mr", mr), ("_norm", n * 0.5 + 0.5)):
        Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)).save(folder / f"{name}{suffix}.png")


def _wear(shape=(N, N)):
    """Handling marks: broad smudges and a few fine scratches, about 0..1."""
    smudge = np.clip(0.5 + 0.35 * _noise(shape, 26, 26) + 0.2 * _noise(shape, 7, 7), 0, 1)
    im = Image.new("L", shape[::-1], 0)
    d = ImageDraw.Draw(im)
    for _ in range(14):
        x, y = RNG.uniform(0, shape[1]), RNG.uniform(0, shape[0])
        a, r = RNG.uniform(0, np.pi), RNG.uniform(12, 70)
        d.line((x, y, x + r * np.cos(a), y + r * np.sin(a)), fill=int(RNG.uniform(60, 170)), width=1)
    return smudge, np.asarray(im, float) / 255


def _metal(folder, name, base, metal, rough, brush=0.05, grain=0.015, tone=0.05):
    """Brushed or turned metal: streaks run along u, which goes around tubes."""
    s, (smudge, scratch) = (N, N), _wear()
    streak = 0.7 * _noise(s, 0.6, 45) + 0.5 * _noise(s, 1.6, 90)
    rgb = np.asarray(base) * (1 + tone * (0.6 * streak + _noise(s, 30, 30)) + 0.10 * scratch)[..., None]
    _save(folder, name, rgb, metal, rough + 0.16 * (smudge - 0.5) + 0.02 * streak + 0.1 * scratch,
          slope=(grain * _noise(s, 1, 1), brush * streak + grain * _noise(s, 1, 1)))


def _coat(folder, name, base, rough, metal=0.0, peel=0.02, tone=0.03):
    """Paint, anodising or moulded plastic: faint orange peel, dust and smudges."""
    s, (smudge, scratch) = (N, N), _wear()
    rgb = np.asarray(base) * (1 + tone * _noise(s, 24, 24) + 0.6 * tone * _noise(s, 1.2, 1.2))[..., None] + 0.05 * scratch[..., None]
    _save(folder, name, rgb, metal, rough + 0.18 * (smudge - 0.5), slope=(peel * _noise(s, 2.5, 2.5), peel * _noise(s, 2.5, 2.5)))


def _carbon(folder, name, rough=0.27, tone=1.0, tows=48):
    """Carbon fibre, 2x2 twill under clear resin."""
    v, u = (np.mgrid[0:N, 0:N] + 0.5) / N * tows
    warp = (np.floor(u) - np.floor(v)) % 4 < 2
    across = np.where(warp, u, v) % 1 - 0.5
    rgb = np.where(warp, 0.060, 0.105)[..., None] * np.array([1.0, 1.0, 1.04]) * tone * (1 - 0.5 * np.abs(across))[..., None]
    smudge, _ = _wear()
    _save(folder, name, rgb, 0.25, rough + 0.12 * (smudge - 0.5), 1 - 0.5 * np.abs(across),
          slope=(np.where(warp, 0.30 * across, 0.02), np.where(warp, 0.02, 0.30 * across)))


def _braid(folder, name, cells=36):
    v, u = (np.mgrid[0:N, 0:N] + 0.5) / N * cells
    a, b = np.sin(np.pi * (u + v)), np.sin(np.pi * (u - v))
    top = np.abs(a) > np.abs(b)
    _save(folder, name, np.where(top, 0.085, 0.055)[..., None] * np.ones(3), 0.0, 0.42, 0.6 + 0.4 * np.maximum(np.abs(a), np.abs(b)),
          slope=(0.25 * a, 0.25 * np.where(top, a, -b)))


def _panel(folder, name, base, metal, rough, seams, size=0.5, n=640, brush=0.0, screw=0.0036):
    """Square deck plate with seams and rows of socket-head screws."""
    pixel, s = size / n, (n, n)
    v, u = (np.mgrid[0:n, 0:n] + 0.5) * pixel
    h, opening, steel = np.zeros(s), np.ones(s), np.zeros(s)
    lines = [k * size / (seams + 1) for k in range(1, seams + 1)]
    for p in lines:
        for q in (u, v):
            g = np.exp(-((q - p) / 0.0007) ** 2)
            h -= 0.0006 * g
            opening = np.minimum(opening, 1 - 0.75 * g)
    rows = [0.020, size - 0.020] + [p + t for p in lines for t in (-0.009, 0.009)]
    spots = np.arange(0.035, size - 0.02, 0.043)
    centres = {(round(a, 4), round(b, 4)) for r in rows for q in spots for a, b in ((r, q), (q, r))
               if min([abs(q - p) for p in lines] + [1]) > 0.013}
    for cx, cy in centres:
        r = np.hypot(u - cx, v - cy)
        near = r < 3 * screw
        head = np.clip((screw - r) / (0.25 * screw), 0, 1)
        socket = np.clip((0.36 * screw - r) / (0.2 * screw), 0, 1)
        h[near] += (0.0005 * head - 0.0005 * socket)[near]
        steel[near] = np.maximum(steel, head)[near]
        ring = np.exp(-((r - 1.15 * screw) / (0.15 * screw)) ** 2)
        opening[near] = np.minimum(opening, 1 - np.maximum(0.25 * ring, 0.55 * socket))[near]
    smudge, scratch = _wear(s)
    streak = _noise(s, 0.6, 60)
    rgb = np.asarray(base) * (1 + 0.035 * _noise(s, 40, 40) + 0.02 * _noise(s, 1, 1) + brush * 0.8 * streak)[..., None]
    rgb = rgb * (1 - steel[..., None]) + np.array([0.82, 0.81, 0.79]) * steel[..., None]
    _save(folder, name, rgb * (0.45 + 0.55 * opening)[..., None], metal + (0.35 - metal) * steel,
          (rough + 0.08 * (smudge - 0.5) + 0.08 * scratch) * (1 - steel) + 0.26 * steel, opening,
          slope=(0.015 * _noise(s, 2, 2), 0.015 * _noise(s, 2, 2) + brush * streak), height=h, pixel=pixel)


def _plate(folder, name, finish, size=0.5, n=640, shade=1.0):
    """Face sheet of a honeycomb deck, in one piece. `finish`: "alodine" (chromate conversion
    coating: pale gold, a little mottled) or "paint" (white thermal paint, stopping 24 mm short
    of the edges, which stay alodined). Flush threaded inserts with button-head screws along the
    edges, where the side panels are fixed; a few spare insert patterns; Kapton tape; labels.
    `shade` darkens the coating."""
    pixel, s = size / n, (n, n)
    v, u = (np.mgrid[0:n, 0:n] + 0.5) * pixel
    edge = np.minimum(np.minimum(u, size - u), np.minimum(v, size - v))
    rgb = np.array([0.80, 0.77, 0.60]) * shade * (1 + 0.05 * _noise(s, 60, 60))[..., None]         + np.array([-0.02, 0.01, 0.03]) * _noise(s, 25, 25)[..., None]
    metal, rough = np.full(s, 0.55), 0.34 + 0.05 * _noise(s, 12, 12)
    h, opening = np.zeros(s), np.ones(s)
    if finish == "paint":
        paint = ss = np.clip((edge - 0.024) / 0.0008, 0, 1)
        white = np.array([0.86, 0.86, 0.83]) * (1 + 0.02 * _noise(s, 30, 30))[..., None]
        rgb = rgb * (1 - ss[..., None]) + white * ss[..., None]
        metal, rough, h = metal * (1 - paint), rough * (1 - paint) + 0.55 * paint, h + 0.00008 * paint
    steel = np.zeros(s)

    def insert(cx, cy, screw):
        r = np.hypot(u - cx, v - cy)
        near = r < 0.007
        ring = np.clip((0.0040 - r) / 0.0004, 0, 1)
        rgb[near] = (rgb * (1 - 0.6 * ring[..., None]) + np.array([0.86, 0.86, 0.86]) * 0.6 * ring[..., None])[near]
        if screw:
            head = np.clip((0.0026 - r) / 0.0005, 0, 1)
            h[near] += (0.0006 * np.sqrt(np.clip(1 - (r / 0.0027) ** 2, 0, 1)))[near]
            steel[near] = np.maximum(steel, head)[near]
            opening[near] = np.minimum(opening, 1 - 0.5 * np.exp(-((r - 0.0028) / 0.0003) ** 2))[near]
        else:
            hole = np.clip((0.0016 - r) / 0.0003, 0, 1)
            opening[near] = np.minimum(opening, 1 - 0.8 * hole)[near]
            h[near] -= (0.0004 * hole)[near]

    for t in np.arange(0.045, size - 0.04, 0.054):                      # edge rows, screwed
        for a, b in ((t, 0.012), (t, size - 0.012), (0.012, t), (size - 0.012, t)):
            insert(a, b, True)
    for _ in range(4):                                                  # spare mounting patterns
        cx, cy = RNG.uniform(0.07, size - 0.07, 2)
        for i in (-1, 1):
            for j in (-1, 1):
                insert(cx + i * 0.03, cy + j * 0.02, False)
    for _ in range(3):                                                  # Kapton tape
        x0, y0, ln = *RNG.uniform(0.04, size - 0.16, 2), RNG.uniform(0.05, 0.12)
        w, l = (0.0095, ln / 2) if RNG.random() < 0.5 else (ln / 2, 0.0095)
        t = (np.abs(u - x0 - w) < w) & (np.abs(v - y0 - l) < l)
        rgb[t] = rgb[t] * np.array([0.95, 0.62, 0.22]) + np.array([0.03, 0.015, 0.0])
        metal[t], rough[t] = 0.35, 0.18
        h[t] += 0.00005
    for _ in range(2):                                                  # labels
        x0, y0 = RNG.uniform(0.05, size - 0.09, 2)
        t = (u > x0) & (u < x0 + 0.036) & (v > y0) & (v < y0 + 0.014)
        rgb[t], metal[t], rough[t] = np.array([0.90, 0.90, 0.88]), 0.0, 0.5
        for k, ln in enumerate(RNG.uniform(0.012, 0.030, 3)):
            line = (u > x0 + 0.003) & (u < x0 + 0.003 + ln) & (np.abs(v - (y0 + 0.004 + 0.003 * k)) < 0.0006)
            rgb[line] = 0.12
    smudge, scratch = _wear(s)
    rgb = rgb * (1 - steel[..., None]) + np.array([0.80, 0.79, 0.77]) * steel[..., None]
    _save(folder, name, rgb * (0.45 + 0.55 * opening)[..., None] * (1 - 0.04 * scratch)[..., None],
          metal * (1 - steel) + 0.75 * steel, (rough + 0.06 * (smudge - 0.5)) * (1 - steel) + 0.28 * steel, opening,
          slope=(0.004 * _noise(s, 3, 3), 0.004 * _noise(s, 3, 3)), height=h, pixel=pixel)


def _radiator(folder, name, w=640, h=832, cols=8, rows=10):
    """Silvered second-surface tiles, each very slightly out of line with its neighbours."""
    v, u = (np.mgrid[0:h, 0:w] + 0.5) / np.array([h, w])[:, None, None] * np.array([rows, cols])[:, None, None]
    i, j = v.astype(int), u.astype(int)
    edge = np.minimum(np.minimum(u % 1, 1 - u % 1), np.minimum(v % 1, 1 - v % 1))
    gap = np.clip(1.6 - edge / 0.018, 0, 1)
    tilt, tone = RNG.normal(0, 0.030, (2, rows, cols)), 1 + RNG.normal(0, 0.025, (rows, cols))
    smudge, _ = _wear((h, w))
    rgb = np.array([0.78, 0.80, 0.83]) * tone[i, j][..., None] * (1 - 0.72 * gap)[..., None]
    _save(folder, name, rgb, 0.50 * (1 - gap), 0.12 + 0.07 * smudge + 0.4 * gap, 1 - 0.6 * gap,
          slope=(tilt[0][i, j] + 0.05 * (u % 1 - 0.5) + 0.006 * _noise((h, w), 9, 9),
                 tilt[1][i, j] - 0.05 * (v % 1 - 0.5) + 0.006 * _noise((h, w), 9, 9)))


def _solar(folder, name, w=1024, h=1120, cols=6, rows=8):
    """Solar cells with cropped corners, grid fingers, busbars and interconnects under cover
    glass. One cell per mesh face (see Mesh.cells)."""
    im, mr = Image.new("RGB", (w, h), (74, 70, 62)), Image.new("RGB", (w, h), (0, 140, 190))
    d, dm = ImageDraw.Draw(im), ImageDraw.Draw(mr)
    cw, ch, gap, crop = w / cols, h / rows, 4, 18
    for i in range(cols):
        for j in range(rows):
            x0, y0, x1, y1 = i * cw + gap, j * ch + gap, (i + 1) * cw - gap, (j + 1) * ch - gap
            shape = [(x0 + crop, y0), (x1 - crop, y0), (x1, y0 + crop), (x1, y1 - crop), (x1 - crop, y1), (x0 + crop, y1),
                     (x0, y1 - crop), (x0, y0 + crop)]
            b = RNG.uniform(-4, 4)
            d.polygon(shape, fill=tuple(int(c) for c in np.array([17, 27, 66]) + b * np.array([0.6, 0.8, 2])))
            dm.polygon(shape, fill=(60, int(RNG.uniform(20, 34)), 255))            # smooth glass over a blue reflector
            for x in np.arange(x0 + crop, x1 - crop + 1, 9):
                d.line((x, y0 + 4, x, y1 - 4), fill=(33, 44, 88), width=1)
            for k in (0.3, 0.7):
                y, x = y0 + k * (y1 - y0), x0 + k * (x1 - x0)
                d.line((x0 + 3, y, x1 - 3, y), fill=(176, 180, 190), width=2)
                dm.line((x0 + 3, y, x1 - 3, y), fill=(200, 70, 255), width=2)
                d.rectangle((x - 5, y1 - 2, x + 5, y1 + 2 * gap + 2), fill=(214, 214, 214))
                dm.rectangle((x - 5, y1 - 2, x + 5, y1 + 2 * gap + 2), fill=(230, 70, 255))
            d.line(shape + shape[:1], fill=(70, 86, 136), width=2)
    im.save(folder / f"{name}.png")
    mr.resize((w // 2, h // 2), Image.LANCZOS).save(folder / f"{name}_mr.png")
    s = (h // 2, w // 2)
    v, u = (np.mgrid[0:s[0], 0:s[1]] + 0.5) / np.array(s)[:, None, None] * np.array([rows, cols])[:, None, None]
    tilt = RNG.normal(0, 0.022, (2, rows, cols))[:, v.astype(int), u.astype(int)]        # each glass sits and bows a little differently
    n = np.dstack([tilt[0] - 0.05 * (u % 1 - 0.5) + 0.004 * _noise(s, 14, 14), tilt[1] + 0.05 * (v % 1 - 0.5) + 0.004 * _noise(s, 14, 14), np.ones(s)])
    Image.fromarray(np.round((n / np.linalg.norm(n, axis=2, keepdims=True) * 0.5 + 0.5) * 255).astype(np.uint8)).save(
        folder / f"{name}_norm.png")


def _coil(folder, name, w=32, h=1024, turns=64):
    """Magnetorquer winding: enamelled copper wire, wrapped in amber tape near both ends."""
    v = ((np.arange(h) + 0.5) / h)[:, None] * np.ones((1, w))
    x = (turns * v) % 1 - 0.5
    tape = np.minimum(v, 1 - v) < 0.16
    rgb = np.where(tape[..., None], np.array([0.62, 0.34, 0.07]), np.array([0.86, 0.47, 0.26]) * (1 - 1.1 * np.abs(x))[..., None])
    _save(folder, name, rgb, np.where(tape, 0.40, 0.70), np.where(tape, 0.20, 0.27), np.where(tape, 1, 1 - 1.2 * np.abs(x)),
          slope=(0.0, np.where(tape, 0.05 * np.sin(2 * np.pi * 26 * v), -1.5 * x)))


def _board(folder, name):
    """Circuit board: green solder mask, traces and a few parts."""
    im, mr = Image.new("RGB", (N, N), (14, 66, 36)), Image.new("RGB", (N, N), (30, 70, 255))
    d, dm = ImageDraw.Draw(im), ImageDraw.Draw(mr)
    for _ in range(90):
        x, y, r = RNG.integers(0, N), RNG.integers(0, N), RNG.integers(20, 110)
        d.line((x, y, x + r, y), fill=(30, 104, 60), width=3)
        d.line((x + r, y, x + r, y + r // 2), fill=(30, 104, 60), width=3)
    for _ in range(60):
        x, y, a, b = *RNG.integers(0, N, 2), *RNG.integers(8, 30, 2)
        d.rectangle((x, y, x + a, y + b), fill=(20, 20, 22))
        d.rectangle((x - 4, y, x - 1, y + b), fill=(196, 196, 200))
        dm.rectangle((x - 4, y, x - 1, y + b), fill=(230, 70, 255))
    im.save(folder / f"{name}.png")
    mr.save(folder / f"{name}_mr.png")
    Image.new("RGB", (8, 8), (128, 128, 255)).save(folder / f"{name}_norm.png")


FITTED = {"solar", "radiator", "deck", "zenith", "torquer"}  # drawn to fit a face; the others repeat every TILE
BODY = {
    "solar": _solar, "radiator": _radiator, "torquer": _coil, "board": _board, "harness": _braid,
    "deck": lambda f, n: _plate(f, n, "alodine", shade=0.55),                                # conversion-coated face sheet, a dark coat
    "zenith": lambda f, n: _plate(f, n, "paint"),                                            # white thermal paint
    "panelback": _carbon,
    "camera": lambda f, n: _carbon(f, n, rough=0.22, tone=0.8),
    "frame": lambda f, n: _metal(f, n, (0.42, 0.42, 0.44), 0.68, 0.40),                      # grey-anodised aluminium
    "ring": lambda f, n: _metal(f, n, (0.88, 0.88, 0.89), 0.78, 0.29, brush=0.07),           # turned aluminium
    "bolt": lambda f, n: _metal(f, n, (0.78, 0.76, 0.73), 0.75, 0.27, brush=0.02),           # stainless steel
    "copper": lambda f, n: _metal(f, n, (0.93, 0.56, 0.35), 0.78, 0.28),
    "tracker": lambda f, n: _metal(f, n, (0.82, 0.82, 0.81), 0.55, 0.42, brush=0.015, grain=0.018, tone=0.025),  # bead-blasted aluminium
    "drive": lambda f, n: _coat(f, n, (0.075, 0.075, 0.085), 0.33, metal=0.3),               # black anodising
    "patch": lambda f, n: _coat(f, n, (0.82, 0.80, 0.72), 0.30),                             # radome ceramic
    "baffle": lambda f, n: _coat(f, n, (0.030, 0.030, 0.034), 0.62),                         # matt black paint
    "black": lambda f, n: _coat(f, n, (0.012, 0.012, 0.012), 0.85),
    "lens": lambda f, n: _coat(f, n, (0.10, 0.17, 0.34), 0.16, metal=0.6, peel=0.0, tone=0.0),
}


def write(folder):
    for name, make in BODY.items():
        make(folder, name)
