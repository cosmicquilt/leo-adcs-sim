"""Run the replay scenarios and write an OpenSpace asset that plays them back.

    set OPENSPACE_USER=C:/path/to/OpenSpace/user     (or OPENSPACE_ROOT, its parent)
    python openspace/make_scene.py

Writes <user>/data/assets/adcs/ (asset, spacecraft model, marker texture) and
<user>/data/profiles/adcs.profile, plus openspace/build/replay_data.npz for
make_replay.py and overlay.py. Every position and attitude in the scene comes
from the simulation logs; nothing is animated by hand.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import osgeom as g  # noqa: E402
import scenes  # noqa: E402

BUILD = HERE / "build"
SAT1_WINDOWS = [(0.0, 1700.0), (11700.0, 13400.0)]  # s of SAT-1 sim time exported at 1 s
CONS_WINDOW = (380.0, 1260.0)
CONS_NAMES = ["SAT-A", "SAT-B", "SAT-C", "SAT-D"]
BEAM_STUB = 3.0       # m: boresight stub length when the boresight misses the Earth
ARROW_LEN = 2.2       # m: field and dipole arrows on SAT-1
GHOST_GAIN = 100.0    # the estimate's attitude error is drawn this many times larger


def user_dir() -> Path:
    u = os.environ.get("OPENSPACE_USER")
    if u:
        return Path(u)
    root = os.environ.get("OPENSPACE_ROOT")
    if not root:
        sys.exit("Set OPENSPACE_USER (OpenSpace's user folder) or OPENSPACE_ROOT.")
    return Path(root) / "user"


# ---------------------------------------------------------------- model

def write_model(path: Path, mtl_override=None):
    """A 50 kg-class bus: 0.5 x 0.5 x 0.7 m box, two deployed panels along body
    y, and a camera barrel on +z (the boresight). Body axes = model axes, m."""
    verts, faces, mats = [], [], []

    def box(c, half, mat):
        c, half = np.array(c), np.array(half)
        base = len(verts)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    verts.append(c + half * [sx, sy, sz])
        quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        for qd in quads:
            faces.append((mat, [base + i for i in qd]))

    def cylinder(c, r, half_len, mat, n=24):
        base = len(verts)
        for k in range(n):
            a = 2 * math.pi * k / n
            for z in (-half_len, half_len):
                verts.append(np.array([c[0] + r * math.cos(a), c[1] + r * math.sin(a), c[2] + z]))
        for k in range(n):
            a0, a1 = base + 2 * k, base + 2 * ((k + 1) % n)
            faces.append((mat, [a0, a1, a1 + 1, a0 + 1]))
        faces.append((mat, [base + 2 * k + 1 for k in range(n)]))
        faces.append((mat, [base + 2 * k for k in reversed(range(n))]))

    box((0, 0, 0), (0.25, 0.25, 0.35), "bus")
    box((0, 0.95, 0), (0.30, 0.68, 0.01), "panel")
    box((0, -0.95, 0), (0.30, 0.68, 0.01), "panel")
    box((0, 0.27, 0), (0.03, 0.02, 0.03), "bus")
    box((0, -0.27, 0), (0.03, 0.02, 0.03), "bus")
    cylinder((0.0, 0.0, 0.47), 0.11, 0.12, "camera")
    cylinder((0.0, 0.0, 0.595), 0.075, 0.006, "lens")
    box((0.18, 0.18, 0.37), (0.04, 0.04, 0.02), "tracker")   # star tracker head
    box((-0.15, 0.1, -0.37), (0.06, 0.06, 0.02), "bus")      # antenna patch

    mtl = {"bus": (0.80, 0.62, 0.25), "panel": (0.08, 0.12, 0.30), "camera": (0.10, 0.10, 0.11),
           "lens": (0.30, 0.45, 0.60), "tracker": (0.85, 0.85, 0.85)}
    if mtl_override:
        mtl = {k: mtl_override for k in mtl}
    with open(path.with_suffix(".mtl"), "w") as f:
        for name, kd in mtl.items():
            f.write(f"newmtl {name}\nKa 0.1 0.1 0.1\nKd {kd[0]} {kd[1]} {kd[2]}\nKs 0.3 0.3 0.3\nNs 30\n\n")
    with open(path, "w") as f:
        f.write(f"mtllib {path.with_suffix('.mtl').name}\n")
        for v in verts:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        cur = None
        for mat, idx in faces:
            if mat != cur:
                f.write(f"usemtl {mat}\n")
                cur = mat
            f.write("f " + " ".join(str(i + 1) for i in idx) + "\n")


def write_marker(path: Path, rgb):
    n = 128
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((8, 8, n - 8, n - 8), fill=rgb + (230,), outline=(255, 255, 255, 255), width=6)
    im.save(path)


# ---------------------------------------------------------------- sim data

def sat_tracks(run, windows, name, jd0, est=False, field=False):
    """Per-second states inside the windows, in J2000 (m) and quaternions."""
    t = run.col("t")
    keep = np.zeros(len(t), bool)
    for a, b in windows:
        keep |= (t >= a) & (t <= b)
    t = t[keep]
    jd = jd0 + t / 86400.0
    r = np.column_stack([run.col(f"r_{a}") for a in "xyz"])[keep]
    q = np.column_stack([run.col(c) for c in ("q_w", "q_x", "q_y", "q_z")])[keep]
    qe = np.column_stack([run.col(c) for c in ("qe_w", "qe_x", "qe_y", "qe_z")])[keep]
    mode = run.col("mode")[keep]
    est_valid = run.col("est_valid")[keep] > 0
    Rb = g.quat_to_dcm(q)
    Re = g.quat_to_dcm(qe)
    bore = Rb[:, :, 2]
    bore_e = Re[:, :, 2]

    def foot(dirs, valid):
        out = np.empty_like(r)
        hit = np.zeros(len(t), bool)
        for i in range(len(t)):
            # OpenSpace draws the Earth as a sphere of equatorial radius, so end the beams on that
            p = g.ray_ellipsoid(r[i], dirs[i], jd[i], radii=(g.R_EQ,) * 3) if valid[i] else None
            if p is None:
                out[i] = r[i] + BEAM_STUB * dirs[i]
            else:
                out[i], hit[i] = p, True
        return out, hit

    pointing = mode >= 2
    d = {"name": name, "t": t, "jd": jd, "r": r, "q": q, "qe": qe, "mode": mode,
         "ape": run.col("point_err")[keep], "ake": np.linalg.norm(run.vec("ke"), axis=1)[keep],
         "w": np.linalg.norm(run.vec("w"), axis=1)[keep], "st": run.col("st_valid")[keep],
         "m": np.linalg.norm(run.vec("m"), axis=1)[keep]}
    d["foot"], d["hit"] = foot(bore, pointing)
    if est:
        # q_true = q_est (x) exp(ke)  =>  ghost = q_true (x) exp(-GAIN ke), shown only while the MEKF runs
        ke = np.column_stack([run.col(f"ke_{a}") for a in "xyz"])[keep]
        ghost = []
        for qi, ki, ok in zip(q, ke, est_valid):
            th = -GHOST_GAIN * ki if ok else np.zeros(3)
            a = np.linalg.norm(th)
            dq = np.r_[1.0, 0, 0, 0] if a < 1e-12 else np.r_[math.cos(a / 2), math.sin(a / 2) * th / a]
            w1, x1, y1, z1 = qi
            w2, x2, y2, z2 = dq
            ghost.append([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                          w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
        d["q_ghost"] = np.array(ghost)
        d["ke_vec"] = ke
    if field:
        B = np.array([g.dipole_eci(r[i], jd[i]) for i in range(len(t))])
        d["b_dir"] = B / np.linalg.norm(B, axis=1)[:, None]
        mb = run.vec("m")[keep]
        m_eci = np.einsum("nij,nj->ni", Rb, mb)
        d["m_eci"] = m_eci / 5.0  # fraction of the 5 A m^2 limit
    return d


# ---------------------------------------------------------------- Lua

def lua_vec(v, fmt="{:.3f}"):
    return "{ " + ", ".join(fmt.format(x) for x in v) + " }"


def timeline_translation(jd, pos):
    rows = [f'      ["{g.utc_string(j)}"] = {{ Type = "StaticTranslation", Position = {lua_vec(p)} }}'
            for j, p in zip(jd, pos)]
    return '{\n    Type = "TimelineTranslation",\n    Keyframes = {\n' + ",\n".join(rows) + "\n    }\n  }"


def timeline_rotation(jd, quats):
    rows = []
    prev = None
    for j, q in zip(jd, quats):
        q = np.asarray(q, float)
        if prev is not None and q @ prev < 0:
            q = -q  # keep the sign continuous so slerp takes the short way
        prev = q
        rows.append(f'      ["{g.utc_string(j)}"] = {{ Type = "StaticRotation", Rotation = {lua_vec(q, "{:.8f}")} }}')
    return '{\n    Type = "TimelineRotation",\n    Keyframes = {\n' + ",\n".join(rows) + "\n    }\n  }"


def node(ident, parent, translation=None, rotation=None, renderable=None, gui_name=None, hidden=False):
    parts = [f'  Identifier = "{ident}"', f'  Parent = "{parent}"']
    tr = []
    if translation:
        tr.append(f"    Translation = {translation}")
    if rotation:
        tr.append(f"    Rotation = {rotation}")
    if tr:
        parts.append("  Transform = {\n" + ",\n".join(tr) + "\n  }")
    if renderable:
        parts.append(f"  Renderable = {renderable}")
    parts.append(f'  GUI = {{ Name = "{gui_name or ident}", Path = "/ADCS replay", Hidden = {str(hidden).lower()} }}')
    return "{\n" + ",\n".join(parts) + "\n}"


def write_asset(folder: Path, sat1: dict, cons: list[dict]):
    nodes = []

    def add(ident, *a, **k):
        nodes.append((ident, node(ident, *a, **k)))

    model = """{
    Type = "RenderableModel",
    GeometryFile = asset.resource("adcs_sat.obj"),
    ModelScale = 1.0,
    LightSources = { sun.LightSource },
    PerformShading = true,
    EnableFaceCulling = false,
    AmbientIntensity = 0.25
  }"""

    def line(start, end, color, width=2.0):
        return (f'{{\n    Type = "RenderableNodeLine",\n    StartNode = "{start}",\n    EndNode = "{end}",\n'
                f"    Color = {lua_vec(color, '{:.3f}')},\n    LineWidth = {width}\n  }}")

    def label(text, size=3.7, minmax=(10, 26)):
        # Size is log10 of the text scale. OpenSpace culls a label taller than the
        # framebuffer rather than clamping it, so keep it small enough for close views.
        return (f'{{\n    Type = "RenderableLabel",\n    Text = "{text}",\n    FontSize = 40.0,\n'
                f"    Size = {size},\n    MinMaxSize = {{ {minmax[0]}, {minmax[1]} }},\n"
                f'    OrientationOption = "Camera View Direction",\n    BlendMode = "Additive",\n'
                f"    EnableFading = false\n  }}")

    def arrow(start, end, color):
        return (f'{{\n    Type = "RenderableNodeArrow",\n    StartNode = "{start}",\n    EndNode = "{end}",\n'
                f"    Color = {lua_vec(color, '{:.3f}')},\n    Length = {ARROW_LEN},\n    UseRelativeLength = false,\n"
                f"    Width = 0.035,\n    ArrowHeadSize = 0.12,\n    PerformShading = false\n  }}")

    for sat, is_main in [(sat1, True)] + [(c, False) for c in cons]:
        sid = "ADCS_" + sat["name"].replace("-", "")
        pos = sid + "_Pos"
        add(pos, "EarthInertial", translation=timeline_translation(sat["jd"], sat["r"]), hidden=True)
        add(sid, pos, rotation=timeline_rotation(sat["jd"], sat["q"]), renderable=model, gui_name=sat["name"])
        add(sid + "_Label", pos, renderable=label(sat["name"]), hidden=True)
        add(sid + "_Foot", "EarthInertial", translation=timeline_translation(sat["jd"], sat["foot"]), hidden=True)
        # NodeLine adds its own node's world transform to the endpoints, so it sits at Root
        add(sid + "_Beam", "Root", renderable=line(pos, sid + "_Foot", (1.0, 1.0, 1.0)), gui_name=sat["name"] + " boresight")
        if "q_ghost" in sat:
            ghost_model = model.replace("adcs_sat.obj", "adcs_ghost.obj").replace(
                "AmbientIntensity = 0.25", "AmbientIntensity = 0.6,\n    Opacity = 0.55")
            add(sid + "_Ghost", pos, rotation=timeline_rotation(sat["jd"], sat["q_ghost"]), renderable=ghost_model,
                gui_name=sat["name"] + " MEKF estimate (error x100)")
            gb = g.quat_to_dcm(sat["q_ghost"])[:, :, 2] * 4.0
            add(sid + "_GhostTip", pos, translation=timeline_translation(sat["jd"], gb), hidden=True)
            add(sid + "_GhostBeam", "Root", renderable=line(pos, sid + "_GhostTip", (0.96, 0.45, 0.19), 2.5),
                gui_name="estimated boresight (error x100)")
        if "b_dir" in sat:
            add(sid + "_BTip", pos, translation=timeline_translation(sat["jd"], sat["b_dir"] * ARROW_LEN),
                hidden=True)
            add(sid + "_BArrow", pos, renderable=arrow(pos, sid + "_BTip", (0.15, 0.72, 0.58)),
                gui_name="magnetic field direction")
            mt = sat["m_eci"] * ARROW_LEN
            mt[np.linalg.norm(mt, axis=1) < 1e-3] = 1e-3  # NodeArrow needs distinct nodes
            add(sid + "_MTip", pos, translation=timeline_translation(sat["jd"], mt), hidden=True)
            add(sid + "_MArrow", pos, renderable=arrow(pos, sid + "_MTip", (0.95, 0.65, 0.0)),
                gui_name="magnetorquer dipole")

    add("ADCS_Site", "Earth",
        translation=(f'{{\n    Type = "GlobeTranslation",\n    Globe = "Earth",\n    Latitude = {g.geocentric_lat(scenes.SITE["lat"]):.5f},\n'
                     f'    Longitude = {scenes.SITE["lon"]},\n    Altitude = 15000.0,\n    UseHeightmap = false\n  }}'),
        # drawn after the atmosphere pass; in the opaque bin the deferred pass shades it black
        renderable=('{\n    Type = "RenderablePlaneImageLocal",\n    Texture = asset.resource("site.png"),\n'
                    '    Size = 30000.0,\n    Billboard = true,\n    RenderBinMode = "PostDeferredTransparent"\n  }'),
        gui_name="Target site")

    body = ['local sun = asset.require("scene/solarsystem/sun/transforms")',
            'asset.require("scene/solarsystem/planets/earth/earth")', ""]
    for ident, txt in nodes:
        body.append(f"local {ident} = {txt}\n")
    body.append("asset.onInitialize(function()")
    body += [f"  openspace.addSceneGraphNode({ident})" for ident, _ in nodes]
    body.append("end)\n\nasset.onDeinitialize(function()")
    body += [f"  openspace.removeSceneGraphNode({ident})" for ident, _ in reversed(nodes)]
    body.append("end)\n")
    body.append('asset.meta = { Name = "LEO ADCS replay", Author = "Andrew Simon", '
                'Description = "Attitude and boresights from the leo-adcs-sim logs." }\n')
    (folder / "adcs.asset").write_text("\n".join(body), encoding="utf-8")


def write_profile(path: Path, et0: float):
    import json
    profile = {
        "version": {"major": 1, "minor": 5},
        "assets": ["base_blank", "base_keybindings", "scene/solarsystem/sun/sun", "scene/solarsystem/sun/glare",
                   "scene/solarsystem/planets/earth/earth", "scene/solarsystem/planets/earth/layers/default_layers",
                   "scene/digitaluniverse/stars", "${USER_ASSETS}/adcs/adcs"],
        "camera": {"type": "setNavigationState", "anchor": "ADCS_SAT1", "aim": "", "frame": "ADCS_SAT1",
                   "position": {"x": 6.0, "y": 0.0, "z": 0.0}, "up": {"x": 0.0, "y": 0.0, "z": 1.0}, "yaw": 0.0},
        "time": {"type": "absolute", "value": g.utc_string(g.J2000_JD + (et0 - g.TT_MINUS_UTC) / 86400)[:19],
                 "is_paused": True},
        "delta_times": [1.0, 10.0, 60.0, 600.0],
        # ESRI World Imagery only: cloud- and snow-free, and one source at every zoom level,
        # so there are no seams between imagery layers. No planet trails.
        "properties": [{"type": "setPropertyValueSingle", "name": f"Scene.{k}", "value": v} for k, v in [
            ("Earth.Renderable.Layers.ColorLayers.ESRI_World_Imagery.Enabled", "true"),
            ("Earth.Renderable.Layers.ColorLayers.Blue_Marble.Enabled", "false"),
            ("Earth.Renderable.Layers.ColorLayers.ESRI_VIIRS_Combo.Enabled", "false"),
            ("EarthTrail.Renderable.Enabled", "false"), ("MoonTrail.Renderable.Enabled", "false")]],
        "meta": {"name": "LEO ADCS replay", "author": "Andrew Simon", "version": "1.0",
                 "description": "Replay of the leo-adcs-sim scenarios."},
    }
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")


def main():
    BUILD.mkdir(exist_ok=True)
    print("running scenarios...")
    sat1_run, cons_runs = scenes.run_all()
    jd1 = float(sat1_run.settings.get("epoch_jd", 2461267.5))
    sat1 = sat_tracks(sat1_run, SAT1_WINDOWS, "SAT-1", jd1, est=True, field=True)
    sat1["summary"] = sat1_run.summary
    cons = [sat_tracks(r, [CONS_WINDOW], n, r.settings["epoch_jd"]) for r, n in zip(cons_runs, CONS_NAMES)]

    folder = user_dir() / "data" / "assets" / "adcs"
    folder.mkdir(parents=True, exist_ok=True)
    write_model(folder / "adcs_sat.obj")
    write_model(folder / "adcs_ghost.obj", mtl_override=(0.96, 0.45, 0.19))
    write_marker(folder / "site.png", (230, 60, 50))
    write_asset(folder, sat1, cons)
    write_profile(user_dir() / "data" / "profiles" / "adcs.profile", g.et_from_jd(jd1))

    flat = {}
    for s in [sat1] + cons:
        for k, v in s.items():
            if isinstance(v, np.ndarray):
                flat[f"{s['name']}|{k}"] = v
    flat["sat1_summary"] = np.array([sat1["summary"]["detumble_end_s"], sat1["summary"]["point_start_s"]])
    np.savez_compressed(BUILD / "replay_data.npz", **flat)
    size = (folder / "adcs.asset").stat().st_size / 1e6
    print(f"wrote {folder} (asset {size:.1f} MB) and {BUILD / 'replay_data.npz'}")
    for c in cons:
        tr = c["mode"] == 3
        print(c["name"], "tracking", c["t"][tr].min(), "-", c["t"][tr].max(), "s")


if __name__ == "__main__":
    main()
