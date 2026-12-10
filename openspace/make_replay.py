"""Write the replay as an OpenSpace session recording, one camera keyframe per frame.

    python openspace/make_replay.py          # after make_scene.py
    -> <user>/recordings/adcs_replay.osrectxt and openspace/build/frames.json

Beats: title, detumble (B-dot), acquisition slew, pull back to orbit, star-tracker
outage seen from near the ground (true vs. estimated boresight), and a
four-satellite pass where each satellite tracks a ground site in turn.
Simulation time runs at a different rate in each beat; frames.json records the
simulation time and telemetry for every frame so overlay.py can label them.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import osgeom as g  # noqa: E402
import scenes  # noqa: E402
from make_scene import BUILD, CONS_NAMES, user_dir  # noqa: E402
from satmodel import FINISHES  # noqa: E402

FPS = 30
CLOSE = 5.0  # m: camera distance for the close-up beats (wingspan 3.1 m, field arrows 2.2 m)
SP = "openspace.setPropertyValueSingle"


class Track:
    """Linear interpolation of a satellite's 1 Hz samples, the same way
    TimelineTranslation/TimelineRotation interpolate them."""

    def __init__(self, data, name):
        self.d = {k.split("|")[1]: data[k] for k in data.files if k.startswith(name + "|")}
        self.t = self.d["t"]

    def at(self, key, t):
        v = self.d[key]
        if v.ndim == 1:
            return float(np.interp(t, self.t, v))
        return np.array([np.interp(t, self.t, v[:, i]) for i in range(v.shape[1])])

    def lvlh(self, t):
        r = self.at("r", t)
        v = (self.at("r", t + 0.5) - self.at("r", t - 0.5))
        rh = r / np.linalg.norm(r)
        n = np.cross(rh, v)
        n /= np.linalg.norm(n)
        return rh, np.cross(n, rh), n  # radial, along-track, orbit normal


def sat_id(name):
    return "ADCS_" + name.replace("-", "")


def enabled(ident, on):
    return f"{SP}('Scene.{ident}.Renderable.Enabled', {str(on).lower()})"


def main():
    data = np.load(BUILD / "replay_data.npz")
    s1 = Track(data, "SAT-1")
    cons = [Track(data, n) for n in CONS_NAMES]
    jd1 = float(s1.d["jd"][0] - s1.t[0] / 86400.0)
    jdc = float(cons[0].d["jd"][0] - cons[0].t[0] / 86400.0)
    detumble_end = float(data["sat1_summary"][0])
    locked = float(s1.t[np.where((s1.d["mode"] >= 2) & (s1.d["ape"] < math.radians(0.1)))[0][0]])

    frames = []  # dicts: et, anchor, cam (J2000, rel. to anchor), look (J2000 point rel. anchor), up, beat, info
    events = {}  # frame index -> scripts

    def at_frame(*scripts):
        events.setdefault(len(frames), []).extend(scripts)

    def sat1_frame(t, beat, dist, offset_dir, look_shift=np.zeros(3)):
        rh, ah, nh = s1.lvlh(t)
        d = offset_dir[0] * ah + offset_dir[1] * rh + offset_dir[2] * nh
        d /= np.linalg.norm(d)
        frames.append({"et": g.et_from_jd(jd1 + t / 86400), "anchor": "ADCS_SAT1", "cam": dist * d,
                       "look": look_shift[0] * ah + look_shift[1] * rh + look_shift[2] * nh, "up": rh,
                       "beat": beat, "sat": "SAT-1", "t": t})

    parts = tuple("" if f == "body" else "_" + f.capitalize() for f in FINISHES)  # one model per shader
    sat1_all = [sat_id("SAT-1") + x for x in parts] + [sat_id("SAT-1") + "_Beam"]  # beam hidden until the slew
    sat1_extras = [sat_id("SAT-1") + x for x in ("_BArrow", "_MArrow")]
    cons_all = [sat_id(n) + x for n in CONS_NAMES for x in parts + ("_Beam", "_Label")]

    # ---- Title (3 s): tumbling at 1x
    ghost = [sat_id("SAT-1") + "_Ghost", sat_id("SAT-1") + "_GhostBeam"]
    at_frame(*[enabled(i, True) for i in sat1_all + sat1_extras],
             *[enabled(i, False) for i in cons_all + ghost + [sat_id("SAT-1") + "_Beam", sat_id("SAT-1") + "_Label",
                                                              "ADCS_Site"]])
    view = np.array([0.61, 0.32, 0.73])  # wings broadside and sunlit in the opening shot
    t = 0.0
    for _ in range(3 * FPS):
        sat1_frame(t, "title", CLOSE, view)
        t += 1.0 / FPS

    # ---- Detumble: simulation time paced so the body turns at most ~160 deg/s on screen
    while t < detumble_end + 30:
        w = max(math.degrees(s1.at("w", t)), 0.3)
        sat1_frame(t, "detumble", CLOSE, view)
        t += min(160.0 / w, 120.0) / FPS
    # ---- Acquire and slew to nadir at 30x, the camera easing back and round
    t0, t1 = t, locked + 60
    n = int((t1 - t0) / 30 * FPS)
    at_frame(*[enabled(i, False) for i in sat1_extras], enabled(sat_id("SAT-1") + "_Beam", True))
    for k in range(n):
        u = g.smooth(k / n)
        view_k = (1 - u) * view + u * np.array([-0.55, 0.15, 0.82])
        sat1_frame(t0 + (t1 - t0) * k / n, "slew", CLOSE + (32.0 - CLOSE) * u, view_k)
    t = t1
    # ---- Pull back to orbit (5 s at 60x): distance 32 m -> 2,500 km, log-spaced
    n = 5 * FPS
    at_frame(enabled(sat_id("SAT-1") + "_Label", True))
    for k in range(n):
        u = g.smooth(k / n)
        dist = 32.0 * (2.5e6 / 32.0) ** u
        view_k = (1 - u) * np.array([-0.55, 0.15, 0.82]) + u * np.array([-0.35, 0.55, 0.75])
        sat1_frame(t + 60.0 * k / FPS, "orbit", dist, view_k)

    # ---- Outage (100x): the MEKF estimate as a purple ghost, its error drawn 100x larger
    at_frame(enabled(sat_id("SAT-1") + "_Label", False), *[enabled(i, True) for i in ghost])
    t0, t1 = 11850.0, 13150.0
    n = int((t1 - t0) / 100 * FPS)
    for k in range(n):
        sat1_frame(t0 + (t1 - t0) * k / n, "outage", CLOSE + 0.8, np.array([0.15, 0.25, 1.0]),
                   look_shift=np.array([0.0, -0.6, 0.0]))

    # ---- Constellation pass over the site (30x), camera fixed relative to the ground
    at_frame(*[enabled(i, False) for i in sat1_all + ghost],
             *[enabled(i, True) for i in cons_all + ["ADCS_Site"]])
    site_ecef = g.geodetic_to_ecef(scenes.SITE["lat"], scenes.SITE["lon"])
    lat, lon = math.radians(scenes.SITE["lat"]), math.radians(scenes.SITE["lon"])
    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    north = np.array([-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)])
    up = np.cross(east, north)
    cam_enu = 1500e3 * east - 500e3 * north + 1700e3 * up
    look_enu = -150e3 * east + 0e3 * north + 250e3 * up
    t0, t1 = 420.0, 1140.0
    n = int((t1 - t0) / 30 * FPS)
    for k in range(n):
        t = t0 + (t1 - t0) * k / n
        jd = jdc + t / 86400
        R = g.ecef_to_eci(jd)
        site = R @ site_ecef
        frames.append({"et": g.et_from_jd(jd), "anchor": "ADCS_Site", "cam": R @ cam_enu, "look": R @ look_enu,
                       "up": R @ north, "beat": "constellation", "sat": None, "t": t})
    # ---- End card: hold the last view 3 s
    for _ in range(3 * FPS):
        frames.append(dict(frames[-1], beat="end"))

    write_recording(frames, events)
    write_frames_json(frames, s1, cons)


def write_recording(frames, events):
    entries = []
    # Playback stops on the last keyframe without rendering it, so repeat the last frame once;
    # overlay.py drops any extra exported frames.
    for k, fr in enumerate(frames + frames[-1:]):
        ts, et = k / FPS, float(fr["et"])
        sts = max(0.0, (k - 1.5) / FPS)
        for s in [f"openspace.time.setTime({et!r})"] + events.get(k, []):
            entries.append((sts, len(entries), f"script {sts!r} {et!r} 1 {s}"))
        cam_g = [float(x) for x in g.J2000_TO_GAL @ fr["cam"]]
        fwd_g = g.J2000_TO_GAL @ (fr["look"] - fr["cam"])
        up_g = g.J2000_TO_GAL @ fr["up"]
        q = [float(x) for x in g.look_quat(fwd_g, up_g)]
        subject = float(np.linalg.norm(fr["look"] - fr["cam"]))
        scale = 50.0 / max(subject, 1e-3)
        entries.append((ts, len(entries), f"camera {ts!r} {et!r} {cam_g[0]!r} {cam_g[1]!r} {cam_g[2]!r} "
                                          f"{q[0]!r} {q[1]!r} {q[2]!r} {q[3]!r} {scale!r} - {fr['anchor']}"))
    path = user_dir() / "recordings" / "adcs_replay.osrectxt"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["OpenSpace_record/playback03.00A"] + [e[2] for e in sorted(entries)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    beats = {}
    for k, fr in enumerate(frames):
        beats.setdefault(fr["beat"], [k, k])[1] = k
    print(f"wrote {path}: {len(frames)} frames, {len(frames) / FPS:.1f} s")
    for b, (a, z) in beats.items():
        print(f"  {b:14s} frames {a:5d}-{z:5d}  ({(z - a + 1) / FPS:.1f} s)")


def write_frames_json(frames, s1, cons):
    out = []
    for fr in frames:
        t = fr["t"]
        row = {"beat": fr["beat"], "t": t}
        if fr["sat"] == "SAT-1":
            row.update(mode=int(round(s1.at("mode", t))), rate=math.degrees(s1.at("w", t)),
                       ape=math.degrees(s1.at("ape", t)), ake=s1.at("ake", t) / g.ARCSEC,
                       st=bool(s1.at("st", t) > 0.5), m=s1.at("m", t),
                       )
        else:
            row["sats"] = [{"mode": int(round(c.at("mode", t))), "ape": math.degrees(c.at("ape", t))} for c in cons]
        out.append(row)
    (BUILD / "frames.json").write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
