"""Cut a short test recording out of adcs_replay.osrectxt: chosen frames, each held
for a number of frames so map tiles can load.  python openspace/test_frames.py 300 420 1300"""
import sys
from pathlib import Path
from make_scene import user_dir

HOLD, FPS = 45, 30
src = user_dir() / "recordings" / "adcs_replay.osrectxt"
lines = src.read_text().splitlines()
cams = [l for l in lines if l.startswith("camera")]
scripts = [l for l in lines if l.startswith("script") and "setTime" not in l]
out = [lines[0]]
picks = [int(a) for a in sys.argv[1:]]
k = 0
for f in picks:
    p = cams[f].split()
    # replay every visibility toggle up to this frame, in order, at the start of its hold
    for sl in scripts:
        if float(sl.split()[1]) <= f / FPS:
            out.append(" ".join(["script", repr(max(0.0, (k - 1.5) / FPS)), p[2]] + sl.split()[3:]))
    for _ in range(HOLD):
        ts = k / FPS
        out.append(f"script {max(0.0, (k - 1.5) / FPS)!r} {p[2]} 1 openspace.time.setTime({p[2]})")
        out.append(" ".join(["camera", repr(ts)] + p[2:]))
        k += 1
(user_dir() / "recordings" / "adcs_test.osrectxt").write_text("\n".join(out) + "\n")
print("frames", k)
