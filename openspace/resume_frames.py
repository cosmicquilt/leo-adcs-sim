"""Cut adcs_replay.osrectxt from one frame to the end, after a still warm-up on that frame so
map tiles can load, for resuming a render the graphics driver cut short. The warm-up frames
are exported too and dropped afterwards. With <end>, the cut stops after that frame, for
re-rendering a stretch in the middle.  python openspace/resume_frames.py <start> [warm-up frames] [end]"""
import sys
from make_scene import user_dir

FPS = 30
rec = user_dir() / "recordings"
lines = (rec / "adcs_replay.osrectxt").read_text().splitlines()
start = int(sys.argv[1])
WARM = int(sys.argv[2]) if len(sys.argv) > 2 else 150
END = int(sys.argv[3]) if len(sys.argv) > 3 else None
assert start >= 2, "from the start, use adcs_replay.osrectxt itself"


def frame(line):
    """The replay frame a line belongs to: cameras sit at k/FPS, their scripts at (k-1.5)/FPS."""
    ts = float(line.split()[1])
    if line.startswith("camera"):
        return round(ts * FPS)
    return 0 if ts == 0 else round(ts * FPS + 1.5)


cams = [l for l in lines if l.startswith("camera")]
first = cams[start].split(" ", 2)  # ["camera", ts, "et x y z q... scale - anchor"]
et = first[2].split()[0]
entries = []
# every visibility toggle before the start frame, in order, before the warm-up
for l in lines[1:]:
    if l.startswith("script") and "setTime" not in l and frame(l) < start:
        entries.append((0.0, len(entries), "script 0.0 " + et + " " + l.split(" ", 3)[3]))
for j in range(WARM):
    entries.append((max(0.0, (j - 1.5) / FPS), len(entries), f"script {max(0.0, (j - 1.5) / FPS)!r} {et} 1 openspace.time.setTime({et})"))
    entries.append((j / FPS, len(entries), f"camera {j / FPS!r} {first[2]}"))
for l in lines[1:]:
    k = frame(l)
    if k < start or (END is not None and k > END):
        continue
    j = k - start + WARM
    ts = j / FPS if l.startswith("camera") else (j - 1.5) / FPS
    kind, _, rest = l.split(" ", 2)
    entries.append((ts, len(entries), f"{kind} {ts!r} {rest}"))
if END is not None:  # playback stops on its last keyframe without rendering it, so repeat the last one
    j = END - start + WARM + 1
    entries.append((j / FPS, len(entries), f"camera {j / FPS!r} {cams[END].split(' ', 2)[2]}"))
(rec / "adcs_resume.osrectxt").write_text("\n".join([lines[0]] + [e[2] for e in sorted(entries)]) + "\n")
last = END if END is not None else len(cams) - 2
print(f"resume from frame {start}: {WARM} warm-up frames, then {last - start + 1} replay frames")
