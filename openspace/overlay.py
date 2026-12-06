"""Add captions and telemetry to exported replay frames, then encode the clip.

    python openspace/overlay.py <exported frame folder> [--out media/adcs_replay.mp4]

Reads openspace/build/frames.json (written by make_replay.py) for each frame's
simulation time and telemetry, draws a caption panel, and encodes a 1080p H.264
clip and a short GIF for the README with ffmpeg.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FONT = "C:/Windows/Fonts/segoeui.ttf"
FONT_B = "C:/Windows/Fonts/segoeuib.ttf"
INK = (240, 240, 240, 255)
INK2 = (190, 190, 190, 255)
WHITE_BEAM, ORANGE = (255, 255, 255, 255), (244, 114, 48, 255)
TEAL, YELLOW = (38, 184, 148, 255), (242, 166, 0, 255)

TITLES = {
    "title": ("LEO ADCS simulator", "Replay of simulation output: 50 kg smallsat, 550 km dawn-dusk orbit"),
    "detumble": ("1  Detumbling with B-dot", "Magnetorquers only; the field direction comes from the magnetometer"),
    "slew": ("2  First star-tracker fix, then a slew to nadir", "MEKF initialized; reaction wheels, slew capped at 0.5 deg/s"),
    "orbit": ("3  Nadir pointing", "Reaction wheels hold the camera on nadir; magnetorquers dump wheel momentum"),
    "outage": ("4  Star-tracker outage (15 min)", "The MEKF falls back to gyro + magnetometer; the orange ghost is its estimate"),
    "constellation": ("5  Four satellites, one ground site", "Each tracks the site in turn as it passes, then returns to nadir"),
    "end": ("github.com/andrewsimonaws-hash/leo-adcs-sim", "C++ simulation and flight-software models; simulated data, not flight data"),
}
MODES = {0: "DETUMBLE", 1: "ACQUIRE", 2: "NADIR", 3: "TRACK"}


def fmt_angle(deg):
    return f"{deg * 3600:.0f}\"" if deg < 0.5 else f"{deg:.1f} deg"


def draw(img: Image.Image, row: dict, scale: float):
    d = ImageDraw.Draw(img, "RGBA")
    W, H = img.size
    s = scale
    f_title = ImageFont.truetype(FONT_B, int(34 * s))
    f_sub = ImageFont.truetype(FONT, int(22 * s))
    f_tel = ImageFont.truetype(FONT, int(24 * s))
    beat = row["beat"]
    title, sub = TITLES[beat]
    x0, y0 = int(48 * s), int(H - 48 * s)

    lines = []  # (text, color, swatch)
    if beat in ("detumble", "slew", "orbit", "outage"):
        lines.append((f"mode {MODES[row['mode']]}    body rate {row['rate']:.2f} deg/s", INK, None))
        if beat == "detumble":
            lines.append((f"|commanded dipole| {row['m']:.1f} A m\u00b2 (limit 5 per axis)", INK, None))
            lines.append(("magnetic field direction", INK2, TEAL))
            lines.append(("commanded magnetic dipole", INK2, YELLOW))
        elif beat in ("slew", "orbit"):
            lines.append((f"pointing error {fmt_angle(row['ape'])}", INK, None))
            lines.append(("camera boresight", INK2, WHITE_BEAM))
        else:
            st = "valid" if row["st"] else "NO DATA"
            lines.append((f"star tracker {st}    knowledge error {row['ake']:.0f}\"", INK, None))
            lines.append(("true attitude and boresight", INK2, WHITE_BEAM))
            lines.append(("MEKF estimate, its error drawn 100x larger", INK2, ORANGE))
    elif beat == "constellation":
        parts = [f"{n} {MODES[c['mode']]}" + (f" {fmt_angle(c['ape'])}" if c["mode"] == 3 else "")
                 for n, c in zip(("A", "B", "C", "D"), row["sats"])]
        lines.append(("    ".join(parts), INK, None))
        lines.append(("TRACK: pointing error to the site (truth)", INK2, None))

    lh = int(34 * s)
    h_panel = int(110 * s) + lh * len(lines)
    w_panel = int(1060 * s)
    d.rounded_rectangle((x0 - 24 * s, y0 - h_panel, x0 - 24 * s + w_panel, y0 + 18 * s), radius=int(14 * s),
                        fill=(10, 10, 10, 170))
    y = y0 - h_panel + int(14 * s)
    d.text((x0, y), title, font=f_title, fill=INK)
    y += int(48 * s)
    d.text((x0, y), sub, font=f_sub, fill=INK2)
    y += int(44 * s)
    for text, color, swatch in lines:
        xx = x0
        if swatch:
            d.line((xx, y + lh * 0.45, xx + 36 * s, y + lh * 0.45), fill=swatch, width=max(2, int(4 * s)))
            xx += int(50 * s)
        d.text((xx, y), text, font=f_tel, fill=color)
        y += lh
    clock = f"sim time {row['t']:,.0f} s" if beat != "end" else ""
    if clock:
        tw = d.textlength(clock, font=f_sub)
        d.text((W - tw - 48 * s, int(36 * s)), clock, font=f_sub, fill=INK2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "media" / "adcs_replay.mp4")
    ap.add_argument("--gif", type=Path, default=REPO / "media" / "adcs_replay.gif")
    ap.add_argument("--keep", action="store_true", help="keep the composited frames")
    args = ap.parse_args()
    rows = json.loads((HERE / "build" / "frames.json").read_text())
    pngs = sorted(args.frames.glob("*.png"))
    if len(pngs) < len(rows):
        raise SystemExit(f"{len(pngs)} frames exported but frames.json has {len(rows)}")
    pngs = pngs[:len(rows)]
    tmp = Path(tempfile.mkdtemp(prefix="adcs_overlay_"))
    for i, (p, row) in enumerate(zip(pngs, rows)):
        img = Image.open(p).convert("RGB").resize((1920, 1080), Image.LANCZOS)
        draw(img, row, 1080 / 1080 * 0.9)
        img.save(tmp / f"{i:05d}.png")
    args.out.parent.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-x264-params", "keyint=60:aq-mode=3:mvrange=511", "-movflags", "+faststart", str(args.out)],
                   check=True)
    # README GIF: the constellation beat, 800 px wide, every 2nd frame
    beats = [r["beat"] for r in rows]
    a = beats.index("constellation")
    b = len(beats) - 1 - beats[::-1].index("constellation")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-start_number", str(a), "-framerate", "30",
                    "-i", str(tmp / "%05d.png"), "-frames:v", str(b - a + 1),
                    "-vf", "select='not(mod(n,2))',setpts=N/15/TB,scale=800:-1:flags=lanczos,split[x][y];"
                           "[x]palettegen=stats_mode=diff[p];[y][p]paletteuse=dither=none",
                    "-r", "15", str(args.gif)], check=True)
    if not args.keep:
        shutil.rmtree(tmp)
    print(f"wrote {args.out} and {args.gif}")


if __name__ == "__main__":
    main()
