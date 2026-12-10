"""Add captions and telemetry to exported replay frames, then encode the clip.

    python openspace/overlay.py <exported frame folder> [--out media/adcs_replay.mp4]

Reads openspace/build/frames.json (written by make_replay.py) for each frame's
simulation time and telemetry, draws a caption, a status line and a legend in
OpenSpace's own mono font (as in the sgl-openspace clips), and encodes a 1080p H.264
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
# OpenSpace's own "Mono" font (Bitstream Vera Sans Mono), the font of its screen text, so the
# captions match the look of OpenSpace's built-in labels
FONT_SUB = Path("data", "fonts", "Bitstream-Vera-Sans-Mono", "VeraMono.ttf")
INK = (255, 255, 255, 255)
INK2 = (215, 215, 215, 255)
BAND = (0, 0, 0, 102)  # translucent black band behind each line of text (40 %)
WHITE_BEAM, GHOST = (255, 255, 255, 255), (214, 95, 249, 255)  # ghost: #D65FF9
TEAL, YELLOW = (38, 184, 148, 255), (242, 166, 0, 255)

# One sentence per part of the replay, centred at the bottom
CAPTIONS = {
    "title": "A replay of simulation output: a 50 kg smallsat in a 550 km dawn-dusk orbit",
    "detumble": "Detumbling with B-dot: magnetorquers only, the field direction comes from the magnetometer",
    "slew": "First star-tracker fix initializes the MEKF, then the wheels slew to nadir, capped at 0.5 deg/s",
    "orbit": "Nadir pointing: reaction wheels hold the camera on nadir, magnetorquers dump wheel momentum",
    "outage": "A 15-minute star-tracker outage: the MEKF falls back to gyro and magnetometer",
    "constellation": "Four satellites, one ground site: each tracks it in turn as it passes, then returns to nadir",
    "end": "C++ simulation and flight-software models; simulated data, not flight data",
}
# What the coloured lines in the scene are, above the caption
LEGENDS = {
    "detumble": [(TEAL, "magnetic field direction"), (YELLOW, "commanded magnetic dipole, limit 5 A m\u00b2 per axis")],
    "slew": [(WHITE_BEAM, "camera boresight")],
    "orbit": [(WHITE_BEAM, "camera boresight")],
    "outage": [(WHITE_BEAM, "true attitude and boresight"), (GHOST, "MEKF estimate, its error drawn 100x larger")],
    "constellation": [(None, "TRACK: pointing error to the site (truth)")],
}
MODES = {0: "DETUMBLE", 1: "ACQUIRE", 2: "NADIR", 3: "TRACK"}
# Sizes and centre lines in pixels at 1080p, measured from the sgl-openspace clip
CAPTION_PX, STATUS_PX, LEGEND_PX = 30, 28, 22
CAPTION_Y, STATUS_Y, LEGEND_Y = 998, 57, 950


def mono_font() -> Path:
    from make_scene import user_dir
    return user_dir().parent / FONT_SUB


def fmt_angle(deg):
    return f"{deg * 3600:.0f}\"" if deg < 0.5 else f"{deg:.1f} deg"


def status(row: dict) -> str:
    """The line at the top: simulation time and the numbers that matter in this part."""
    beat = row["beat"]
    if beat == "title":
        return "LEO ADCS simulator"
    if beat == "end":
        return "github.com/cosmicquilt/leo-adcs-sim"
    parts = [f"sim time {row['t']:,.0f} s"]
    if beat == "constellation":
        parts.append("   ".join(f"{n} {MODES[c['mode']]}" + (f" {fmt_angle(c['ape'])}" if c["mode"] == 3 else "")
                                for n, c in zip("ABCD", row["sats"])))
    else:
        parts += [MODES[row["mode"]], f"body rate {row['rate']:.2f} deg/s"]
        if beat == "detumble":
            parts.append(f"dipole {row['m']:.1f} A m\u00b2")
        elif beat in ("slew", "orbit"):
            parts.append(f"pointing error {fmt_angle(row['ape'])}")
        else:
            parts.append(f"star tracker {'valid' if row['st'] else 'NO DATA'}")
            parts.append(f"knowledge error {row['ake']:.0f}\"")
    return "  -  ".join(parts)


def padded_status(rows: list[dict]) -> list[str]:
    """Each part's status padded to its longest, so its left edge stays put as numbers change."""
    lines = [status(r) for r in rows]
    width = {}
    for r, line in zip(rows, lines):
        width[r["beat"]] = max(width.get(r["beat"], 0), len(line))
    return [line.ljust(width[r["beat"]]) for r, line in zip(rows, lines)]


class Fonts:
    def __init__(self, k: float):
        path = str(mono_font())
        self.caption = ImageFont.truetype(path, round(CAPTION_PX * k))
        self.status = ImageFont.truetype(path, round(STATUS_PX * k))
        self.legend = ImageFont.truetype(path, round(LEGEND_PX * k))
        self.k = k


def banded(d: ImageDraw.ImageDraw, cx: float, cy: float, width: float, font, k: float):
    """The translucent band behind a line of text, centred on (cx, cy)."""
    h = font.size * 1.45
    pad = font.size * 0.6
    d.rectangle((cx - width / 2 - pad, cy - h / 2, cx + width / 2 + pad, cy + h / 2), fill=BAND)


def draw(img: Image.Image, row: dict, status_line: str, f: Fonts):
    """Caption at the bottom, status at the top, the legend above the caption, all centred."""
    d = ImageDraw.Draw(img, "RGBA")
    W, H = img.size
    k = f.k
    cx = W / 2
    # the caption band is as wide as the longest caption, so it doesn't change size between parts
    cap_w = max(d.textlength(t, font=f.caption) for t in CAPTIONS.values())
    banded(d, cx, CAPTION_Y * k, cap_w, f.caption, k)
    d.text((cx, CAPTION_Y * k), CAPTIONS[row["beat"]], font=f.caption, fill=INK, anchor="mm")
    if status_line.strip():
        tw = d.textlength(status_line, font=f.status)
        banded(d, cx, STATUS_Y * k, tw, f.status, k)
        d.text((cx, STATUS_Y * k), status_line, font=f.status, fill=INK, anchor="mm")
    items = LEGENDS.get(row["beat"], [])
    if items:
        dash, gap, between = 36 * k, 12 * k, 48 * k
        widths = [(dash + gap if c else 0) + d.textlength(t, font=f.legend) for c, t in items]
        total = sum(widths) + between * (len(items) - 1)
        banded(d, cx, LEGEND_Y * k, total, f.legend, k)
        x = cx - total / 2
        for (color, text), w in zip(items, widths):
            xx = x
            if color:
                d.line((xx, LEGEND_Y * k, xx + dash, LEGEND_Y * k), fill=color, width=max(2, round(4 * k)))
                xx += dash + gap
            d.text((xx, LEGEND_Y * k), text, font=f.legend, fill=INK2, anchor="lm")
            x += w + between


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
    fonts, status_lines = Fonts(1.0), padded_status(rows)
    for i, (p, row) in enumerate(zip(pngs, rows)):
        img = Image.open(p).convert("RGB").resize((1920, 1080), Image.LANCZOS)
        draw(img, row, status_lines[i], fonts)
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
