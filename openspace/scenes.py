"""The two simulated scenarios shown in the OpenSpace replay.

SAT-1: configs/default.cfg as is (dawn-dusk orbit, tumble, detumble, slew,
nadir pointing, a 15-minute star-tracker outage).

Constellation: four satellites in one plane, two minutes apart, already
pointing at nadir, each tracking a ground site in turn as it passes. The orbit
plane is solved so the first satellite passes about 170 km cross-track of the
site at a chosen time, in daylight.
"""

from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
import adcs_harness as h  # noqa: E402
import osgeom as g  # noqa: E402

# Ground site: northern Sierra Nevada foothills, California (a wildfire-prone area).
SITE = {"lat": 39.76, "lon": -121.62, "name": "target site"}
CONSTELLATION_EPOCH = datetime(2026, 8, 15, 19, 0, 0, tzinfo=timezone.utc)
PASS_AFTER = 600.0     # s after the epoch when the first satellite passes the site
SPACING = 120.0        # s between satellites
N_SATS = 4
CROSS_TRACK_DEG = 1.5  # site offset from the ground track, deg of Earth arc (~170 km)
INC_DEG = 97.6
ALT_KM = 550.0
MAX_OFF_NADIR = 50.0   # deg: start tracking once the site is this close to nadir
SLEW_RATE = 0.9        # deg/s: faster slews than the default 0.5, still under the star tracker's 1 deg/s


def solve_plane(jd_pass: float, cross_track_deg: float):
    """RAAN and argument of latitude at jd_pass for a circular orbit that passes
    cross_track_deg from the site on a descending (daytime for this geometry) pass."""
    p = g.ecef_to_eci(jd_pass) @ g.geodetic_to_ecef(SITE["lat"], SITE["lon"])
    p = p / np.linalg.norm(p)
    inc, delta = math.radians(INC_DEG), math.radians(cross_track_deg)
    rho, phi = math.hypot(p[0], p[1]), math.atan2(p[1], p[0])
    k = (math.sin(delta) - math.cos(inc) * p[2]) / (math.sin(inc) * rho)
    for raan in (phi + math.asin(k), phi + math.pi - math.asin(k)):
        N = np.array([math.cos(raan), math.sin(raan), 0.0])
        M = np.array([-math.sin(raan) * math.cos(inc), math.cos(raan) * math.cos(inc), math.sin(inc)])
        u = math.atan2(p @ M, p @ N)
        vdir = -math.sin(u) * N + math.cos(u) * M
        if vdir[2] < 0:  # descending
            return math.degrees(raan) % 360, math.degrees(u) % 360
    raise RuntimeError("no descending solution")


def constellation_settings() -> list[dict]:
    jd0 = g.jd_from_utc(CONSTELLATION_EPOCH)
    raan, u_pass = solve_plane(jd0 + PASS_AFTER / 86400, CROSS_TRACK_DEG)
    n = math.sqrt(3.986004418e14 / (6378137.0 + ALT_KM * 1e3) ** 3)
    out = []
    for k in range(N_SATS):
        u0 = u_pass - math.degrees(n * (PASS_AFTER + k * SPACING))
        out.append({
            "seed": 101 + k, "epoch_jd": jd0, "duration": PASS_AFTER + (N_SATS - 1) * SPACING + 420,
            "start_pointing": 1, "st_outage": "0,0", "alt_km": ALT_KM, "inc_deg": INC_DEG,
            "raan_deg": raan, "arglat_deg": u0 % 360,
            "target_lat_deg": SITE["lat"], "target_lon_deg": SITE["lon"],
            "target_max_off_nadir_deg": MAX_OFF_NADIR, "fsw_slew_rate_deg_s": SLEW_RATE,
        })
    return out


def run_all():
    sat1 = h.run({})
    cons = h.run_many(constellation_settings())
    return sat1, cons


if __name__ == "__main__":
    sat1, cons = run_all()
    print("SAT-1", sat1.summary)
    for r in cons:
        t = r.col("t")
        tr = r.col("mode") == 3
        pe = r.col("point_err") / g.ARCSEC
        span = (t[tr].min(), t[tr].max()) if tr.any() else None
        settled = tr & (np.convolve(tr, np.ones(60), "same") >= 60)
        print(r.settings["arglat_deg"], "track", span, "tracking err p95 (settled) %.0f\"" %
              (np.percentile(pe[settled], 95) if settled.any() else -1), "max rate %.2f deg/s" %
              (np.degrees(np.linalg.norm(r.vec("w"), axis=1)).max()))
