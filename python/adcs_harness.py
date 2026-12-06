"""Python harness around the adcs_sim executable.

Runs scenarios (with key=value overrides), loads the CSV log into NumPy
arrays, and computes pointing and estimation metrics.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs" / "default.cfg"
ARCSEC = np.pi / 180 / 3600
DEG = np.pi / 180

MODE_DETUMBLE, MODE_ACQUIRE, MODE_POINT = 0, 1, 2


def find_exe() -> Path:
    env = os.environ.get("ADCS_SIM")
    candidates = [Path(env)] if env else []
    for sub in ("build/Release/adcs_sim.exe", "build/adcs_sim.exe", "build/adcs_sim", "build/Release/adcs_sim"):
        candidates.append(REPO / sub)
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("adcs_sim not found; build it first (see README) or set ADCS_SIM")


@dataclass
class Run:
    log: np.ndarray  # structured array, one field per CSV column
    summary: dict    # parsed from the executable's last stdout line
    settings: dict

    def col(self, name: str) -> np.ndarray:
        return self.log[name]

    def vec(self, prefix: str) -> np.ndarray:
        return np.column_stack([self.log[f"{prefix}_{a}"] for a in "xyz"])


def run(settings: dict | None = None, config: Path | None = DEFAULT_CONFIG) -> Run:
    """Run one scenario. settings are --set overrides, e.g. {"seed": 4}."""
    settings = dict(settings or {})
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "log.csv"
        cmd = [str(find_exe())]
        if config is not None:
            cmd.append(str(config))
        for k, v in settings.items():
            if isinstance(v, (list, tuple)):
                v = ",".join(str(x) for x in v)
            cmd += ["--set", f"{k}={v}"]
        cmd += ["--out", str(out)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        log = np.genfromtxt(out, delimiter=",", names=True)
    summary = {}
    for tok in proc.stdout.strip().splitlines()[-1].split():
        k, v = tok.split("=")
        summary[k] = float(v)
    return Run(log=log, summary=summary, settings=settings)


def run_many(settings_list: list[dict], config: Path | None = DEFAULT_CONFIG, workers: int | None = None) -> list[Run]:
    workers = workers or min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda s: run(s, config), settings_list))


def steady_state_mask(r: Run, settle: float = 1500.0, exclude: tuple[float, float] | None = None,
                      recover: float = 300.0) -> np.ndarray:
    """Point mode, `settle` seconds after entering it, optionally skipping an
    outage window plus `recover` seconds after it."""
    t = r.col("t")
    t0 = r.summary["point_start_s"]
    m = (r.col("mode") == MODE_POINT) & (t >= t0 + settle)
    if exclude is not None:
        m &= ~((t >= exclude[0]) & (t < exclude[1] + recover))
    return m


def metrics(r: Run, mask: np.ndarray) -> dict:
    """Pointing metrics over the masked samples.

    APE (absolute performance error): angle between the true body frame and
    the nadir reference frame, all three axes.
    AKE (absolute knowledge error): angle between the MEKF estimate and the
    true attitude.
    """
    ape = r.col("point_err")[mask] / ARCSEC
    nadir = r.col("nadir_err")[mask] / ARCSEC
    ke = np.linalg.norm(r.vec("ke"), axis=1)[mask] / ARCSEC
    ratio = np.abs(r.vec("ke") / r.vec("sig_th"))[mask]
    h = np.abs(r.vec("h"))
    return {
        "detumble_s": r.summary["detumble_end_s"],
        "point_start_s": r.summary["point_start_s"],
        "ape_p95_as": float(np.percentile(ape, 95)),
        "ape_p99_as": float(np.percentile(ape, 99)),
        "nadir_p95_as": float(np.percentile(nadir, 95)),
        "ake_p95_as": float(np.percentile(ke, 95)),
        "ake_p99_as": float(np.percentile(ke, 99)),
        "within_3sigma": float(np.mean(ratio < 3.0)),
        "peak_wheel_h": float(h[r.col("mode") == MODE_POINT].max()),
        "st_rejected": r.summary["st_rejected"],
        "mekf_resets": r.summary["mekf_resets"],
    }
