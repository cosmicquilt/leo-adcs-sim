"""Reproduce the figures and tables in the README.

    python python/make_figures.py            # baseline + 30-seed Monte Carlo + error budget
    python python/make_figures.py --mc 100   # more seeds

Writes PNGs to figures/ and CSV/Markdown tables to results/.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import adcs_harness as h  # noqa: E402

FIG = h.REPO / "figures"
RES = h.REPO / "results"

# Axis colors (x, y, z) and neutral inks.
AX = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#efefef"
OUTAGE = (12000.0, 12900.0)  # must match configs/default.cfg

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.2, "legend.frameon": False, "figure.dpi": 150,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})


def shade_outage(ax, t_scale=1.0, label=True):
    ax.axvspan(OUTAGE[0] / t_scale, OUTAGE[1] / t_scale, color=SHADE, zorder=0)
    if label:
        ax.text((OUTAGE[0] + OUTAGE[1]) / 2 / t_scale, 0.97, "star tracker\noutage", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color=INK2)


def binned_rms(x: np.ndarray, n: int) -> np.ndarray:
    """RMS over consecutive blocks of n samples (1 Hz log -> n-second blocks)."""
    k = len(x) // n
    return np.sqrt(np.mean(x[: k * n].reshape(k, n) ** 2, axis=1))


def fig_detumble(r: h.Run):
    t = r.col("t")
    end = r.summary["detumble_end_s"]
    m = t <= end + 600
    w = np.linalg.norm(r.vec("w"), axis=1) / h.DEG
    mtq = np.linalg.norm(r.vec("m"), axis=1)
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 4.2), sharex=True, constrained_layout=True)
    axs[0].plot(t[m] / 60, w[m], color=AX[0])
    axs[0].axhline(0.5, color=INK2, lw=0.8, ls="--")
    axs[0].text(1, 0.55, "exit threshold 0.5 deg/s (held 60 s)", fontsize=7, color=INK2, va="bottom")
    axs[0].set_yscale("log")
    axs[0].set_ylabel("|body rate| (deg/s)")
    axs[0].set_title("B-dot detumble from 3 deg/s")
    axs[1].plot(t[m] / 60, mtq[m], color=AX[0])
    axs[1].set_ylabel("|dipole| (A m$^2$)")
    axs[1].set_xlabel("time (min)")
    for ax in axs:
        ax.axvline(end / 60, color=INK, lw=0.8)
    axs[1].text(end / 60, 0.95, " detumble exit", transform=axs[1].get_xaxis_transform(), fontsize=7, color=INK,
                va="top")
    fig.savefig(FIG / "detumble.png")
    plt.close(fig)


def fig_pointing(r: h.Run, mc_ape: np.ndarray, mc_label: str):
    t = r.col("t")
    p = r.col("mode") == h.MODE_POINT
    ape = r.col("point_err") / h.ARCSEC
    ake = np.linalg.norm(r.vec("ke"), axis=1) / h.ARCSEC
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.8, 1]},
                            constrained_layout=True)
    ax = axs[0]
    tm, ape_s, ake_s = (binned_rms(v[p], 60) for v in (t / 3600, ape, ake))
    ax.plot(tm, ape_s, color=AX[0], label="pointing error (truth vs. nadir target)")
    ax.plot(tm, ake_s, color=AX[1], label="knowledge error (MEKF vs. truth)")
    shade_outage(ax, 3600)
    ax.set_yscale("log")
    ax.set_ylim(1, 3e5)
    ax.set_xlabel("time (h)")
    ax.set_ylabel("error, 60 s RMS (arcsec)")
    ax.set_title("Nadir pointing, seed 1 (slew, steady state, outage)")
    ax.legend(loc="upper right", fontsize=7, bbox_to_anchor=(1.0, 0.86))

    ax = axs[1]
    x = np.sort(mc_ape)
    y = np.arange(1, len(x) + 1) / len(x)
    ax.plot(x, y, color=AX[0])
    for q, ls in ((95, "--"), (99, ":")):
        v = np.percentile(mc_ape, q)
        ax.axvline(v, color=INK2, lw=0.8, ls=ls)
        ax.text(v, 0.05 if q == 95 else 0.2, f" p{q} = {v:.0f}\"", fontsize=7, color=INK)
    ax.set_xlabel("pointing error (arcsec)")
    ax.set_ylabel("fraction of samples")
    ax.set_title("Steady-state CDF")
    ax.text(0.98, 0.5, mc_label, transform=ax.transAxes, ha="right", fontsize=7, color=INK2)
    fig.savefig(FIG / "pointing.png")
    plt.close(fig)


def fig_estimation(r: h.Run):
    t = r.col("t")
    win = (t >= OUTAGE[0] - 600) & (t <= OUTAGE[1] + 600)
    ke = r.vec("ke") / h.ARCSEC
    sig = r.vec("sig_th") / h.ARCSEC
    fig, axs = plt.subplots(3, 1, figsize=(6.4, 5.6), sharex=True, constrained_layout=True)
    for i, ax in enumerate(axs):
        tm = t[win] / 60
        ax.fill_between(tm, -3 * sig[win, i], 3 * sig[win, i], color=SHADE, lw=0, label="$\\pm 3\\sigma$ (filter)")
        ax.plot(tm, ke[win, i], color=AX[i], lw=0.7, label="error")
        ax.set_ylabel(f"{'xyz'[i]} (arcsec)")
        ax.axvline(OUTAGE[0] / 60, color=INK2, lw=0.6, ls="--")
        ax.axvline(OUTAGE[1] / 60, color=INK2, lw=0.6, ls="--")
    axs[0].set_title("MEKF attitude error and 3-sigma bounds, body axes")
    axs[0].legend(loc="upper left", fontsize=7, ncol=2)
    axs[0].text(OUTAGE[0] / 60, 0.04, " outage: gyro + magnetometer only", transform=axs[0].get_xaxis_transform(),
                fontsize=7, color=INK2, va="bottom")
    axs[-1].set_xlabel("time (min)")
    fig.savefig(FIG / "estimation.png")
    plt.close(fig)


def fig_wheels(r: h.Run):
    t = r.col("t")
    p = r.col("mode") == h.MODE_POINT
    hw = r.vec("h") * 1e3
    fig, ax = plt.subplots(figsize=(6.4, 2.8), constrained_layout=True)
    for i in range(3):
        ax.plot(t[p] / 3600, hw[p, i], color=AX[i], lw=0.8, label=f"wheel {'xyz'[i]}")
    shade_outage(ax, 3600, label=False)
    ax.set_xlabel("time (h)")
    ax.set_ylabel("momentum (mN m s)")
    ax.set_title("Wheel momentum with magnetic momentum dumping (limit 200 mN m s)")
    ax.legend(ncol=3, fontsize=7, loc="upper right")
    fig.savefig(FIG / "wheels.png")
    plt.close(fig)


def fig_budget(rows: list[tuple[str, float, float]]):
    fig, ax = plt.subplots(figsize=(6.4, 2.9), constrained_layout=True)
    names = [r[0] for r in rows][::-1]
    p95 = [r[1] for r in rows][::-1]
    y = np.arange(len(rows))
    ax.barh(y, p95, color=AX[0], height=0.55)
    for yi, v in zip(y, p95):
        ax.text(v, yi, f" {v:.0f}\"", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, names)
    ax.set_xlabel("steady-state pointing error, p95 (arcsec)")
    ax.set_title("Pointing error drivers (one change at a time, 10 seeds)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "error_budget.png")
    plt.close(fig)


def write_table(path: Path, rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=30, help="Monte Carlo seeds")
    ap.add_argument("--budget-seeds", type=int, default=10)
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)

    # 1. Baseline run (default config, seed 1, includes a star-tracker outage)
    base = h.run()
    fig_detumble(base)
    fig_estimation(base)
    fig_wheels(base)
    outage = h.metrics(base, h.steady_state_mask(base) & (base.col("t") >= OUTAGE[0]) & (base.col("t") < OUTAGE[1]))

    # 2. Monte Carlo: random initial attitude, tumble direction and gyro bias; no outage
    mc_settings = [{"seed": s, "st_outage": "0,0", "duration": 12000} for s in range(1, args.mc + 1)]
    mc_runs = h.run_many(mc_settings)
    mc_rows, mc_ape = [], []
    for s, r in zip(mc_settings, mc_runs):
        mask = h.steady_state_mask(r)
        mc_rows.append({"seed": s["seed"], **h.metrics(r, mask)})
        mc_ape.append(r.col("point_err")[mask] / h.ARCSEC)
    write_table(RES / "monte_carlo.csv", mc_rows)
    fig_pointing(base, np.concatenate(mc_ape), f"{args.mc} seeds pooled,\nsamples from 1500 s after\nentering Point mode")

    # 3. Error budget: change one thing at a time
    cases = [
        ("baseline", {}),
        ("gyro ARW / 10", {"gyro_arw": 5e-6}),
        ("star tracker sigma / 10", {"st_sigma_arcsec": "1,1,6"}),
        ("no residual dipole", {"residual_dipole": "0,0,0"}),
        ("no gravity gradient", {"gravity_gradient": 0}),
        ("controller wn 0.1 -> 0.2 rad/s", {"fsw_point_wn": 0.2}),
    ]
    budget = []
    for name, extra in cases:
        runs = h.run_many([{"seed": s, "st_outage": "0,0", "duration": 12000, **extra}
                           for s in range(1, args.budget_seeds + 1)])
        ape = np.concatenate([r.col("point_err")[h.steady_state_mask(r)] / h.ARCSEC for r in runs])
        ake = np.concatenate([np.linalg.norm(r.vec("ke"), axis=1)[h.steady_state_mask(r)] / h.ARCSEC for r in runs])
        budget.append((name, float(np.percentile(ape, 95)), float(np.percentile(ake, 95))))
    fig_budget(budget)

    # 4. Outages at different points in the orbit (the field-model error the
    #    filter leans on during an outage depends on where the spacecraft is)
    starts = [4000.0 + 900.0 * k for k in range(12)]
    out_runs = h.run_many([{"seed": 1 + k % 4, "st_outage": f"{s},{s + 900}", "duration": s + 1000}
                           for k, s in enumerate(starts)])
    out_rows = []
    for s, r in zip(starts, out_runs):
        t = r.col("t")
        m = (t >= s) & (t < s + 900)
        ratio = np.abs(r.vec("ke") / r.vec("sig_th"))[m]
        ke = np.linalg.norm(r.vec("ke"), axis=1)[m] / h.ARCSEC
        out_rows.append((np.percentile(ke, 95), ke[-1], np.mean(ratio < 3.0)))
    out_rows = np.array(out_rows)

    # 5. Target tracking: the four-satellite pass from the OpenSpace replay
    sys.path.insert(0, str(h.REPO / "openspace"))
    import scenes  # noqa: E402
    track_rows = []
    for name, r in zip("ABCD", h.run_many(scenes.constellation_settings())):
        t, pe = r.col("t"), r.col("point_err") / h.ARCSEC
        idx = np.where(r.col("mode") == 3)[0]
        lock = idx[pe[idx] < 360]
        track_rows.append((name, t[idx[0]], t[lock[0]] - t[idx[0]], t[idx[-1]] - t[lock[0]],
                           np.percentile(pe[lock], 95)))

    # Summary table for the README
    def col(k):
        return np.array([row[k] for row in mc_rows])

    pooled = np.concatenate(mc_ape)
    lines = [
        f"Monte Carlo, {args.mc} seeds (random initial attitude, 3 deg/s tumble direction, gyro bias):",
        "",
        "| metric | median | worst seed |",
        "|---|---|---|",
        f"| detumble time (to 0.5 deg/s held 60 s) | {np.median(col('detumble_s')) / 60:.0f} min "
        f"| {col('detumble_s').max() / 60:.0f} min |",
        f"| pointing error p95 (arcsec) | {np.median(col('ape_p95_as')):.0f} | {col('ape_p95_as').max():.0f} |",
        f"| pointing error p99 (arcsec) | {np.median(col('ape_p99_as')):.0f} | {col('ape_p99_as').max():.0f} |",
        f"| knowledge error p95 (arcsec) | {np.median(col('ake_p95_as')):.0f} | {col('ake_p95_as').max():.0f} |",
        f"| fraction of errors inside filter 3-sigma | {np.median(col('within_3sigma')):.4f} "
        f"| {col('within_3sigma').min():.4f} |",
        f"| peak wheel momentum in Point (mN m s) | {np.median(col('peak_wheel_h')) * 1e3:.0f} "
        f"| {col('peak_wheel_h').max() * 1e3:.0f} |",
        f"| MEKF re-initializations | {np.median(col('mekf_resets')):.0f} | {col('mekf_resets').max():.0f} |",
        "",
        f"Pooled steady-state pointing error: p95 {np.percentile(pooled, 95):.0f}\", "
        f"p99 {np.percentile(pooled, 99):.0f}\" ({np.percentile(pooled, 99) / 3600:.3f} deg).",
        "",
        f"Seed 1, during the 15-minute star-tracker outage (gyro + magnetometer only): knowledge error p95 "
        f"{outage['ake_p95_as']:.0f}\", pointing error p95 {outage['ape_p95_as']:.0f}\", "
        f"{outage['within_3sigma']:.3f} of per-axis errors inside 3-sigma.",
        "",
        f"{len(out_rows)} outages of 15 minutes starting at different points in the orbit: knowledge error p95 "
        f"within an outage ranges {out_rows[:, 0].min():.0f}-{out_rows[:, 0].max():.0f}\" "
        f"(median {np.median(out_rows[:, 0]):.0f}\"); fraction of per-axis errors inside 3-sigma ranges "
        f"{out_rows[:, 2].min():.2f}-{out_rows[:, 2].max():.2f} (median {np.median(out_rows[:, 2]):.2f}).",
        "",
        "Error budget (10 seeds each, p95 arcsec):",
        "",
        "| case | pointing p95 | knowledge p95 |",
        "|---|---|---|",
        *[f"| {n} | {a:.0f} | {k:.0f} |" for n, a, k in budget],
        "",
        f"Target tracking (four satellites, site {scenes.CROSS_TRACK_DEG} deg of arc off the ground track, "
        f"tracking starts at {scenes.MAX_OFF_NADIR:.0f} deg off nadir, slew cap {scenes.SLEW_RATE} deg/s):",
        "",
        "| satellite | slew to within 0.1 deg (s) | time tracked within 0.1 deg (s) | pointing error p95 after lock (arcsec) |",
        "|---|---|---|---|",
        *[f"| {n} | {a:.0f} | {b:.0f} | {p:.0f} |" for n, _, a, b, p in track_rows],
    ]
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
