"""Payload lost by keeping a first-stage landing reserve: the sweeps behind MEMO.md.

    python ascent/study.py            # about 10 minutes; writes results/summary.md and figures/

Every number in results/summary.md comes from an optimized ascent: for each case the steering
and the payload are optimized together, so each recovery option is compared at its own best
trajectory, not on the expendable one.
"""

from __future__ import annotations

import json
from dataclasses import replace
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import optimize as O
import sim as S

HERE = Path(__file__).resolve().parent
OUT, FIG = HERE / "results", HERE / "figures"

# Recovery assumptions (stated in the memo; each is swept below)
HW = 2_000.0          # kg of landing legs, fins and their structure on stage 1
DV_LAND = 1_000.0     # m/s for the entry and landing burns
T_FLIP = 30.0         # s between MECO and the boostback burn


def downrange(r0, r):
    """Great-circle distance between two positions, on the surface."""
    c = np.dot(r0, r) / (np.linalg.norm(r0) * np.linalg.norm(r))
    return S.RE * np.arccos(np.clip(c, -1, 1))


def meco_state(sol):
    t, y = sol.result.events["meco"]
    r, v = y[:3], y[3:6]
    up = r / np.linalg.norm(r)
    vrel = v - np.cross([0, 0, S.OMEGA], r)
    vv = float(vrel @ up)
    vh = float(np.linalg.norm(vrel - vv * up))
    return {"t": t, "alt": float(np.linalg.norm(r) - S.RE), "v_vert": vv, "v_horiz": vh,
            "range": float(downrange(sol.result.y[:3, 0], r))}


def rtls_dv(m):
    """Boostback for a return to the launch site, roughly: cancel the horizontal velocity, then
    fly back the downrange distance (plus the drift while the stage turns) in the time the
    stage takes to fall from its MECO height and vertical speed, without drag. Plus entry and
    landing. This is a rough estimate: a real boostback is optimized, and drag helps."""
    g = S.MU / (S.RE + m["alt"]) ** 2
    t_fall = (m["v_vert"] + sqrt(m["v_vert"] ** 2 + 2 * g * m["alt"])) / g
    back = (m["range"] + m["v_horiz"] * T_FLIP) / (t_fall - T_FLIP)
    return m["v_horiz"] + back + DV_LAND


def case(veh, mis, reserve, hw, guess=None):
    sol = O.capacity(veh, mis, reserve, hw, payload0=12_000, guess=guess)
    if not sol.ok:
        raise RuntimeError(f"no converged ascent for reserve {reserve:.0f} kg, hardware {hw:.0f} kg")
    return sol


def rtls(veh, mis, guess):
    """The RTLS reserve depends on the staging state, which depends on the reserve: iterate."""
    reserve = S.reserve_for(2_500, veh.s1, HW)
    for _ in range(8):
        sol = case(veh, mis, reserve, HW, guess)
        m = meco_state(sol)
        need = S.reserve_for(rtls_dv(m), veh.s1, HW)
        if abs(need - reserve) < 50:
            return sol, need, m
        reserve, guess = need, sol.steering
    return sol, need, m


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    veh, mis = S.Vehicle(), S.Mission()
    rows = {}

    # 1. expendable
    base = case(veh, mis, 0.0, 0.0)
    rows["expendable"] = dict(reserve=0.0, hw=0.0, payload=base.payload, meco=meco_state(base))
    print(f"expendable: {base.payload:.0f} kg", flush=True)

    # 2. reserve sweep, no hardware: the pure cost of unburned propellant
    fr = np.arange(0.0, 0.201, 0.025)
    sweep, g = [], base.steering
    for f in fr:
        sol = case(veh, mis, f * veh.s1.prop, 0.0, g)
        g = sol.steering
        sweep.append(dict(frac=f, reserve=f * veh.s1.prop, payload=sol.payload, meco=meco_state(sol)))
        print(f"reserve {f:5.3f}: {sol.payload:.0f} kg", flush=True)

    # 3. downrange landing and return to launch site, with hardware
    r_dr = S.reserve_for(DV_LAND, veh.s1, HW)
    dr = case(veh, mis, r_dr, HW, base.steering)
    rows["downrange"] = dict(reserve=r_dr, hw=HW, payload=dr.payload, meco=meco_state(dr), dv=DV_LAND)
    print(f"downrange: reserve {r_dr:.0f} kg, {dr.payload:.0f} kg", flush=True)
    hw_only = case(veh, mis, 0.0, HW, base.steering)
    rows["hardware only"] = dict(reserve=0.0, hw=HW, payload=hw_only.payload, meco=meco_state(hw_only))
    rt, r_rt, m_rt = rtls(veh, mis, dr.steering)
    rows["RTLS"] = dict(reserve=r_rt, hw=HW, payload=rt.payload, meco=m_rt, dv=rtls_dv(m_rt))
    print(f"RTLS: reserve {r_rt:.0f} kg, {rt.payload:.0f} kg", flush=True)

    # 4. sensitivity of the downrange case to its assumptions
    sens = []
    for name, dv, hw, v in [("landing dv 700 m/s", 700, HW, veh), ("landing dv 1300 m/s", 1300, HW, veh),
                            ("hardware 1 t", DV_LAND, 1000, veh), ("hardware 4 t", DV_LAND, 4000, veh),
                            ("stage 1 dry +10 %", DV_LAND, HW, replace(veh, s1=replace(veh.s1, dry=veh.s1.dry * 1.1))),
                            ("stage 2 Isp -5 s", DV_LAND, HW, replace(veh, s2=replace(veh.s2, isp_vac=veh.s2.isp_vac - 5,
                                                                                         isp_sl=veh.s2.isp_sl - 5)))]:
        exp = base if v is veh else case(v, mis, 0.0, 0.0, base.steering)
        res = S.reserve_for(dv, v.s1, hw)
        sol = case(v, mis, res, hw, dr.steering)
        sens.append(dict(name=name, reserve=res, payload=sol.payload, expendable=exp.payload,
                         loss=1 - sol.payload / exp.payload))
        print(f"{name}: {sol.payload:.0f} of {exp.payload:.0f} kg", flush=True)

    # check the optimum at a finer step
    fine = S.fly(veh, mis, dr.steering, dr.payload, r_dr, HW, dt=0.25)
    fine_miss = O.misses(fine, mis)

    data = dict(rows=rows, sweep=sweep, sens=sens, fine_miss=fine_miss.tolist(),
                base_steering=base.steering.vector().tolist(), max_q=base.result.max_q,
                ideal_dv=S.ideal_dv(veh, base.payload), assumptions=dict(HW=HW, DV_LAND=DV_LAND, T_FLIP=T_FLIP))
    (OUT / "study.json").write_text(json.dumps(data, indent=1, default=float))
    write_summary(veh, mis, data)
    figures(veh, mis, data, base, dr, rt)


def write_summary(veh, mis, d):
    P0 = d["rows"]["expendable"]["payload"]
    L = ["# Ascent study results", "", "Written by `python ascent/study.py`. Target: "
         f"{mis.alt / 1e3:.0f} km circular, {np.degrees(mis.inc):.1f} deg, from {np.degrees(mis.lat):.1f} deg N.", "",
         "| Case | Stage 1 reserve (kg) | Recovery hardware (kg) | Payload (kg) | Loss vs expendable | MECO speed (m/s, Earth-relative) | MECO altitude (km) | Downrange at MECO (km) |",
         "|---|---|---|---|---|---|---|---|"]
    for name, r in d["rows"].items():
        m = r["meco"]
        L.append(f"| {name} | {r['reserve']:,.0f} | {r['hw']:,.0f} | {r['payload']:,.0f} | {1 - r['payload'] / P0:.1%} | "
                 f"{sqrt(m['v_horiz'] ** 2 + m['v_vert'] ** 2):,.0f} | {m['alt'] / 1e3:.0f} | {m['range'] / 1e3:.0f} |")
    L += ["", f"Downrange landing: {d['assumptions']['DV_LAND']:.0f} m/s for entry and landing. "
          f"RTLS: boostback {d['rows']['RTLS']['dv'] - d['assumptions']['DV_LAND']:.0f} m/s (rough estimate) plus the same.", "",
          "Reserve sweep, no recovery hardware:", "", "| Reserve (% of stage 1 propellant) | Reserve (kg) | Payload (kg) | Loss | Payload lost per kg of reserve (kg) |",
          "|---|---|---|---|---|"]
    for s in d["sweep"]:
        k = (P0 - s["payload"]) / s["reserve"] if s["reserve"] else float("nan")
        L.append(f"| {s['frac']:.1%} | {s['reserve']:,.0f} | {s['payload']:,.0f} | {1 - s['payload'] / P0:.1%} | {k:.3f} |")
    L += ["", "Sensitivity of the downrange case:", "", "| Change | Reserve (kg) | Payload (kg) | Expendable (kg) | Loss |", "|---|---|---|---|---|"]
    for s in d["sens"]:
        L.append(f"| {s['name']} | {s['reserve']:,.0f} | {s['payload']:,.0f} | {s['expendable']:,.0f} | {s['loss']:.1%} |")
    L += ["", f"Expendable: max q {d['max_q'] / 1e3:.1f} kPa; rocket-equation (vacuum) delta-v {d['ideal_dv']:,.0f} m/s.",
          f"Downrange optimum re-flown at a 0.25 s step: misses {np.round(d['fine_miss'], 3).tolist()} "
          "(km, 0.1 deg, m/s, 0.01 deg).", ""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")


def figures(veh, mis, d, base, dr, rt):
    P0 = d["rows"]["expendable"]["payload"]
    f = np.array([s["frac"] for s in d["sweep"]]) * 100
    p = np.array([s["payload"] for s in d["sweep"]]) / 1e3
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(f, p, "o-", color="#2a6f97", label="reserve only (no recovery hardware)")
    for name, c, mk in (("downrange", "#c44536", "s"), ("RTLS", "#7b2cbf", "^")):
        r = d["rows"][name]
        ax.plot(r["reserve"] / veh.s1.prop * 100, r["payload"] / 1e3, mk, color=c, ms=9,
                label=f"{name} landing (+{r['hw'] / 1e3:.0f} t hardware)")
    ax.set_xlabel("Stage 1 propellant kept for landing (%)")
    ax.set_ylabel("Payload to 550 km SSO (t)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    ax.set_title(f"Expendable: {P0 / 1e3:.1f} t", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "payload_vs_reserve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for sol, name, c in ((base, "expendable", "#2a6f97"), (dr, "downrange", "#c44536"), (rt, "RTLS", "#7b2cbf")):
        y, t = sol.result.y, sol.result.t
        alt = (np.linalg.norm(y[:3], axis=0) - S.RE) / 1e3
        rng = np.array([downrange(y[:3, 0], y[:3, k]) for k in range(y.shape[1])]) / 1e3
        v = np.linalg.norm(y[3:6], axis=0) / 1e3
        ax[0].plot(rng, alt, color=c, label=name)
        tm = sol.result.events["meco"][0]
        k = np.searchsorted(t, tm)
        ax[0].plot(rng[k], alt[k], "o", color=c)
        ax[1].plot(t, v, color=c)
    ax[0].set_xlabel("Downrange (km)")
    ax[0].set_ylabel("Altitude (km)")
    ax[0].legend(frameon=False)
    ax[1].set_xlabel("Time (s)")
    ax[1].set_ylabel("Inertial speed (km/s)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("Optimized ascents (dots: MECO)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "trajectories.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
