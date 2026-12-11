"""Point-mass ascent of a generic two-stage launcher to a sun-synchronous orbit.

Three degrees of freedom in an Earth-centred inertial frame (z along the spin axis), over a
spherical, rotating Earth with an exponential atmosphere. Stage 1 flies a gravity turn after a
short vertical rise and a pitch kick; stage 2 flies a linear-tangent pitch law with a linear yaw
law. The first stage can keep part of its propellant unburned, as a reserve for landing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import asin, atan, atan2, cos, degrees, exp, pi, radians, sin, sqrt

import numpy as np

MU = 3.986004418e14       # m^3/s^2
RE = 6378137.0            # m, spherical Earth
OMEGA = 7.2921159e-5      # rad/s
G0 = 9.80665
RHO0, P0, HSCALE = 1.225, 101325.0, 7200.0   # exponential atmosphere


@dataclass(frozen=True)
class Stage:
    dry: float            # kg, without recovery hardware
    prop: float           # kg, loaded propellant
    thrust_vac: float     # N
    isp_vac: float        # s
    isp_sl: float         # s

    @property
    def mdot(self) -> float:
        return self.thrust_vac / (self.isp_vac * G0)

    def thrust(self, p: float) -> float:
        """Thrust at ambient pressure p: falls linearly from vacuum to sea level, at fixed flow."""
        return self.thrust_vac * (1 - (1 - self.isp_sl / self.isp_vac) * p / P0)


@dataclass(frozen=True)
class Vehicle:
    s1: Stage = Stage(dry=24_000, prop=395_000, thrust_vac=8.2e6, isp_vac=311, isp_sl=282)
    s2: Stage = Stage(dry=4_200, prop=92_000, thrust_vac=0.98e6, isp_vac=348, isp_sl=348)
    fairing: float = 1_900        # kg, dropped early in the stage 2 burn
    fairing_after: float = 25.0   # s after stage 2 ignition
    area: float = 10.8            # m^2, 3.7 m diameter
    cd: float = 0.30
    a_max: float = 5.0 * G0       # stage 1 throttles back to hold this acceleration
    min_throttle: float = 0.4
    coast: float = 3.0            # s between MECO and stage 2 ignition


@dataclass(frozen=True)
class Mission:
    alt: float = 550e3            # m, circular
    inc: float = radians(97.6)
    lat: float = radians(34.6)    # launch site latitude
    t_vertical: float = 10.0      # s of vertical rise
    t_kick: float = 10.0          # s over which the pitch kick is applied


@dataclass
class Steering:
    kick: float = radians(3.0)    # pitch kick from vertical, rad
    a: float = 0.4                # stage 2 pitch: tan(theta) = a + b * tau, tau in units of 100 s
    b: float = -0.3
    yaw0: float = 0.0             # stage 2 yaw, rad: yaw0 + yaw1 * tau
    yaw1: float = 0.0
    burn2: float = 330.0          # s of stage 2 burn

    def vector(self) -> np.ndarray:
        return np.array([self.kick, self.a, self.b, self.yaw0, self.yaw1, self.burn2 / 100])

    @classmethod
    def from_vector(cls, x) -> "Steering":
        return cls(x[0], x[1], x[2], x[3], x[4], x[5] * 100)


def atmosphere(h: float) -> tuple[float, float]:
    e = np.exp(-max(h, 0.0) / HSCALE)
    return RHO0 * e, P0 * e


def local_frame(r: np.ndarray):
    up = r / np.linalg.norm(r)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    return up, east, np.cross(up, east)


def launch_azimuth(m: Mission) -> float:
    """Azimuth (from north, towards east) of the Earth-relative velocity that puts the vehicle in
    the target plane, flying south for a retrograde orbit."""
    beta_i = pi - asin(np.clip(cos(m.inc) / cos(m.lat), -1, 1))       # inertial, southbound
    v = sqrt(MU / (RE + m.alt))
    north, east = v * cos(beta_i), v * sin(beta_i) - OMEGA * RE * cos(m.lat)
    return atan2(east, north)


def elements(r: np.ndarray, v: np.ndarray) -> dict:
    """Altitude, speed, flight-path angle, inclination, and perigee and apogee altitudes."""
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v)
    energy = vn * vn / 2 - MU / rn
    a = -MU / (2 * energy)
    e = np.sqrt(max(0.0, 1 + 2 * energy * np.dot(h, h) / MU**2))
    return {"alt": rn - RE, "speed": vn, "gamma": asin(np.dot(r, v) / (rn * vn)),
            "inc": np.arccos(h[2] / np.linalg.norm(h)), "perigee": a * (1 - e) - RE,
            "apogee": a * (1 + e) - RE, "e": e}


@dataclass
class Result:
    t: np.ndarray
    y: np.ndarray                  # rows: x y z vx vy vz m
    events: dict                   # name -> (time, state)
    final: dict                    # orbital elements at cutoff
    m_final: float                 # kg at stage 2 cutoff
    prop2_left: float              # kg of stage 2 propellant left at cutoff
    max_q: float                   # Pa


_STAGE1_CACHE: dict = {}


def fly(veh: Vehicle, mis: Mission, st: Steering, payload: float, reserve: float = 0.0,
        recovery_hw: float = 0.0, dt: float = 0.5) -> Result:
    """Fly the ascent with fixed-step RK4 (dt s). `reserve`: kg of stage 1 propellant left
    unburned for landing; `recovery_hw`: kg of landing legs and fins added to stage 1.
    Fixed steps make the result a smooth function of the inputs, which the optimizer's finite
    differences need; an adaptive integrator's step choices add noise to them."""
    s1, s2 = veh.s1, veh.s2
    m2_stack = s2.dry + s2.prop + veh.fairing + payload
    m0 = s1.dry + recovery_hw + s1.prop + m2_stack
    m_meco = m0 - (s1.prop - reserve)
    beta = launch_azimuth(mis)
    r0 = RE * np.array([cos(mis.lat), 0.0, sin(mis.lat)])
    v0 = np.cross([0, 0, OMEGA], r0)
    up0, e0, n0 = local_frame(r0)
    kick_dir = cos(beta) * n0 + sin(beta) * e0

    kx, ky, kz = kick_dir
    kdrag = 0.5 * veh.cd * veh.area
    W = OMEGA

    def common(y):
        """Position terms shared by every phase: radius, gravity, density, pressure, and the
        velocity relative to the rotating atmosphere."""
        x, yy, z, vx, vy, vz, m = y
        rn = sqrt(x * x + yy * yy + z * z)
        e = exp(-max(rn - RE, 0.0) / HSCALE)
        g = -MU / (rn * rn * rn)
        wx, wy = vx + W * yy, vy - W * x          # v - omega x r
        return x, yy, z, vx, vy, vz, m, rn, RHO0 * e, P0 * e, g, wx, wy, vz

    phase = [0.0]

    def stage1(t, y):
        x, yy, z, vx, vy, vz, m, rn, rho, p, g, wx, wy, wz = common(y)
        vr = sqrt(wx * wx + wy * wy + wz * wz)
        tp = phase[0]                           # the steering branch is fixed for a whole step
        if tp < tv:
            ux, uy, uz = x / rn, yy / rn, z / rn
        elif tp < tv + tk:
            ang = st.kick * (t - tv) / tk
            c, s_ = cos(ang), sin(ang)
            ux, uy, uz = c * x / rn + s_ * kx, c * yy / rn + s_ * ky, c * z / rn + s_ * kz
        else:
            ux, uy, uz = wx / vr, wy / vr, wz / vr
        thr_full = s1.thrust_vac * (1 - drop1 * p / P0)
        throttle = min(1.0, max(veh.min_throttle, veh.a_max * m / thr_full))
        f, d = throttle * thr_full / m, kdrag * rho * vr / m
        return [vx, vy, vz, g * x + f * ux - d * wx, g * yy + f * uy - d * wy, g * z + f * uz - d * wz,
                -throttle * mdot1]

    def stage2(t, y, t2):
        x, yy, z, vx, vy, vz, m, rn, rho, p, g, wx, wy, wz = common(y)
        upx, upy, upz = x / rn, yy / rn, z / rn
        vu = vx * upx + vy * upy + vz * upz
        hx, hy, hz = vx - vu * upx, vy - vu * upy, vz - vu * upz
        hn = sqrt(hx * hx + hy * hy + hz * hz)
        hx, hy, hz = hx / hn, hy / hn, hz / hn
        nx, ny, nz = upy * hz - upz * hy, upz * hx - upx * hz, upx * hy - upy * hx
        tau = (t - t2) / 100.0
        th = atan(st.a + st.b * tau)
        psi = st.yaw0 + st.yaw1 * tau
        st_, ct, sp, cp = sin(th), cos(th), sin(psi), cos(psi)
        ux, uy, uz = st_ * upx + ct * (cp * hx + sp * nx), st_ * upy + ct * (cp * hy + sp * ny), \
            st_ * upz + ct * (cp * hz + sp * nz)
        vr = sqrt(wx * wx + wy * wy + wz * wz)
        f, d = s2.thrust_vac / m, kdrag * rho * vr / m
        return [vx, vy, vz, g * x + f * ux - d * wx, g * yy + f * uy - d * wy, g * z + f * uz - d * wz,
                -mdot2]

    def coast(t, y):
        x, yy, z, vx, vy, vz, m, rn, rho, p, g, wx, wy, wz = common(y)
        d = kdrag * rho * sqrt(wx * wx + wy * wy + wz * wz) / m
        return [vx, vy, vz, g * x - d * wx, g * yy - d * wy, g * z - d * wz, 0.0]

    tv, tk = mis.t_vertical, mis.t_kick
    drop1, mdot1, mdot2 = 1 - s1.isp_sl / s1.isp_vac, s1.mdot, s2.mdot

    def rk4(f, t, y, h):
        k1 = f(t, y)
        k2 = f(t + h / 2, [a + h / 2 * b for a, b in zip(y, k1)])
        k3 = f(t + h / 2, [a + h / 2 * b for a, b in zip(y, k2)])
        k4 = f(t + h, [a + h * b for a, b in zip(y, k3)])
        return [a + h / 6 * (b + 2 * c + 2 * d + e) for a, b, c, d, e in zip(y, k1, k2, k3, k4)]

    ts, ys = [0.0], [list(r0) + list(v0) + [m0]]

    def run(f, t, y, t_end):
        """Fixed steps of dt to t_end, the last one shortened to land on it exactly."""
        while t_end - t > 1e-9:
            h = min(dt, t_end - t)
            y = rk4(f, t, y, h)
            t += h
            ts.append(t)
            ys.append(y)
        return t, y

    key = (veh, mis, float(st.kick), float(payload), float(reserve), float(recovery_hw), dt)
    if key in _STAGE1_CACHE:
        t, y, n1 = _STAGE1_CACHE[key]
        ts[:], ys[:] = list(n1[0]), list(n1[1])
    else:
        # stage 1 to MECO: full steps while the stage can't run dry within one, then steps
        # sized from the current flow rate until the remaining usable propellant is gone
        t, y = 0.0, ys[0]
        while True:
            phase[0] = t + 1e-9
            mdot_now = -stage1(t, y)[6]
            left = y[6] - m_meco
            if left <= 1e-6:
                break
            h = min(dt, left / mdot_now)
            for edge in (tv, tv + tk):            # land on the steering switches
                if t < edge - 1e-9:
                    h = min(h, edge - t)
            phase[0] = t + h / 2
            y = rk4(stage1, t, y, h)
            t += h
            ts.append(t)
            ys.append(y)
        t_meco, y_meco = t, list(y)
        y = y_meco[:6] + [m2_stack]                   # stage 1 (dry, hardware, reserve) drops away
        t, y = run(coast, t, y, t + veh.coast)
        ys[-1] = y
        if len(_STAGE1_CACHE) > 4000:
            _STAGE1_CACHE.clear()
        _STAGE1_CACHE[key] = (t, y, (tuple(ts), tuple(ys)))
    i_meco = next(i for i, (tt, yy) in enumerate(zip(ts, ys)) if abs(yy[6] - m_meco) < 1e-6)
    events = {"meco": (ts[i_meco], np.array(ys[i_meco])), "ignition": (t, np.array(y))}
    t2 = t
    burn = min(st.burn2, s2.prop / s2.mdot)
    # stage 2; the fairing goes fairing_after s after ignition, once the air is negligible
    tf = t2 + min(veh.fairing_after, burn)
    t, y = run(lambda tt, yy: stage2(tt, yy, t2), t, y, tf)
    if tf < t2 + burn:
        events["fairing"] = (t, np.array(y))
        y = y[:6] + [y[6] - veh.fairing]
        ys[-1] = y
    t, y = run(lambda tt, yy: stage2(tt, yy, t2), t, y, t2 + burn)
    T, Y = np.array(ts), np.array(ys).T
    rf, vf, mf = Y[:3, -1], Y[3:6, -1], Y[6, -1]
    rn = np.linalg.norm(Y[:3], axis=0)
    w = Y[3:6] - np.cross([0, 0, OMEGA], Y[:3].T).T
    q = 0.5 * RHO0 * np.exp(-np.maximum(rn - RE, 0) / HSCALE) * np.sum(w * w, axis=0)
    return Result(T, Y, events, elements(rf, vf), mf, s2.prop - s2.mdot * burn, float(q.max()))


def ideal_dv(veh: Vehicle, payload: float, reserve: float = 0.0, recovery_hw: float = 0.0) -> float:
    """Vacuum rocket-equation velocity of both stages (fairing dropped at stage 2 ignition)."""
    s1, s2 = veh.s1, veh.s2
    m2 = s2.dry + s2.prop + payload
    m0 = s1.dry + recovery_hw + s1.prop + m2 + veh.fairing
    dv1 = s1.isp_vac * G0 * np.log(m0 / (m0 - (s1.prop - reserve)))
    dv2 = s2.isp_vac * G0 * np.log(m2 / (m2 - s2.prop))
    return dv1 + dv2


def reserve_for(dv: float, s1: Stage, recovery_hw: float = 0.0, isp: float | None = None) -> float:
    """Propellant to give the empty first stage (with its hardware) `dv` m/s."""
    isp = isp if isp is not None else 0.5 * (s1.isp_vac + s1.isp_sl)
    return (s1.dry + recovery_hw) * (np.exp(dv / (isp * G0)) - 1)


__all__ = ["Stage", "Vehicle", "Mission", "Steering", "Result", "fly", "elements", "launch_azimuth",
           "ideal_dv", "reserve_for", "MU", "RE", "OMEGA", "G0", "atmosphere", "local_frame",
           "replace", "degrees", "radians"]
