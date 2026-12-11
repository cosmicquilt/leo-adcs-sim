"""Steering optimization and payload capacity.

For a given payload, the six steering parameters (pitch kick; stage 2 pitch law a, b; yaw law
yaw0, yaw1; stage 2 burn time) are chosen to reach the target orbit (altitude, zero flight-path
angle, circular speed, inclination) with the shortest stage 2 burn, by SLSQP. Payload capacity is
found directly: the payload becomes a seventh variable and stage 2 burns to depletion.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import radians, sqrt

import numpy as np
from scipy.optimize import minimize

import sim as S

FLY = dict(dt=1.0)


def misses(res: S.Result, mis: S.Mission) -> np.ndarray:
    """Target-orbit errors, scaled to about one unit each: 1 km, 0.1 deg, 1 m/s, 0.01 deg."""
    f = res.final
    v_circ = sqrt(S.MU / (S.RE + mis.alt))
    return np.array([(f["alt"] - mis.alt) / 1e3, np.degrees(f["gamma"]) / 0.1,
                     (f["speed"] - v_circ) / 1.0, np.degrees(f["inc"] - mis.inc) / 0.01])


@dataclass
class Solution:
    payload: float
    steering: S.Steering
    result: S.Result
    miss: np.ndarray
    ok: bool


def jacobian(f, x, steps):
    """Forward differences with a step per variable: a step must move the result well clear of
    rounding, and be small enough to stay linear; the payload (in tonnes) needs a larger one."""
    f0 = np.asarray(f(x))
    J = np.empty((f0.size, x.size))
    for i, h in enumerate(steps):
        xi = x.copy()
        xi[i] += h
        J[:, i] = (np.asarray(f(xi)) - f0) / h
    return J


STEPS = np.array([1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-4])   # steering (rad, -, -, rad, rad), then 1e2 s or 1 t
BOUNDS = [(radians(0.5), radians(15)), (-2, 3), (-3, 2), (-0.5, 0.5), (-0.5, 0.5), (0.5, None)]


def steer(veh, mis, payload, reserve=0.0, recovery_hw=0.0, guess: S.Steering | None = None,
          maxiter=200) -> Solution:
    """Shortest stage 2 burn that reaches the target orbit with this payload."""
    guess = guess or S.Steering()
    burn_max = veh.s2.prop / veh.s2.mdot / 100
    bounds = BOUNDS[:5] + [(0.5, burn_max)]
    cache = {}

    def run(x):
        k = tuple(np.round(x, 12))
        if k not in cache:
            cache[k] = S.fly(veh, mis, S.Steering.from_vector(x), payload, reserve, recovery_hw, **FLY)
        return cache[k]

    x0 = np.clip(guess.vector(), [b[0] for b in bounds], [b[1] for b in bounds])
    con = lambda x: misses(run(x), mis)
    out = minimize(lambda x: x[5], x0, jac=lambda x: np.eye(6)[5], method="SLSQP", bounds=bounds,
                   constraints={"type": "eq", "fun": con, "jac": lambda x: jacobian(con, x, STEPS)},
                   options={"maxiter": maxiter, "ftol": 1e-10})
    st = S.Steering.from_vector(out.x)
    res = S.fly(veh, mis, st, payload, reserve, recovery_hw, **FLY)
    miss = misses(res, mis)
    return Solution(payload, st, res, miss, bool(np.all(np.abs(miss) < 0.5)))


def capacity(veh, mis, reserve=0.0, recovery_hw=0.0, payload0=10_000.0,
             guess: S.Steering | None = None, maxiter=200) -> Solution:
    """Largest payload to the target orbit, with stage 2 burning to depletion. The variables are
    the five steering parameters and the payload (in tonnes); the target orbit is the equality
    constraint and the payload the objective."""
    guess = guess or S.Steering()
    burn = veh.s2.prop / veh.s2.mdot
    cache = {}

    def run(x):
        k = tuple(np.round(x, 12))
        if k not in cache:
            st = S.Steering(x[0], x[1], x[2], x[3], x[4], burn)
            cache[k] = S.fly(veh, mis, st, x[5] * 1e3, reserve, recovery_hw, **FLY)
        return cache[k]

    bounds = BOUNDS[:5] + [(0.0, 40.0)]
    x0 = np.r_[np.clip(guess.vector()[:5], [b[0] for b in BOUNDS[:5]], [b[1] for b in BOUNDS[:5]]),
               payload0 / 1e3]
    con = lambda x: misses(run(x), mis)
    out = minimize(lambda x: -x[5], x0, jac=lambda x: -np.eye(6)[5], method="SLSQP", bounds=bounds,
                   constraints={"type": "eq", "fun": con, "jac": lambda x: jacobian(con, x, STEPS)},
                   options={"maxiter": maxiter, "ftol": 1e-9})
    st = S.Steering(*out.x[:5], burn)
    payload = out.x[5] * 1e3
    res = S.fly(veh, mis, st, payload, reserve, recovery_hw, **FLY)
    miss = misses(res, mis)
    return Solution(payload, st, res, miss, bool(out.success and np.all(np.abs(miss) < 0.5)))
