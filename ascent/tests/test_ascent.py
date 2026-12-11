"""Checks on the ascent model and optimizer.  python -m pytest ascent/tests -q"""

import sys
from math import cos, radians, sin, sqrt
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import optimize as O  # noqa: E402
import sim as S  # noqa: E402

VEH, MIS = S.Vehicle(), S.Mission()
GUESS = S.Steering(0.0794, 1.0434, -0.4853, -0.0992, 0.0223)


@pytest.fixture(scope="module")
def best():
    return O.capacity(VEH, MIS, guess=GUESS, payload0=12_000)


def test_elements_of_a_circular_equatorial_orbit():
    r = S.RE + 550e3
    e = S.elements(np.array([r, 0, 0]), np.array([0, sqrt(S.MU / r), 0]))
    assert e["e"] < 1e-12 and abs(e["inc"]) < 1e-12 and abs(e["gamma"]) < 1e-12
    assert e["perigee"] == pytest.approx(550e3, abs=1e-3) and e["apogee"] == pytest.approx(550e3, abs=1e-3)


def test_launch_azimuth_gives_the_target_inclination():
    """Circular speed at the site along the launch azimuth, plus the Earth's rotation, lies in the
    97.6 deg plane."""
    beta = S.launch_azimuth(MIS)
    r = S.RE * np.array([cos(MIS.lat), 0, sin(MIS.lat)])
    up, east, north = S.local_frame(r)
    v_orb = sqrt(S.MU / (S.RE + MIS.alt))
    v_rel = cos(beta) * north + sin(beta) * east
    v_earth = np.cross([0, 0, S.OMEGA], r)
    # scale the relative part so that the inertial speed is circular
    a, b = v_rel @ v_rel, 2 * v_rel @ v_earth
    k = (-b + sqrt(b * b - 4 * a * (v_earth @ v_earth - v_orb ** 2))) / (2 * a)
    h = np.cross(r, k * v_rel + v_earth)
    assert np.degrees(np.arccos(h[2] / np.linalg.norm(h))) == pytest.approx(97.6, abs=1e-6)


def test_reserve_for_inverts_the_rocket_equation():
    res = S.reserve_for(1000, VEH.s1, 2000, isp=300)
    m_empty = VEH.s1.dry + 2000
    assert 300 * S.G0 * np.log((m_empty + res) / m_empty) == pytest.approx(1000, rel=1e-12)


def test_fixed_step_integration_converges():
    """Halving the step from 1 s to 0.25 s (fourth-order: 256x smaller error) changes the cutoff
    state by little."""
    st = S.Steering(*GUESS.vector()[:5], 320.0)
    a, b = S.fly(VEH, MIS, st, 12_000, dt=1.0), S.fly(VEH, MIS, st, 12_000, dt=0.25)
    assert abs(a.final["alt"] - b.final["alt"]) < 5.0
    assert abs(a.final["speed"] - b.final["speed"]) < 0.05


def test_mass_bookkeeping():
    st = S.Steering(*GUESS.vector()[:5], 250.0)
    r = S.fly(VEH, MIS, st, 10_000, reserve=20_000, recovery_hw=2_000)
    s1, s2 = VEH.s1, VEH.s2
    m0 = s1.dry + 2_000 + s1.prop + s2.dry + s2.prop + VEH.fairing + 10_000
    assert r.y[6, 0] == pytest.approx(m0)
    assert r.events["meco"][1][6] == pytest.approx(m0 - (s1.prop - 20_000), abs=1e-3)
    expected = s2.dry + s2.prop + 10_000 - s2.mdot * 250.0
    assert r.m_final == pytest.approx(expected, rel=1e-9)
    assert r.prop2_left == pytest.approx(s2.prop - s2.mdot * 250.0)


def test_stage1_holds_the_acceleration_limit():
    st = S.Steering(*GUESS.vector()[:5], 320.0)
    r = S.fly(VEH, MIS, st, 12_000, dt=0.5)
    k = np.searchsorted(r.t, r.events["meco"][0])
    t, y = r.t[:k + 1], r.y[:, :k + 1]
    acc = np.diff(y[3:6], axis=1) / np.diff(t)
    grav = -S.MU * y[:3, :-1] / np.linalg.norm(y[:3, :-1], axis=0) ** 3
    sensed = np.linalg.norm(acc - grav, axis=0)
    assert sensed.max() < VEH.a_max * 1.01


def test_optimum_reaches_the_target_orbit(best):
    assert best.ok
    fine = S.fly(VEH, MIS, best.steering, best.payload, dt=0.25)
    f = fine.final
    assert abs(f["alt"] - MIS.alt) < 100 and abs(np.degrees(f["gamma"])) < 0.005
    assert f["e"] < 1e-3 and abs(np.degrees(f["inc"]) - 97.6) < 0.002
    assert fine.prop2_left < 1e-6                 # stage 2 burns to depletion
    assert 15e3 < best.result.max_q < 45e3        # a normal max q for a launcher


def test_optimum_does_not_depend_on_the_start(best):
    """A different first guess finds the same payload."""
    other = O.capacity(VEH, MIS, guess=S.Steering(radians(5), 0.6, -0.3, 0.0, 0.0), payload0=9_000)
    assert other.ok and other.payload == pytest.approx(best.payload, abs=20)


def test_losses_are_plausible(best):
    """Gravity, drag and steering losses (rocket-equation delta-v minus the speed that carries the
    energy gained) lie between 1 and 2.5 km/s. Real launches to LEO lose 1-2 km/s; this one burns
    straight to 550 km with no coast and circularization, which costs more gravity loss."""
    r0 = best.result.y[:3, 0]
    v0 = np.linalg.norm(np.cross([0, 0, S.OMEGA], r0))
    # the specific energy gained (kinetic and potential), as the speed that carries it
    v_climb = sqrt(2 * S.MU * (1 / S.RE - 1 / (S.RE + MIS.alt)))
    v_eq = sqrt(best.result.final["speed"] ** 2 - v0 ** 2 + v_climb ** 2)
    loss = S.ideal_dv(VEH, best.payload) - v_eq
    assert 1000 < loss < 2500


def test_a_reserve_costs_payload(best):
    with_res = O.capacity(VEH, MIS, reserve=30_000, guess=best.steering, payload0=best.payload)
    assert with_res.ok and with_res.payload < best.payload - 1000
