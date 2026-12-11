# Ascent study: the payload cost of a landing reserve

A point-mass ascent model of a generic two-stage launcher to a 550 km, 97.6° sun-synchronous orbit. It has a steering optimizer, and sweeps of how much payload a first-stage landing reserve costs. The decision memo is [MEMO.md](MEMO.md), and the full tables are in [results/summary.md](results/summary.md).

![Payload against the first-stage reserve](figures/payload_vs_reserve.png)

## How it works

- **`sim.py`** flies the ascent.
  - **Model:** three degrees of freedom in an Earth-centred inertial frame, over a spherical, rotating Earth with an exponential atmosphere. Stage 1's thrust varies with ambient pressure, and it throttles to stay under 5 g.
  - **Steering:** stage 1 rises vertically, takes a pitch kick, then flies a gravity turn. Stage 2 flies a linear-tangent pitch law with a linear yaw law. The fairing is dropped 25 s into the stage 2 burn.
  - **Integration:** fixed-step RK4, so the result is a smooth function of the inputs, which the optimizer's finite differences need.
- **`optimize.py`** finds the payload capacity. SLSQP chooses five steering parameters and the payload, with stage 2 burning to depletion. The constraints are altitude, zero flight-path angle, circular speed and inclination.
- **`study.py`** runs these cases and writes the results and figures:
  - expendable
  - a reserve sweep from 0 to 20% of stage 1 propellant
  - downrange landing
  - return to the launch site
  - sensitivities to the landing assumptions
- **`tests/`** holds the checks:
  - orbital elements
  - launch azimuth
  - rocket equation
  - step-size convergence
  - mass bookkeeping
  - the acceleration limit
  - the optimum reaching the orbit
  - the optimum not depending on the first guess
  - losses
  - a reserve costing payload

## Run

```
pip install -r python/requirements-dev.txt   # pinned, with pytest
python -m pytest ascent/tests -q     # about 1.5 minutes
python ascent/study.py               # about 10 minutes
```

Or in Docker, which also builds the C++ simulator and runs its tests:

```
docker build -t leo-adcs-sim .
docker run --rm leo-adcs-sim
```

## Limits

- The vehicle is generic, not a real launcher.
- The model is direct ascent to 550 km with no coast, so absolute payloads are conservative.
- The landing burns are sized with the rocket equation from an assumed Δv, not simulated.
- The atmosphere is exponential and the drag coefficient fixed.

[MEMO.md](MEMO.md) explains what these limits mean for the result.
