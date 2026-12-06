# leo-adcs-sim

Attitude determination and control (ADCS) simulation for a ~50 kg LEO smallsat, written in C++17, with a Python analysis harness and an OpenSpace replay of the results.

![OpenSpace replay: four satellites take turns tracking a ground site](media/adcs_replay.gif)

The replay ([full 66 s clip](media/adcs_replay.mp4)) is drawn entirely from the simulation logs: every position, attitude and boresight comes from the C++ run.

## What it does

- **Detumbling:** B-dot on the magnetometer field direction, with the Avanzini–Giulietti gain, takes a 3 deg/s tumble below 0.5 deg/s using magnetorquers only.
- **Attitude estimation:** a multiplicative EKF estimates attitude and gyro bias. It propagates on the gyro and updates on star-tracker quaternions, with the magnetometer as a backup when star-tracker data is stale. It includes chi-square innovation gating, and re-initializes from the star tracker after a run of rejections.
- **Pointing control:** quaternion PD on three reaction wheels with gyroscopic cancellation. The slew rate is capped so large slews stay under the star tracker's 1 deg/s limit.
- **Momentum management:** magnetorquer momentum dumping by the cross-product law. The magnetorquer torque is fed forward to the wheel command.
- **Guidance:** nadir pointing (LVLH frame), or ground-target tracking while a site is within 50 deg of nadir.
- **Truth model:**
  - Orbit: two-body + J2.
  - Earth orientation: J2000 frame with GMST and IAU-1976 precession, so the scene lines up with real ephemerides.
  - Magnetic field: tilted-dipole model.
  - Disturbances: gravity-gradient and residual-dipole torques.
  - Actuators: wheel torque and momentum saturation, magnetorquer saturation.
  - Sensors: gyro (angle random walk plus a drifting bias), star tracker (anisotropic noise, rate limit, outage window), magnetometer (noise plus bias).

The flight-software part (`src/fsw/`, `include/adcs/fsw/`) is kept apart from the truth models. It sees only sensor samples, GPS position and velocity, and wheel tachometers, never the true state. Its step function uses fixed-size types only, with no heap allocation and no exceptions. It is written in an embedded style but has not run on flight hardware.

## Results

Default scenario (`configs/default.cfg`):

| Item | Value |
|---|---|
| Orbit | 550 km, 97.6 deg, dawn-dusk plane |
| Inertia | 2.5 / 3.0 / 2.0 kg m² |
| Reaction wheels | 10 mN m, 200 mN m s |
| Magnetorquers | 5 A m² |
| Gyro | MEMS-class: 0.17 deg/sqrt(h) angle random walk |
| Star tracker | 10/10/60 arcsec (1σ), 2 Hz |
| Flight-software rate | 10 Hz |

All numbers below come from `python python/make_figures.py`; `results/summary.md` holds the full tables.

**Monte Carlo, 30 seeds:** random initial attitude, tumble direction and gyro bias.

| Metric | Median | Worst seed |
|---|---|---|
| Detumble time (to 0.5 deg/s, held 60 s) | 28 min | 38 min |
| Pointing error p95, steady state | 97″ | 100″ |
| Pointing error p99, steady state | 116″ | 125″ |
| Knowledge error p95 | 41″ | 42″ |
| Errors inside the filter's 3σ | 99.73% | 99.66% |
| Peak wheel momentum in pointing | 28 mN m s | 47 mN m s |

![Pointing error over a run, and its steady-state distribution](figures/pointing.png)

**What drives the pointing error:** in a one-change-at-a-time error budget, gyro angle random walk dominates. It enters through the derivative term of the controller: dividing it by 10 cuts p95 pointing error from 98″ to 24″. A 10× better star tracker mostly improves knowledge (41″ to 10″), not pointing. The residual dipole and gravity gradient are negligible at this size.

![Error budget](figures/error_budget.png)

**Star-tracker outages:** during a 15-minute outage the filter runs on gyro plus magnetometer. The magnetometer's reference is an onboard dipole model that differs from the truth dipole (0.5% strength, 0.3–0.5 deg pole offset). That error is correlated along the orbit, not white noise.

- With the magnetometer sigma set to its noise level, the filter was overconfident. Across 12 outage placements, a median of 77% of errors fell inside 3σ.
- The default now inflates that sigma (0.03 per axis of the unit field vector). With it, outage knowledge error p95 ranges from 642″ to 3092″ (median 869″).
- The 3σ bound now holds in most placements (median 100%), but in the worst one only 78% of errors fall inside it.
- Estimating the field-model error as extra states, or adding a sun sensor, would be the next step.

![MEKF error and 3σ bounds through an outage](figures/estimation.png)

**Ground-target tracking:** four satellites in one plane, two minutes apart, pass a site 1.5 deg of arc (~170 km) off their ground track.

- Each slews from nadir once the site is within 50 deg, capped at 0.9 deg/s.
- It reaches 0.1 deg of the target in about 110 s and then tracks it for about 90 s.
- Tracking error is 310–340″ p95. That's larger than in nadir hold, because the reference rate comes from differencing successive reference attitudes and the reference acceleration isn't fed forward.

Other figures: [detumble](figures/detumble.png), [wheel momentum](figures/wheels.png).

## Layout

```
include/adcs/math.hpp        fixed-size matrices and quaternions (Hamilton, scalar first)
include/adcs/env.hpp         orbit, Earth orientation, dipole field
include/adcs/dynamics.hpp    rigid body + wheels, disturbance torques, actuator limits
include/adcs/sensors.hpp     gyro, star tracker, magnetometer (truth side)
include/adcs/fsw/            flight software: MEKF, B-dot, pointing and tracking, mode manager
include/adcs/scenario.hpp    configuration and the closed-loop driver
src/main.cpp                 command-line runner, writes a CSV log
tests/test_main.cpp          unit and closed-loop tests (CTest)
python/adcs_harness.py       runs scenarios, loads logs, computes metrics
python/make_figures.py       Monte Carlo, error budget, outage and tracking studies, figures
openspace/                   OpenSpace scene, recording and video overlay generators
```

## Build and run

```
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release
build/Release/adcs_sim configs/default.cfg --out log.csv          # Windows/MSVC path
build/adcs_sim configs/default.cfg --set seed=4 --set gyro_arw=5e-6  # single-config generators
pip install -r python/requirements.txt
python python/make_figures.py
```

Every config key can be overridden with `--set key=value`; `configs/default.cfg` lists them.

## OpenSpace replay

`openspace/make_scene.py` runs the replay scenarios and writes an OpenSpace asset and profile. The asset holds the spacecraft model, timeline keyframes for each satellite's position and attitude, boresight lines, field and dipole arrows, and the site marker. `openspace/make_replay.py` writes a session recording with one camera keyframe per frame. `openspace/overlay.py` adds captions and telemetry from the logs to the exported frames and encodes the clip. Tested with OpenSpace 0.22.

```
set OPENSPACE_USER=<OpenSpace>/user
python openspace/make_scene.py
python openspace/make_replay.py
# in OpenSpace with the adcs profile, play user/recordings/adcs_replay.osrectxt with frame export at 30 fps
python openspace/overlay.py <exported frame folder>
```

## Assumptions and limits

- Rigid body with three orthogonal wheels; no four-wheel pyramid, no flexible modes, no wheel friction or jitter model.
- Circular orbit with J2; no drag or solar-pressure torque.
- The magnetic field is a tilted dipole in both the truth and the flight software, with an injected model error, not IGRF.
- The flight software is given the true inertia and true position and velocity (perfect GPS), and the star tracker is aligned with the body axes.
- The magnetometer is not corrupted by the magnetorquers' own field. Real systems duty-cycle the torquers or calibrate it out.
- No Sun or Earth exclusion for the star tracker, apart from the scripted outage.
- Sensors are sampled without latency, and the flight software runs on a fixed 10 Hz tick.

## References

- F. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and Control*, Springer, 2014.
- J. L. Crassidis and J. L. Junkins, *Optimal Estimation of Dynamic Systems*, 2nd ed., CRC Press, 2012 (gyro model, sec. 7.2.1).
- J. Solà, "Quaternion kinematics for the error-state Kalman filter," arXiv:1711.02508, 2017.
- G. Avanzini and F. Giulietti, "Magnetic Detumbling of a Rigid Spacecraft," *JGCD* 35(4), 2012.
- D. A. Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed., 2013 (GMST, precession).
