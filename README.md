# leo-adcs-sim

Attitude determination and control (ADCS) simulation for a ~50 kg LEO smallsat, written in C++17, with a Python analysis harness and an OpenSpace replay of the results. A separate [ascent study](#ascent-study) works out what a first-stage landing reserve costs in payload on the launch into the same orbit.

![OpenSpace replay: four satellites take turns tracking a ground site](media/adcs_replay.gif)

*Positions, attitudes and boresights in the [replay](media/adcs_replay.mp4) come from the simulation logs.*

## What it does

- Detumbles with magnetorquers only (B-dot).
- Estimates attitude and gyro bias with a multiplicative EKF, from a gyro, star tracker and magnetometer.
- Points with three reaction wheels, at nadir or at a ground target, and dumps momentum with the magnetorquers.
- Keeps the flight software (`src/fsw/`) apart from the truth models. It sees sensor samples, GPS and wheel speeds, never the true attitude.

## Build and run

```
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release
build/Release/adcs_sim configs/default.cfg --out log.csv     # build/adcs_sim on Linux and macOS
```

Override any key in `configs/default.cfg` with `--set key=value`. To rerun the studies and figures:

```
pip install -r python/requirements.txt
python python/make_figures.py
```

## Results

Monte Carlo over 30 seeds, with random initial attitude, tumble direction and gyro bias:

| Metric | Median | Worst seed |
|---|---|---|
| Detumble time (to 0.5 deg/s, held 60 s) | 28 min | 38 min |
| Pointing error p95, steady state | 97″ | 100″ |
| Knowledge error p95 | 41″ | 42″ |
| Errors inside the filter's 3σ | 99.73% | 99.66% |

![Pointing error over a run, and its steady-state distribution](figures/pointing.png)

- Gyro noise drives the pointing error. Dividing it by 10 cuts p95 from 98″ to 24″.
- Ground-target tracking error is 310–340″ p95.
- In a 15-minute star-tracker outage, knowledge error p95 rises to a median of 869″. In the worst of 12 cases, only 78% of errors stay inside the filter's 3σ.

Full tables are in [`results/summary.md`](results/summary.md). The scenario, models, outage study and OpenSpace steps are in [`docs/details.md`](docs/details.md).

## Ascent study

[`ascent/`](ascent/) is a Python point-mass ascent model of a generic two-stage launcher to the same 550 km, 97.6° sun-synchronous orbit, with the steering and payload optimized by SLSQP. It asks how much payload the first stage gives up when it keeps propellant for a landing:

| Recovery mode | Payload | Lost vs expendable |
|---|---|---|
| Expendable | 13.3 t | — |
| Downrange landing | 11.4 t | 1.9 t (14%) |
| Return to launch site | 8.0 t | 5.3 t (40%) |

The downrange loss stays between 10% and 19% over the assumptions swept. The decision memo is [`ascent/MEMO.md`](ascent/MEMO.md), and how to run it is in [`ascent/README.md`](ascent/README.md).

## Limitations

- Rigid body, circular orbit with J2, no drag or solar-pressure torque.
- The magnetic field is a tilted dipole with an injected model error, not IGRF.
- The flight software is given the true inertia, position and velocity.
- Sensors have no latency, and the star tracker has no Sun or Earth exclusion.
- The flight software has not run on flight hardware.

## References

- F. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and Control*, Springer, 2014.
- J. L. Crassidis and J. L. Junkins, *Optimal Estimation of Dynamic Systems*, 2nd ed., CRC Press, 2012 (gyro model, sec. 7.2.1).
- J. Solà, "Quaternion kinematics for the error-state Kalman filter," arXiv:1711.02508, 2017.
- G. Avanzini and F. Giulietti, "Magnetic Detumbling of a Rigid Spacecraft," *JGCD* 35(4), 2012.
- D. A. Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed., 2013 (GMST, precession).
