Monte Carlo, 30 seeds (random initial attitude, 3 deg/s tumble direction, gyro bias):

| metric | median | worst seed |
|---|---|---|
| detumble time (to 0.5 deg/s held 60 s) | 28 min | 38 min |
| pointing error p95 (arcsec) | 97 | 100 |
| pointing error p99 (arcsec) | 116 | 125 |
| knowledge error p95 (arcsec) | 41 | 42 |
| fraction of errors inside filter 3-sigma | 0.9973 | 0.9966 |
| peak wheel momentum in Point (mN m s) | 28 | 47 |
| MEKF re-initializations | 0 | 0 |

Pooled steady-state pointing error: p95 97", p99 117" (0.032 deg).

Seed 1, during the 15-minute star-tracker outage (gyro + magnetometer only): knowledge error p95 379", pointing error p95 404", 1.000 of per-axis errors inside 3-sigma.

12 outages of 15 minutes starting at different points in the orbit: knowledge error p95 within an outage ranges 642-3092" (median 869"); fraction of per-axis errors inside 3-sigma ranges 0.78-1.00 (median 1.00).

Error budget (10 seeds each, p95 arcsec):

| case | pointing p95 | knowledge p95 |
|---|---|---|
| baseline | 98 | 41 |
| gyro ARW / 10 | 24 | 17 |
| star tracker sigma / 10 | 89 | 10 |
| no residual dipole | 98 | 41 |
| no gravity gradient | 98 | 41 |
| controller wn 0.1 -> 0.2 rad/s | 75 | 41 |

Target tracking (four satellites, site 1.5 deg of arc off the ground track, tracking starts at 50 deg off nadir, slew cap 0.9 deg/s):

| satellite | slew to within 0.1 deg (s) | time tracked within 0.1 deg (s) | pointing error p95 after lock (arcsec) |
|---|---|---|---|
| A | 113 | 94 | 322 |
| B | 111 | 94 | 339 |
| C | 110 | 92 | 308 |
| D | 108 | 90 | 311 |
