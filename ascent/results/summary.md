# Ascent study results

Written by `python ascent/study.py`. Target: 550 km circular, 97.6 deg, from 34.6 deg N.

| Case | Stage 1 reserve (kg) | Recovery hardware (kg) | Payload (kg) | Loss vs expendable | MECO speed (m/s, Earth-relative) | MECO altitude (km) | Downrange at MECO (km) |
|---|---|---|---|---|---|---|---|
| expendable | 0 | 0 | 13,300 | 0.0% | 2,835 | 103 | 87 |
| downrange | 10,672 | 2,000 | 11,396 | 14.3% | 2,614 | 96 | 77 |
| hardware only | 0 | 2,000 | 13,022 | 2.1% | 2,803 | 102 | 86 |
| RTLS | 37,463 | 2,000 | 8,009 | 39.8% | 2,183 | 83 | 59 |

Downrange landing: 1000 m/s for entry and landing. RTLS: boostback 1595 m/s (rough estimate) plus the same.

Reserve sweep, no recovery hardware:

| Reserve (% of stage 1 propellant) | Reserve (kg) | Payload (kg) | Loss | Payload lost per kg of reserve (kg) |
|---|---|---|---|---|
| 0.0% | 0 | 13,300 | 0.0% | nan |
| 2.5% | 9,875 | 11,758 | 11.6% | 0.156 |
| 5.0% | 19,750 | 10,369 | 22.0% | 0.148 |
| 7.5% | 29,625 | 9,112 | 31.5% | 0.141 |
| 10.0% | 39,500 | 7,967 | 40.1% | 0.135 |
| 12.5% | 49,375 | 6,920 | 48.0% | 0.129 |
| 15.0% | 59,250 | 5,959 | 55.2% | 0.124 |
| 17.5% | 69,125 | 5,074 | 61.9% | 0.119 |
| 20.0% | 79,000 | 4,255 | 68.0% | 0.114 |

Sensitivity of the downrange case:

| Change | Reserve (kg) | Payload (kg) | Expendable (kg) | Loss |
|---|---|---|---|---|
| landing dv 700 m/s | 7,077 | 11,923 | 13,300 | 10.4% |
| landing dv 1300 m/s | 14,658 | 10,834 | 13,300 | 18.5% |
| hardware 1 t | 10,262 | 11,577 | 13,300 | 13.0% |
| hardware 4 t | 11,493 | 11,040 | 13,300 | 17.0% |
| stage 1 dry +10 % | 11,657 | 10,970 | 12,967 | 15.4% |
| stage 2 Isp -5 s | 10,672 | 10,855 | 12,729 | 14.7% |

Expendable: max q 28.5 kPa; rocket-equation (vacuum) delta-v 10,422 m/s.
Downrange optimum re-flown at a 0.25 s step: misses [-0.001, 0.0, 0.004, 0.001] (km, 0.1 deg, m/s, 0.01 deg).
