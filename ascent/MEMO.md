# Memo: what a first-stage landing reserve costs in payload

**Question.** For a generic two-stage launcher flying to a 550 km, 97.6° sun-synchronous orbit, how much payload is lost by keeping first-stage propellant for a landing, and which recovery mode is worth flying?

**Answer.**

| Recovery mode | Payload | Lost vs expendable |
|---|---|---|
| Expendable | 13.3 t | — |
| Downrange landing (1,000 m/s entry and landing, 2 t of legs and fins) | 11.4 t | 1.9 t (14%) |
| Return to launch site (adds a ~1.6 km/s boostback) | 8.0 t | 5.3 t (40%) |

**Recommendation.** Plan on the downrange landing for payloads up to about 11 t. Return to the launch site only fits payloads under about 8 t, so keep it for light missions. Above 11.4 t the stage has to be expended.

**Why the numbers come out this way**

- **Each kilogram of reserve costs about 0.11–0.16 kg of payload.** Propellant kept in stage 1 is mass carried to staging and then dropped. It lowers the speed at MECO, so stage 2 has to make up the difference. The cost per kilogram falls a little as the reserve grows.
- **Most of the downrange cost is propellant, not hardware.**
  - The 2 t of landing hardware on its own costs 0.28 t (2.1%).
  - The 10.7 t propellant reserve costs the rest.
- **RTLS is expensive because the reserve feeds on itself.** The boostback has to cancel the stage's downrange speed and fly it back. A bigger reserve means a slower MECO, which means a smaller boostback. The study solves for the reserve at which these agree: 37.5 t, and MECO slows from 2.8 to 2.2 km/s.

**How sure we are**

- **The downrange loss ranges from 10% to 19%** over the assumptions swept in `results/summary.md`:
  - entry and landing Δv from 700 to 1,300 m/s
  - landing hardware from 1 to 4 t
  - stage 1 dry mass +10%
  - stage 2 Isp −5 s

  The landing Δv is the assumption that matters most.
- **Every case is optimized for its own trajectory.** Steering and payload are optimized together for each case, so a recovery mode isn't penalized for flying the expendable trajectory.
- **The optimizer is checked:**
  - Re-flying an optimum at a 4× finer step misses the orbit by under 1 m and 0.004 m/s.
  - A different first guess finds the same payload, within 20 kg.
  - The checks in `tests/` cover these and more.

**Limits** (these bound what the memo can claim)

- **The vehicle is generic.** Its masses, thrusts and Isp are round, plausible numbers, not a real launcher's.
- **Treat the absolute payloads as conservative and the losses as the result.** Stage 2 burns straight to 550 km, with no low insertion followed by coast and circularization, which adds gravity loss: total losses come out about 2.2 km/s, against 1–2 km/s for real ascents.
- **The landing isn't simulated.** The reserve comes from the rocket equation with an assumed Δv. The RTLS boostback is a drag-free estimate, and a real optimized boostback would likely need less.
- **Simple aerodynamics.** The atmosphere is exponential, with a fixed drag coefficient. The model is three degrees of freedom: no attitude dynamics, no aerodynamic load limit beyond a 5 g throttle limit, and no engine-out cases.

**Next steps if this decision mattered**

- Simulate the landing trajectories so the reserves aren't assumed.
- Add a coast-and-circularize ascent.
- Re-run the sweep on a real vehicle's data.

Reproduce everything with `python ascent/study.py`, about 10 minutes.
