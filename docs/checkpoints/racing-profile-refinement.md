# Refine racing-profile targets without losing full laps

The selected neural driver improves the canonical median from **150.017430 to
149.350193 seconds** (0.445%), completing **10/10 canonical and 20/20 additional
selection laps**. A fresh seed-20261105 audit completes **20/20** more laps at
**149.360688 seconds**; its session-parent comparison also completes all twenty
at 150.017482 seconds. These are separate from the selection starts.

The selected actor is global epoch **8,446**, SHA-256
`0448a2168204881e171a2559418dd5364949ab9027c2c23eb88e020031e304a2`.
The cumulative completed ledger reaches **8,548** after all rejected trials.
One closed-form search round counts separately from its fitness probes and from
ordinary imitation epochs. The fly graph, encoder, hidden readout, steering row,
twenty sensors, vehicle physics and ordered lap rules remain unchanged in the
selected actor; exact tensor comparison verifies that only its final pedal row
differs from the session parent. Teachers never act during neural evaluation.

All measurements use updated Shanghai
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`
and graph `09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.

## Bounded experiments

| Trial | Result |
|---|---|
| Centerline racing profile, six original pedal fits | No candidate completes a canonical lap |
| Smaller mixtures and stronger ridge, twelve fits | 149.979691-second canonical median; passes additional-start selection |
| Teacher labels on two complete neural trajectories, twelve fits | Selects 149.350193 seconds; passes additional-start selection |
| Full racing line, 100 coordinated imitation epochs, mix 0.03, LR 0.00001 | No evaluated candidate improves the protected actor |
| Full racing teacher labels on neural trajectories, nine action-space fits | No candidate completes a canonical lap |
| Acceleration targets only on clear, nearly straight observations, nine fits | No candidate completes a canonical lap |

The centerline profile uses grip fraction 0.6, brake fraction 0.6, lookahead
0.65 seconds and a 60 m/s cap. Its teacher-only demonstration laps are about
138 seconds. Accepted teacher sections cover all 32 gates. The winning round
uses teacher mixture 0.01 and ridge 0.1 on the source neural trajectories;
all samples participate in fitting, with autonomous driving selecting weights.
Larger teacher mixtures do not imply proportionally bounded runtime action
changes. The action-space alternative linearizes tanh action error to avoid
large inverse-tanh corrections at saturated outputs; this mechanism passes
steering-preservation and save/reload tests, but did not produce a winning actor.

## Why the pace remains conservative

![Single valid attempts: speed and pedal profiles](racing-profile-speed.png)

The figure compares one valid default-start attempt per driver, rather than
aggregate lap records. The selected fly runs 149.371700 seconds with a
224.197 km/h peak and full throttle on 9.03% of decisions. The racing teacher
runs 100.473498 seconds with a 346.253 km/h peak and full throttle on 51.85%.
Both reach 100 km/h 2.6 seconds after reset; reaching 200 km/h takes 5.533 versus
4.567 seconds. Reset-to-speed measurements are distinct from valid lap timing.

The neural speed plateau near 210–220 km/h on long straights is learned behavior,
not a vehicle speed limit. It inherits a centerline speed curriculum, while the
teacher uses a planned racing line. Increasing throttle alone changes the states
reached at corner entry and repeatedly loses lap completion. The coordinated
trial commonly fails around route distance 3,150 m; its epoch-ten candidate
reaches about 5,185 m before failing. Lower supervised loss does not establish
stable autonomous driving.

The teacher has full track geometry and planned braking; the stateless neural
controller sees only seventeen current road-edge rays (180 m maximum), speed,
lateral speed and yaw rate. This information difference is a plausible further
constraint, not a measured causal limit. There is no evidence that 150 seconds
is an architectural lower bound. Nor is there evidence yet that fly wiring
outperforms conventional wiring. The current teacher is about 100.5 seconds;
sub-90 neural laps require further pace improvements beyond reproducing it.

## Reproduction and limits

`scripts/refine_racing_profile.py` supports teacher-trajectory or on-policy
collections, pedal-only fitting, and isolated coordinated imitation. Explicit
mix/ridge grids and the local action-space objective are available. Every
candidate still needs the same ten-start comparison and twenty-start selection
gate. The persistent best and bundled weights contain the selected, measured
bytes; the final manifest includes the full completed ledger.

Evidence is under `data/checkpoints/racing-profile-refinement-2026-10-23/`,
including candidates, source actors, demonstrations, exact runner copies,
regression output and a SHA-256 inventory. Original artifact paths in reports
describe their execution locations; archive paths retain the same suffixes.
[Complete measurements](racing-profile-refinement.json).

Runtime: Windows, Python 3.11.9, CPU PyTorch 2.14.1, NumPy 2.4.6; sixteen available
logical CPUs, twelve training threads and eight one-thread driving workers.
The fresh audit uses two workers. No training speedup is claimed. All **469
non-integration tests** pass (one integration test deselected) in **44.19 seconds**;
Ruff lint/format and whitespace checks pass. The environment remains editable.
