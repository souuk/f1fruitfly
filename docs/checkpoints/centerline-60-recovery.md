# Recover reliable 152-second neural laps

One bounded recovery selects global epoch **8,288** with canonical median
**152.534658 seconds** and additional-start median **152.534823 seconds**. Both
sets complete all laps: **10/10 + 20/20**, seed 20261221 for the additional set.
The preceding 153.527918-second incumbent also completes every comparison lap.
This is a **0.65%** pace improvement, or **14.91%** from this session's independently
reproduced 179.268688-second baseline. The completed ledger reaches **8,338**.

Track identity:
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
Graph identity:
`09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.
Checkpoint SHA-256:
`c168dc7f27e26b524e084f1701719be4da288fc01766db0de7e7cc900f8fe075`.

## Correct the strongest failed actor's visited states

Use the [rejected direct trial](centerline-60mps.md)'s local epoch 30, global
8,168, with hash `0519d3975c885f281135d1413dc45ff48cf20fa60913897c8107d18692c29e36`.
Four independent neural source starts, seed 20261220, supply prefixes and late
teacher recoveries. All **36/36** offline rescues pass their required distance;
the retained dataset contains **15,940** labels. These are teacher-data outcomes,
not unassisted neural completions. Related rescues share source trajectories.
The exact full centerline teacher configuration is carried through the new JSON
interface: 60 m/s maximum, 8 m/s² braking, 0.6 grip fraction and 0.65 s lookahead.

Merge with the 66,836-sample base, giving **82,776 samples**, split by episode into
**67,336 training / 15,440 validation**. Fit 100 epochs, seed 107, learning rate
0.0001, batch size 512, steering weight 64, full teacher targets, existing edge
gains and the 128-unit readout. Six training threads and six single-thread driving
workers fit the eight-CPU host's 75% pool. Physics, road, sensors, graph, actions
and lap validity remain unchanged.

| Local epoch | Canonical completed laps | Median valid lap |
|---|---:|---:|
| 1 | 0/10 | unavailable |
| 25 | 10/10 | 152.556 s |
| 50 | 10/10 | **152.535 s** |
| 75 | 10/10 | 153.638 s |
| 100 | 10/10 | 153.510 s |

Collection takes **81.742 seconds**; fitting plus canonical checks takes
**548.379 seconds**; the fitted trial including its additional-start gate takes
**723.566 seconds**. Wrapper startup/merge time is not separately measured.
Runtime is Windows, Python 3.11.15, CPU PyTorch 2.14.1 and NumPy 2.4.6. These are
single-run timings, without a speedup claim. Whole-episode loss is diagnostic;
both unassisted driving gates determine acceptance. The earlier expanded audit
of epoch 8,013 is not attributed to this new actor.

The bundle and `data/checkpoints/centerline-lap-8288/` preserve identical evaluated
weights and manifests. The complete collection, full teacher configuration,
source identity, merged data, every checked actor and reports are archived under
`data/checkpoints/centerline-60-recovery/`. This bounded imitation fit is complete;
its optimizer is not saved for exact resumption. A fresh fit can initialize from
the selected actor; earlier resumable PPO states remain preserved separately.
[Complete trial and both gates](centerline-60-recovery-trial.json).

## Isolate pedal adaptation next

`scripts/refine_pedal_readout.py` prepares six bounded closed-form fits on a
chosen validated teacher dataset. It freezes the encoder, fly propagation, edge
gains, first readout layer and final steering row, fitting only the final pedal
row toward teacher/parent mixtures 0.03, 0.1 and 0.3 with ridge 0.0001 or 0.01.
Inference still uses the ordinary single fly actor with two direct outputs.
Changing pedal can change visited states, so fixed steering weights alone do not
guarantee reliable driving. All six saved actors receive canonical checks; up to
three strict improvements receive the separate twenty-start gate before promotion.
One completed search round counts as one refinement epoch, separately from its
six fitness probes or ordinary imitation epochs.

Two focused tests cover both linear and nonlinear readouts: they preserve parent
and non-pedal tensors, preserve steering outputs, learn a known pedal change and
reproduce the fitted outputs after checkpoint reload. This is tool validation,
not a claim that the new neural pace experiment has succeeded.

## Faster teacher profiles without changing the path

Three separate single default-start probes keep all offsets at zero, use a
60 m/s racing-planner target, brake fraction 0.6 and lookahead 0.65 s:

| Requested planner grip fraction | Teacher completion | Valid lap |
|---|---:|---:|
| 0.60 | 1/1 | 138.285 s |
| 0.75 | 1/1 | 129.028 s |
| 0.85 | 1/1 | 125.242 s |

The physical grip/force model is unchanged; these fractions are offline teacher
requests. These pilots are distinct from both neural laps and the **100.476-second
racing-teacher benchmark**. They motivate a future centerline profile curriculum
before introducing lateral line changes. Full two-lap/section data collection
and the ordinary neural gates are still required. Plans, source bytes, hashes,
logs and [all probe results](centerline-racing-profile-probes.json) are retained
under `data/checkpoints/centerline-racing-profile-probes/`.

Release verification: **466 non-integration tests pass**, one integration test is
deselected, and Ruff lint/format and whitespace checks pass. The active environment
remains editable. The preceding recovery-provenance fix passes hosted CI and is
preserved on `master` before this increment is pushed.
