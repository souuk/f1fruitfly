# Minimum-lap-time teacher and fly training

Historical checkpoint documentation. Current commands and measurements use only the
updated Shanghai circuit; see [current status](current-shanghai-only.md). Removed
executable artifacts and old-road result files remain available in prior Git branches.

## Objective and physical reference

The user replaced the 250 km/h cruise objective with minimum valid lap time. The teacher may
use the full road width and experiments with corner speeds, braking, lookahead, and local line
changes. A shorter path can help, but the shortest geometric path is not always the fastest:
a wider radius may carry more speed and improve the following straight.

Published F1 performance guides the force envelope, rather than forcing every corner to a
single number. [Mercedes describes Suzuka Turn 1 at more than 260 km/h and over 5 lateral g](https://www.mercedesamgf1.com/news/g-force-and-formula-one-explained).
That is a high-speed-corner example, not Shanghai telemetry. [Brembo's 2026 Shanghai analysis](https://www.brembo.com/en/motorsport/formula1/2026/facts-2026-china)
models Turn 14 braking from 314 to 77 km/h in 3.51 s over 158 m, with peak deceleration 3.9 g.
It explicitly distinguishes 2026 braking from the previous rules. These are reference checks,
not measured 2024 AMR24 data or a complete per-corner telemetry trace.

The model retains its previously documented AMR24 dimensions and estimated power, drag,
downforce, grip, shared longitudinal/lateral tire budget, and whole-car road checks. No grip
or engine power was increased to make a requested speed appear attainable.

The user's subsequent benchmark image gives 1:30–1:35 F1 laps. The
[FIA confirms Piastri's 2025 Shanghai pole time of 1:30.641](https://www.fia.com/events/fia-formula-one-world-championship/season-2025/chinese-grand-prix/qualifying-classification),
and [Formula 1 lists Schumacher's race-lap record as 1:32.238](https://www.formula1.com/en/information/china-shanghai-interational-circuit-shanghai.7ESK3ZQ5DHqihx3DpPZKWL).
The former schematic racing line had minimum local radius about 5.06 m and a planned minimum speed
about 29.1 km/h; 12.5% of its length has a planned speed below 100 km/h. Those measurements
identified a geometry limitation. The user explicitly authorized replacing that schematic
with more accurate Shanghai data. The old track remains available with `--legacy-track`.

## Corrected Shanghai geometry

Use [TUMFTM/racetrack-database](https://github.com/TUMFTM/racetrack-database), pinned to
`e59595d1f3573b30d1ded6a08984935b957688e0`: a smoothed OpenStreetMap GPS centerline, widths
estimated from satellite images, and a minimum-curvature reference racing line. The upstream
authors warn that accuracy varies; this is a substantial improvement over a traced diagram,
not a surveyed track or a digital twin. Source README, attribution, and LGPL/GPL/ODbL license
texts are included. No data downloads are required at runtime.

The raw centerline contains 1,090 points and measures 5,445.249 m. Translate it to the local
origin and scale centerline/reference positions uniformly by about 1.001056 to the official
5,451 m distance. Preserve measured right/left widths: total road width varies from 10.033 to
17.816 m. Build the exact closed road ribbon from those asymmetric boundaries; raycasts,
whole-car containment, reset clearance, checkpoint crossing extents, and the viewer use that
same geometry. Track identity now includes every local width, preventing a model or teacher
trained on another road from silently loading. Explicit training transfer retains parent
track identity in metadata; learned inference still enforces the target identity.

The old 138.25 s fly result and all earlier results used a different schematic road. Their
times cannot be used to claim a driving improvement on the corrected road. A 1:30 F1 target
remains a reference goal: this 2D model omits a matched car setup, full aero map, tire thermal
behavior, suspension, elevation, gears, DRS and ERS deployment. Its timing is real simulation
time, not rescaled to match the benchmark.

The new racing teacher has **no cruise-speed setting or 250 km/h limiter**. Its planner uses
curvature, available tire/aero grip and braking feasibility. Actual straight speed follows
power versus drag. The car's former numerical speed clamp is removed; 370 km/h remains only
the sensor-normalization and reset reference. The racing planner solves the natural steady
speed from the existing power/road-load functions. This is not physically unlimited speed.

## Search and frozen demonstrations

`racing.py` starts from the attributed TUM reference, projects it into road coordinates, and
optimizes a periodic path inside the asymmetric road corridor with 2 m center-to-boundary
clearance. Its differentiable proposal cost combines integrated squared curvature, length,
and curvature smoothness. The optimizer and driver use identical vertices/normals, avoiding
sampling-grid kinks. Complete simulation rollouts decide which changes improve actual time;
the proposal cost does not establish a global optimum or claim to be measured lap time.

The speed planner uses the model's speed-dependent grip, propagates braking requirements
backwards and acceleration feasibility forwards. Longitudinal feedforward follows that speed
profile. The teacher reserves the physical tire budget needed for its actual requested turn,
including line recovery. This is part of generating training labels; it is never a filter on
the fly's applied outputs.

The search tests grip utilization, braking utilization, lookahead, local entry/apex/exit
offsets, and 32 smoothly interpolated local corner-speed gains. Only a complete valid lap
with lower measured time replaces the saved teacher. Off-track and slower trials remain in
the report. Plan writes are atomic, resume remeasures the supplied incumbent, and Ctrl+C
preserves the last accepted plan. The finite search performed for this update is recorded
below; ongoing experimentation is available explicitly with `--trials 0`.

The racing plan binds the exact track identity and records its config and source line.
Demonstrations record the frozen teacher-plan hash; a running search cannot silently change
the teacher that generated a training dataset. The fly still receives only 17 road rays plus
speed, lateral speed, and yaw rate. Runtime neural steering/throttle outputs are applied
directly. Neither the optimizer, racing line, track coordinates, nor teacher participates
in learned evaluation or `watch`.

## Continue experimenting

```powershell
uv run --no-sync python -m flydriver optimize-teacher --resume src/flydriver/assets/racing-teacher.npz --output artifacts/racing-teacher.npz --trials 32
uv run --no-sync python -m flydriver optimize-teacher --resume artifacts/racing-teacher.npz --output artifacts/racing-teacher.npz --trials 0
uv run --no-sync python -m flydriver evaluate --teacher --teacher-plan artifacts/racing-teacher.npz --runs 10 --report artifacts/racing-teacher-evaluation.json
uv run --no-sync python -m flydriver collect-demos --teacher-plan artifacts/racing-teacher.npz --sections 64 --standing-starts --rollout-checkpoint src/flydriver/assets/imitation.pt --policy-probability 0.5 --policy-laps 8 --output artifacts/racing-demos.npz
```

Stop continuous search with Ctrl+C. It saves improvements as they occur; it does not silently
retrain or replace the fly. Train a candidate, evaluate completion and lap times, and only then
promote it. The default teacher CLI loads the bundled accepted racing plan; an explicit
`--target-speed-kmh 86.4` or `--target-speed-kmh 250` retains the legacy centerline teacher.

## Measurements

Teacher and geometry implementation is complete; fly retraining remains in progress in this
increment. The default fly is preserved until a corrected-track candidate passes driving
validation. `watch` and learned evaluation can resolve either known road by checkpoint track
identity; an explicitly supplied mismatched road still fails.

The accepted teacher completes **10/10** fixed starts. Median lap: **100.475715 s**; mean speed:
**190.898887 km/h**; peak: **346.254190 km/h**. These are full physical laps with all ordered
checkpoints and whole-car boundary checks. The best single search lap is 100.470 s. This is
still slower than the real F1 benchmark; no claim of matching it is made.

The final frozen dataset contains **58,947 samples / 146 episodes**: six required valid teacher
laps, 128 mixed-policy section attempts, and 12 policy-only attempts. A frozen preliminary fly
visits imperfect states; every action label comes from the accepted teacher before stepping.
Ninety-one attempts end off track and are retained as correction data. The labeler and training
initializer are supplied as binary frozen inputs. They come from an earlier corrected-track
curriculum: 61,745 samples, 6 laps and 96 sections; that preliminary training was stopped after
validation plateaued and the smoother teacher became available. It is not a successful release.

Current training uses a 128-unit nonlinear readout, the same 256 neurons / 7,305 directed edges,
positive magnitude gains with unchanged edge signs/pattern, and the same 20 sensor inputs.
The architecture has 45,835 trainable parameters. All neural actions remain direct outputs.
Development-lap selection ranks completion first, then median lap time (partial progress if
none complete); held-out whole-episode loss is recorded separately. Final ten-start evaluation
will be regression evidence on this developed track, not an unseen-track benchmark.

Teacher/geometry increment validation: 207 non-integration tests passed (one raw-source
integration test excluded), then the added canonical-road-resolution test passed separately.
Ruff lint/format, whitespace checks, and default neural `watch` headless playback pass. The
prior default checkpoint remains functional on its recorded schematic road during retraining.

## Sensor-visible teaching line

The unrestricted teacher uses whole-track position to prepare for corners beyond the fly's
180 m ray range. Its first corrected-track imitation run completed 450 epochs without a
valid development lap. A local neuron-response experiment also failed to improve completion
and was not added to the controller.

The separate `imitation-teacher.npz` delays lateral positioning until road curvature appears
within 100 m. A smooth mask blends toward the road center on long straights. The configuration
bounds this horizon plus mask smoothing and pursuit lookahead by the ray range. This reduces
hidden intent in labels; it does not prove every braking/steering decision is fully observable.
The unrestricted accepted racing teacher is preserved.

Four measured probes (seed 71) produced a teaching plan that completes **10/10** fixed starts:
median **103.091540 s**, mean **186.111459 km/h**, peak **343.067251 km/h**. It has no speed cap.
Its search and evaluation are saved alongside this report. The sensor-visible teacher and
left/right training augmentation pass 45 focused tests; Ruff lint and format checks pass.
Reflected samples enter training only, after whole-episode validation splitting. Neural
connectivity, sensor inputs, runtime propagation and direct action outputs are unchanged.

The new frozen curriculum contains **75,356 samples / 146 episodes**, collected with seed 31:
six valid teacher laps, 128 sections (10% policy actions, alternating standing starts), and
12 independent policy attempts. Twenty-one attempts end off track and are retained for
correction labels. Collection takes 134.27 s on the local CPU. Its report records teacher,
graph, track and labeler hashes. `visible-initializer.pt` is the selected epoch 350 from the
unsuccessful unrestricted-line run, whose full report is retained as
`unrestricted-line-training.json`; it is a development input, not a successful driver.

Training this curriculum uses 200 epochs, learning rate 0.0007, steering weight 64, mirror
augmentation and unassisted development-lap selection every 25 epochs. Full regression suite:
**211 passed, 1 integration test deselected**, in 63.56 s. Fly validation remains in progress.

An additional 48 teacher-labeled fly attempts plus two valid teacher laps (seed 41) produced
20,690 correction samples. `visible-recovery.npz` aggregates these with the 75,356-sample
curriculum, preserving separate episode IDs and recording both source hashes and collection
metadata. Its frozen labeler and initializer accompany it. Early development selection
improves to approximately 750 m, still without a complete lap. Further iterations collect
corrections at each improved policy's own failure states rather than treating lower loss as
driving success.

The installed package has been rebuilt and synchronized for `uv run --no-sync`. The preserved
default fly completes five of five fresh installed-package laps on its recorded schematic
road. Wheel/source archives contain the attributed geometry, teacher plans, licenses and
frozen training inputs; development artifacts and caches are excluded.

## Final status of this increment

The teacher and corrected geometry are complete. **A corrected-track fly release is not
complete.** The default checkpoint is deliberately preserved; running `watch` still drives
the validated earlier fly on its recorded schematic road. Manual `play` uses the corrected
Shanghai road. No teacher is substituted for the fly in playback.

The visible-line run was stopped after 120 logged epochs during its epoch-125 evaluation;
its best saved development checkpoint is epoch 100 (mean distance 722.68 m, no valid laps).
The first recovery-data run was stopped after 40 logged epochs, preserving its best epoch 20
(750.47 m, no valid laps). Eight subsequent collection/training rounds, each adding 16
independent policy starts and one valid teacher lap, did not beat that incumbent. Their
completion/progress history is recorded in `visible-racing-iterations.json`.

Within-decision neuron activity retention did not improve driving and was not integrated.
A separate diagnostic MLP that bypassed the fly graph also failed to complete a lap after
100 epochs (best mean distance 668.83 m). This diagnostic is not a fly controller, and its
checkpoint is neither bundled nor accepted by the production loader. Its compact results
are retained in `sensor-oracle-diagnostic.json`; they do not establish which remaining
limitation is dominant. A centerline curriculum teacher was measured at 115.35 s over three
valid starts, and its collection finished, but no fly trained on that curriculum is claimed.

Development training has stopped. The failed candidates, special experimental formats and
unfinished evaluation files remain under ignored `artifacts/`, separate from the shipped
default. No fly architecture changes from these experiments enter this release. The final
source remains covered by the 211 passing regression tests and lint/format checks above.
