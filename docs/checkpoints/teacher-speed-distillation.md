# Faster teacher imitation: progress in speed, no full-lap promotion

The protected default remains **149.179625 seconds** at selected global epoch
**9,360**, SHA-256
`04579d771418c493b7181f4c7897ebfe69750f96fa824f9b15c00c39091e6ff9`.
Its previously published 30 selection laps and 20 fresh-audit laps are carried
forward by exact checkpoint identity, rather than reattributed to this batch.
No new candidate completes an unassisted canonical lap: **0/930 attempts across
93 checked fly candidates**. Failed attempts have unavailable lap times.

A faster experimental fly reaches **304.868 km/h** and a mean route distance
of **716.423 m**, after three rounds of practice from teacher-recorded states
around the entire circuit. This is progress through a fast start and early
corners, not a valid lap or a faster release checkpoint. The actor is retained
separately as `experimental-fast-source.pt`; default playback never selects it.

All driving uses updated Shanghai
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`
and graph `09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.
Vehicle forces, road boundaries, timing, twenty numerical sensors, graph
topology/signs and direct neural action application are unchanged.

## Bounded experiments

| Experiment | Budget | Best independent outcome |
|---|---:|---|
| Cached fly activity, mixed racing/recovery examples | 200 readout epochs, 4 checks | About 312 m, no completed laps |
| Cached fly activity, two clean racing laps | 3,000 readout epochs, 4 checks | About 101 m, no completed laps |
| Fresh fly, action loss, twelve clean racing laps | 500 epochs, 11 checks | About 493 m, no completed laps |
| Fresh fly, pre-limit/logit loss, same twelve laps | 500 epochs, 11 checks | About 152 m, no completed laps |
| Failure-state recovery from the fresh action-loss actor | Two 200-epoch rounds, 18 checks | About 579 m; second round regresses and stops |
| Source-bounded joint steering/pedal fits | One 12-probe round | Repeated late failures around 3,150–5,185 m |
| Final-corner teacher rescues with protected-prefix anchors | One 6-probe round | About 4,811 m, no completed laps |
| All-corner teacher-state practice | Three 200-epoch rounds, 27 checks | Mean distance 532 → 566 → 716 m, no completed laps |

The budgets advance the cumulative fly-training ledger from **9,488 to 14,690**:
3,200 cached-readout dataset passes, 1,000 fresh imitation passes, 400 failure
recovery passes, 600 all-corner practice passes and two closed-form search rounds.
Search rounds are distinct from their 18 fitness probes and from dataset passes.
The conventional reference below is excluded from the fly ledger. No claim is
made that these different training units represent equal computation.

## Separate fitting error from closed-loop control

`distill_readout` freezes the input encoder and fly graph, caches propagated
activity, and trains the existing nonlinear output layers. It standardizes
activity using training episodes only and folds that transform back into the
same readout architecture when saving. Whole episodes are held out. Saturated
output commands can receive gradients through an optional pre-limit/logit
objective; finite target actions are clipped to ±0.999 before inverse tanh.
Tests verify escape from a deliberately wrong saturated output, unchanged core
tensors, checkpoint reloads and episode-level separation.

`train_imitation` also supports `loss_space="logits"`; ordinary action loss
remains the default. Teacher mixtures still occur in action space, and validation
continues to measure actual action error against teacher labels. Training loss
reports identify their space, so logit MSE must not be compared numerically with
action MSE. `train_curriculum_trial.py --loss-space logits` exposes the option
inside the usual isolated-store/two-gate workflow.

Neither logit fitting nor a fresh encoder establishes a driving improvement.
With only one of two clean laps used for fitting, the cached-readout trial has
steering MSE about 0.00057 on its training lap versus 0.01252 on the held-out lap;
large errors concentrate near its differently perturbed start. The fresh
action-loss fly reaches validation steering MSE about 0.00035 and pedal MSE
0.00897 at epoch 500, but still fails the first part of the circuit. Low mean
prediction error does not establish sufficiently precise corrective feedback.

The source-bounded ridge tool clips desired logit corrections, then shrinks
fitted parameter changes so their measured maximum on recorded source states
respects the requested per-action limits, apart from float32 compilation
roundoff. This is a bound on those states, not a guarantee on new trajectories.
It compiles to ordinary readout weights and adds no runtime action filter.

## Practice at every corner

Early faster models repeatedly fail before visiting most of the circuit.
`collect_racing_state_practice.py` first records two complete teacher laps,
capturing actual car/tracker states approximately every 100 m. From each it
starts up to three bounded continuations: nominal, −0.1 m/−0.004 rad, and
+0.1 m/+0.004 rad. The neural model alone controls each continuation for up to
1.5 seconds; the teacher supplies offline labels at the visited states.

These are assisted training starts, not unassisted full-lap completions. All
related continuations from one teacher lap share an episode ID to avoid treating
each nearby start as an independent held-out episode. The three collections
contain **14,608**, **14,047** and **14,108** examples. They are merged into the
matching teacher curriculum, preserving its plan/configuration hashes. Three
200-epoch fits use learning rate 0.0003 and twenty-five-epoch driving checks.
Each round advances its strongest independent candidate, but none earns
publication. The bounded pipeline takes **672.413 seconds**.

Tests ensure teacher labels are stored while neural commands actually control
the continuation, failed teacher source laps cannot create a practice dataset,
related starts remain grouped, and no practice result is called a full-lap rate.
The initial collector attempt failed on a missing diagnostic state key before
writing data; its log is preserved and the corrected run is archived separately.

## Diagnostic controls and clearance

A conventional sensor-only reference uses two 256-unit tanh hidden layers and
the same twelve-lap data, episode split, seed 157, batch size 512, learning rate
0.001, cosine schedule, steering weight 64 and 500-epoch budget. It has **71,682
trainable parameters**, versus **45,835** in the fly actor. Its checked epochs
100/200/500 complete **0/30** laps; epoch 500 reaches about **388 m** on average
despite validation steering/pedal MSE **0.000111 / 0.001492**.

This single reference is a diagnostic for the learning setup. Different parameter
counts/architectures and one seed do not isolate the effect of biological wiring.
Its failure also does not prove that current observations are insufficient.
Reference checkpoints are labeled conventional and are ineligible for the
best-fly store; they never replace the neural fly or its runtime.

An additional single-attempt clearance diagnostic finds minimum whole-car road
clearance **1.063 m** in the protected driver, near route distance 5,201 m. A
slightly faster pedal variant reaches **0.055 m** before leaving the road near
4,821 m. Thus the protected trajectory has measurable space remaining; the
observed issue is how control responds after speed changes, rather than evidence
of an unavoidable geometric clearance limit. This diagnostic run's valid lap is
149.214 seconds; the canonical median above remains the recorded selection score.

## Evidence and continuation

All actors, datasets, measured reports, experiment runners and logs are under
`data/checkpoints/teacher-speed-distillation-2026-10-23/`, with byte-exact SHA-256
inventory. The unchanged protected weights, updated manifest and fastest failed
experimental source are kept separately. [Complete measurements](teacher-speed-distillation.json).

For another practice collection from the strongest faster source:

```powershell
uv run --no-sync python scripts/collect_racing_state_practice.py --checkpoint data/checkpoints/teacher-speed-distillation-2026-10-23/experimental-fast-source.pt --teacher-plan src/flydriver/assets/racing-teacher.npz --output artifacts/next-racing-practice.npz
```

Merge it with the archived third-round curriculum using
`collect_teacher_corrections.py`, then initialize an isolated trial from the same
experimental actor. The teacher plan hash must match. Larger budgets have not
yet established stable full-lap improvement; further rounds should continue to
measure driving and preserve the protected actor.

Runtime: Windows 26200, Python 3.11.9, CPU PyTorch 2.14.1, NumPy 2.4.6; sixteen
available logical CPUs, twelve optimization threads, eight one-thread driving
workers. These are single experimental measurements, not controlled throughput
speedups. The active install remains editable. **481 non-integration tests pass**,
one integration test is deselected, in **43.67 seconds**. Ruff lint/format and
whitespace checks pass. Matching the racing teacher and sub-90-second neural laps
remain outstanding.
