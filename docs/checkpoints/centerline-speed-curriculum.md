# Separate speed adaptation from racing-line adaptation

The session begins by reproducing the protected epoch-7,774 checkpoint exactly:
ten canonical starts complete at median **179.268688 seconds**, and twenty
additional starts (seed 20261211) complete at **179.268660 seconds**. Both use
the existing 600-second limit, sensor-only inference and ordered valid-lap rules.
The initial cumulative training ledger is **7,838**. GitHub's existing Windows
checks for `e39f0db` pass. The working tree is clean before creating
`feat/centerline-speed-curriculum`.

Track identity:
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
Graph identity:
`09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.
Initial checkpoint SHA-256:
`239f1df1a2f894ee02e841ec761dc26de23d89cc17a88812bba1a7f53d3f0225`.

## Hypothesis and initial measurements

The three preceding optimized-line fits all fail their canonical gate, despite
additional launch and incumbent-state examples. They change both the path and
the longitudinal targets. The next bounded experiment keeps the conservative
centerline teacher and increases only its offline maximum-speed target from
36 to **42 m/s**, with standing-start section coverage. This target is teacher
training data; no limiter or teacher is added to neural driving.

A fresh default-start baseline trajectory measures **3.970%** of decisions with
absolute pedal above 0.99 and **0.665%** with absolute steering above 0.99. Median
speed is **34.550 m/s**, peak **36.574 m/s**. In **57.810%** of decisions the car is
more than 3 m/s below the 42 m/s teacher's target for that state. On these same
observations the teacher/actor mean absolute differences are **0.0231 steering**
and **0.5902 pedal**. Encoder tanh activity exceeds absolute 0.99 for **46.738%**
of neuron/decision pairs. These are single-trajectory diagnostics, not a causal
proof that saturation or longitudinal imitation explains all pace limitations.

## A reliable 42 m/s stage

Collect two teacher laps and 128 perturbed sections with alternating standing
starts, seed 20261214. Both teacher laps complete in **167.773 seconds**, and all
128 sections survive. The accepted dataset has **67,744 samples / 130 episodes**;
no episode needs filtering. Collection takes **141.698 seconds** while baseline
tests run alongside it. These are teacher results, distinct from neural validation.

Initialize from the protected epoch 7,774. Fit 150 imitation epochs, seed 89,
learning rate 0.0001, batch size 512, steering loss weight 64 and full teacher
targets. Preserve the existing 128-unit readout and positive edge gains. The
whole-episode split supplies 56,044 training and 11,700 validation samples.

| Local epoch | Canonical completed laps | Median valid lap | Mean route distance when none complete |
|---|---:|---:|---:|
| 1 | 0/10 | unavailable | 1,581.859 m |
| 25 | 0/10 | unavailable | 836.224 m |
| 50 | 10/10 | 167.104 s | — |
| 75 | 10/10 | 166.347 s | — |
| 100 | 10/10 | 167.141 s | — |
| 125 | 10/10 | 167.563 s | — |
| 150 | 10/10 | **166.066 s** | — |

The twenty additional starts, seed 20261215, complete **20/20** for both parent
and selected candidate. Candidate median is **166.030738 seconds**. Both gates
pass, selecting global epoch **7,988** with canonical median **166.065916 seconds**,
a **7.36%** reduction from 179.268688 seconds. The global ledger also reaches
**7,988**. The additional starts participate in selection; this is not evidence
for arbitrary mid-lap disturbances or another circuit.

The fitting and canonical checks take **378.2 seconds**; total with the separate
gate and I/O is **472.454 seconds**. Runtime is Windows, Python 3.11.15, CPU PyTorch
2.14.1 and NumPy 2.4.6. Eight logical CPUs are available; six optimization threads
or six single-thread evaluation workers fit the default 75% CPU pool. This is one
trial, without a controlled training-throughput comparison.

Release checkpoint SHA-256:
`1e850f11a49848f0c3dcecb3ab0e256be3ab039db6165e214f1760c13660575a`.
The bundle and `data/checkpoints/centerline-lap-7988/` contain identical evaluated
weights and matching manifests. `data/checkpoints/centerline-42-session/` preserves
the initial actor, all seven checked actors, accepted and raw data, traces, logs,
source scripts and hash manifest. This bounded imitation fit is complete; it
does not save an optimizer for exact imitation resumption. A new fit can initialize
from its actor, and the separate earlier PPO optimizer snapshot remains available.

[Full trial and acceptance gate](centerline-42-trial.json),
[reproduced baseline](centerline-baseline.json), and
[pace audit](centerline-pace-audit.json).

Reproduce collection and the fit with fresh output paths:

```powershell
uv run --no-sync python -m flydriver collect-demos --target-speed-kmh 151.2 --laps 2 --sections 128 --standing-starts --seed 20261214 --output artifacts/centerline-42-raw.npz --report artifacts/centerline-42-collection.json
uv run --no-sync python scripts/filter_teacher_demonstrations.py --source artifacts/centerline-42-raw.npz --output artifacts/centerline-42.npz
uv run --no-sync python scripts/train_curriculum_trial.py --dataset artifacts/centerline-42.npz --output artifacts/centerline-42-repeat --epochs 150 --evaluation-interval 25 --learning-rate 0.0001 --initialize-from data/checkpoints/ppo-lap-7774/actor.pt --seed 89 --validation-seed 20261215 --evaluation-workers 6
```

The global offset and incumbent for a repeated trial reflect its current ledger;
the archived inputs and reports preserve this original measurement. The next
bounded experiment is the same centerline curriculum at 48 m/s. Matching the
**100.476-second racing teacher**, beating it and reaching sub-90-second neural
laps remain outstanding. No vehicle, observation, graph, road or lap rule changes
are used for this improvement.

Release checks: **442 non-integration tests pass**, one integration test is
deselected, Ruff lint/format and whitespace checks pass, and default headless fly
playback loads epoch 7,988. The active installation remains editable. Baseline
tests also pass before training. Exact experiment-source hashes match the archive.
