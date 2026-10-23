# Checkpoint 3: teacher and imitation baseline

Historical checkpoint documentation. Current commands and measurements use only the
updated Shanghai circuit; see [current status](current-shanghai-only.md). Removed
executable artifacts and old-road result files remain available in prior Git branches.

Status: **complete** (2026-10-22). Checkpoint 4 has not started.

This is the original baseline report. Its model is now retained as
`src/flydriver/assets/imitation-baseline.pt`; the default viewer uses the later
[faster learned controller](faster-driving.md).

The scripted teacher completes ten of ten fixed full-lap starts. The sensor-only fly
controller also completes ten of ten, with a median valid lap time of **265.246 simulated
seconds**. This establishes the initial checkpoint for later PPO comparisons, rather than
claiming generalization to other tracks or arbitrary recovery states.

## Scope and implementation

- `TeacherDriver` follows the centerline with pure pursuit and a curvature-based target
  speed between 7 and 24 m/s. This uses the existing physical feasibility fixture's settings.
  Only the teacher accesses track geometry for actions. Neither learned evaluation nor
  playback calls the teacher; the policy accepts only the 20 sensor values.
- Dataset collection records the observation **before** its teacher action. It includes
  three complete laps and 64 perturbed 15-second sections, cycling through all 32 gates.
  Lateral offsets range within ±4 m, heading errors within ±0.15 rad, and starting speeds
  within 7–24 m/s. Full-lap starts use smaller position and heading perturbations.
- Demonstrations contain **52,401** observation/action pairs in 67 episodes. Three full
  lap times are 270.346, 270.345, and 270.346 s. Two short starts at gate 20 run off track;
  their partial trajectories are retained and explicitly identified in the dataset metadata.
  The remaining 62 short starts stay valid. Complete-lap collection fails if any required
  lap does not finish.
- The deterministic seed-7 split holds out 13 complete episodes: **31,153 training** and
  **21,248 validation** samples. Two full laps are held out. Adjacent observations from one
  episode never cross the split, although both partitions describe the same circuit.
- Behavior cloning uses Adam, 200 epochs, batch size 512, initial learning rate 0.003,
  cosine decay to 0.0003, gradient norm limit 5, and steering/pedal squared-error weights
  16:1. Selection uses held-out weighted loss, not driving evaluation results.
- Normalize inputs using training-episode mean and standard deviation, with a 0.02 scale
  floor. Fold that affine transformation into the saved encoder. The deployed model has
  the same two linear layers, three graph rounds, and 20-input sensor contract.
- All **7,305 graph connections remain fixed**: no learned edge multipliers, bypass, new
  connections, or changes to direction, sign, graph identity, vehicle physics, or sensors.
- Checkpoints contain training settings, dataset hash, selected epoch, and track identity
  alongside existing architecture and graph metadata. Incompatible driving tracks are
  rejected. Checkpoint writes replace the previous file only after serialization completes.
- `watch` applies actual policy outputs and supplies measured neural activity to the existing
  viewer. Reset, pause, sensor visibility, resizing, and headless captures remain available.
  Keyboard driving inputs do not control the vehicle in this mode. Playback is not training.

## Measurements

| Driver | Valid full laps | Mean distance reached | Median valid lap | Valid lap range |
|---|---:|---:|---:|---:|
| Teacher | 10/10 | 5,451 m | 270.342 s | See teacher JSON |
| Initial unscaled imitation, 100 epochs | 0/10 | 963.606 m | None | None |
| Final scaled imitation, 200 epochs | **10/10** | **5,451 m** | **265.246 s** | 265.215–265.379 s |

Full-lap runs use one default start and nine fixed lateral/heading perturbations, RNG seed
20261022, with the ordinary 600-second episode limit. The policy has no teacher intervention,
speed cap, manual-input assistance, or geometry inputs. Every completion passes all 32
ordered gates and the existing whole-car collision checks. The faster imitation lap is
simulator behavior, not evidence of faster driving on a real F1 circuit.

Eight independent 15-second sections begin before gates 0, 4, 8, 12, 16, 19, 24, and 28 at
7 m/s. Teacher and learned model both survive **8/8**. Require at least 75 m of forward
route progress as well as survival to count a section pass: teacher passes **8/8**, learned
model **7/8**. The gate-19 reset reaches only **53.95 m**; the other learned runs reach
169.57–337.14 m. This remains a useful recovery-start limitation for checkpoint 4 even
though the complete-lap trajectories succeed.

The original section grid reset directly at gate 20. Both teacher and learner failed there
at 14 m/s; the teacher also failed at 7 m/s. Entering from gate 19 supplies a feasible approach
and still exercises the hairpin. This refinement was checked on the teacher before final
model evaluation. Arbitrary centerline resets do not necessarily reproduce the feasible
approach state from a continuous lap.

The first imitation run retained fixed wiring but had weak closed-loop performance. Inspection
found low ray saturation (2.96%), pedal saturation in 6.67% of targets, and broad route coverage.
The second run improves input conditioning and steering fit without changing the graph.
Its selected epoch is 200; validation steering MSE is **0.00022382**, pedal MSE **0.04112877**,
and weighted MSE **0.02235493**. Losses across the two runs use different weights and should
not be compared directly. Loss improvement alone was not used as driving acceptance.

## Runtime and validation

Measured with Python 3.11.15, CPU PyTorch 2.14.1, NumPy 2.4.6, and Windows build 26300.
The runtime exposed eight logical processors; training and inference used one PyTorch thread.
Collection took 154.23 wall seconds; the 100-epoch first run took 137.34 s and the final
200-epoch run 248.46 s. Final ten-lap learned evaluation took 177.10 s. Some workloads overlapped;
these are reproducibility measurements, not isolated speedup or live-FPS benchmarks.

- **171 tests pass** (170 regression checks plus the bundled-policy full-lap test), one source-data integration test deselected because full upstream raw
  data is not cached in this workspace. Ruff lint, formatting, and `git diff --check` pass.
- New checks cover deterministic training, held-out episodes, unchanged graph tensors,
  malformed demonstrations, finite/bounded starts, rotated full-lap gate ordering, a stopped
  car failing the section progress threshold, and learned evaluation never calling the teacher.
- Source archive and wheel build successfully. A clean locked regular installation loads
  the bundled checkpoint, performs controller diagnostics and section evaluation, and renders
  a 120-frame offscreen learned-policy run. The capture displays actual policy telemetry.
- The pretrained model and dataset identities are checked against the saved training and
  evaluation reports. Detailed package/identity checks are in the verification JSON.

## Reproduction and artifacts

```powershell
uv sync --locked --no-editable --extra dev
uv run --no-sync python -m flydriver watch
uv run --no-sync python -m flydriver evaluate --report artifacts/evaluation.json
uv run --no-sync python -m flydriver evaluate --teacher --report artifacts/teacher.json
uv run --no-sync python -m flydriver evaluate --sections --report artifacts/sections.json
uv run --no-sync python -m flydriver train --data data/demonstrations/checkpoint-3.npz --output artifacts/imitation.pt
uv run --no-sync python -m flydriver collect-demos --output artifacts/demonstrations.npz
```

The repository includes `data/demonstrations/checkpoint-3.npz`; the installed wheel includes
`flydriver/assets/imitation.pt`. The demonstration archive contains scalar JSON provenance,
float32 observations/actions, and integer episode IDs, with pickle loading disabled.

Machine-readable evidence in this directory:

- [Demonstration provenance](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/checkpoint-3-demonstrations.json)
- [Selected training run](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/checkpoint-3-training.json)
- [Full-lap evaluation](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/checkpoint-3-evaluation.json) and [section evaluation](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/checkpoint-3-sections.json)
- [Teacher full laps](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/checkpoint-3-teacher.json) and [teacher sections](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/checkpoint-3-teacher-sections.json)
- [Initial unscaled training](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/checkpoint-3-unscaled-training.json) and [failed full-lap baseline](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/checkpoint-3-unscaled-evaluation.json)
- [Verification](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/checkpoint-3-verification.json)

Checkpoint 4 can initialize its actor from this controller. Focus early RL work on recovery
starts, the slow gate-19 section, and stop/resume behavior; compare future models against these
same full-lap starts before selecting by lap time. Resumable PPO, replay recording, and release
reliability testing remain later checkpoints.
