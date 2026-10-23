# Faster driving: 250 km/h cruise target

Historical checkpoint documentation. Current commands and measurements use only the
updated Shanghai circuit; see [current status](current-shanghai-only.md). Removed
executable artifacts and old-road result files remain available in prior Git branches.

Status: **complete**. The default `watch` model is now the faster learned controller.
Historical note: the later minimum-lap-time update changes the default track and model.
These measurements use the original schematic road; reproduce it with `--legacy-track` and
`src/flydriver/assets/imitation-250.pt`. They are not corrected-track results.
This extends imitation learning; resumable PPO in checkpoint 4 has not started.

## Result

| Controller | Valid laps / fixed starts | Median valid lap | Mean speed | Peak speed |
|---|---:|---:|---:|---:|
| Original checkpoint-3 model | 10/10 | 265.246 s | 73.83 km/h* | 90.76 km/h* |
| Faster teacher, cruise target 250 km/h | 10/10 | 137.374 s | 142.25 km/h | 250.00 km/h |
| Faster learned controller | **10/10** | **138.247 s** | **141.18 km/h** | **252.64 km/h** |

*Original-model speed statistics come from one additional valid baseline lap; its completion
and median timing come from the original ten-run checkpoint-3 report. Faster statistics use
ten runs. Speeds are sampled at the 30 Hz action rate, with mean speed integrated over time.

The learned model reduces median lap time by **47.88%**. Its ten lap times range from
138.164 to 138.330 s. It spends **14.38%** of run time within 245–255 km/h; tight corners
require lower speeds, so this is a 250 km/h cruise objective rather than constant lap speed.
The small peak overshoot is measured, not a hard 250 km/h limiter.

All eight existing 15-second sections pass, including the formerly slow gate-19 approach:
257.0 m reached there. Every full lap uses the original ordered gates, whole-car boundary
checks, fixed physics, and ordinary episode limit. These fixed Shanghai starts have been
used during development; they are regression evidence, not an unseen-track benchmark.

For comparison, forcing the teacher's target to 250 km/h through every corner leaves the
road after **823.15 m / 15.025 s**. The successful teacher instead plans corner speeds from
curvature and the existing tire/aero grip envelope, propagates braking requirements backwards
around the closed lap, and compensates road load on straights. The old 86.4 km/h teacher
remains available through the default collection settings.

## Learned controller

- Keep the same 256 FlyWire neurons, source graph identity, 7,305 directed edges, 20 sensor
  inputs, three propagation rounds, and two output commands. No direct track-geometry inputs
  or teacher actions reach the learned policy during evaluation or playback.
- Following PLAN.md's imitation fallback, learn positive edge-strength multipliers. Clamp
  their logarithms to [-2, 2], then renormalize incoming absolute magnitudes. Edge pattern,
  directions, and signs remain exactly those of the source graph. The source adjacency and
  biological assets remain unchanged; effective relative strengths are now learned.
- Use a 64-unit `tanh` action readout after fly propagation. Together with the encoder and
  edge gains, the model has **29,259 trainable parameters**. All paths from observations to
  actions still pass through the fly graph.
- Version-4 checkpoints identify the nonlinear readout and connectivity mode. Version-2
  fixed-strength and version-3 positive-gain checkpoints still load with strict tensor,
  graph, and observation-schema checks.
- Both applied commands are direct network outputs. Experimental steering-dependent throttle
  limits were not included in the final model. There is no runtime torque override, target
  speed clamp, teacher fallback, online weight update, or temporary training assistance.
- Vehicle dynamics, track geometry, sensing, and manual handling are unchanged. Training
  reset options now accept starting speeds up to 250 km/h.

The original fixed-strength model is retained at
`src/flydriver/assets/imitation-baseline.pt`. The active model is
`src/flydriver/assets/imitation.pt`; both are included in the package.

## Data and training

Early faster imitation models either left the road or stalled. Several dataset-aggregation
rounds added teacher labels at states visited by those imperfect policies, including standing
starts and full policy attempts. The final stage uses a frozen initializer and labeler so it
can be reproduced without rerunning the preceding development experiments.

The shipped `data/demonstrations/fast-250.npz` contains **48,347 examples across 43 episodes**:
three successful teacher laps, 32 section rollouts, and eight independent policy attempts.
Half the section starts alternate standing starts; moving starts use a fraction of the
teacher's local speed target. All action targets are computed by the teacher before advancing
the simulation. Four sections and all eight policy attempts fail; their trajectories remain
in the dataset as labelled correction examples, with failures recorded in its provenance.

Final fine-tuning starts from `data/checkpoints/fast-initializer.pt` and uses seed 7,
250 planned epochs, batch size 512, Adam at 0.001 with cosine decay to 0.0001, gradient norm
limit 5, steering/pedal MSE weights 16:1, and one PyTorch thread. The split holds out eight
whole episodes: **38,696 training / 9,651 validation examples**. Standardization uses training
examples only and is folded into the saved encoder. The initializer has learned from earlier
Shanghai datasets; the final-stage holdout is not a claim of entirely unseen driving data.

Epoch **242** has the lowest final-stage validation weighted MSE, **0.03449751**, and is the
released model. Its independent ten-run driving evaluation passes without learning or teacher
intervention. A provisional epoch-207 model also completed ten laps; the release retains the
final stage's validation-based selection, rather than choosing that slightly faster preview
from driving results.

Final collection took 180.35 wall seconds; final fine-tuning took 371.81 s. Those timings
exclude preceding collection/training rounds and include overlapping development workloads.
Environment: Windows build 26300, Python 3.11.15, CPU PyTorch 2.14.1, NumPy 2.4.6, eight visible
logical processors, one PyTorch thread. They are not isolated throughput or FPS benchmarks.

## Run and reproduce

```powershell
uv sync --locked --no-editable
uv run --no-sync python -m flydriver watch
uv run --no-sync python -m flydriver evaluate --report artifacts/fast-evaluation.json
uv run --no-sync python -m flydriver evaluate --teacher --target-speed-kmh 250 --report artifacts/fast-teacher.json
uv run --no-sync python -m flydriver train --data data/demonstrations/fast-250.npz --initialize-from data/checkpoints/fast-initializer.pt --epochs 250 --learning-rate 0.001 --output artifacts/fast.pt
```

To regenerate the final labelled dataset:

```powershell
uv run --no-sync python -m flydriver collect-demos --target-speed-kmh 250 --sections 32 --standing-starts --policy-laps 8 --rollout-checkpoint data/checkpoints/fast-labeler.pt --policy-probability 1 --output artifacts/fast-demos.npz
```

The frozen initializer and labeler identify their earlier training data by hash; their saved
weights are provided so reproducing this final stage does not depend on those earlier files.
Numerical reproducibility assumes the same dependency versions and CPU arithmetic.

Validation: **188 tests pass**, one full-source integration test deselected; Ruff lint and
formatting pass. Tests cover learned-edge sign/pattern preservation, incoming normalization,
gradients through nonlinear readouts, old checkpoint compatibility, finite high-speed starts,
teacher separation, and a bundled-model lap exceeding 245 km/h. Source/wheel builds and
installed playback/evaluation are checked separately.

Evidence: [full laps](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/faster-driving-evaluation.json), [sections](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/faster-driving-sections.json),
[teacher](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/faster-driving-teacher.json), [constant-speed failure](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/faster-driving-constant-250.json),
[baseline speed](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/faster-driving-baseline-speed.json), [dataset](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/faster-driving-demonstrations.json),
[training](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/faster-driving-training.json), and [verification](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/faster-driving-verification.json).
