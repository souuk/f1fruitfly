# F1 Fruit Fly

A Python driving simulation that connects real fruit-fly brain wiring to artificial car
sensors and controls on a simplified Shanghai circuit. Drive manually, watch the racing
teacher, or select the bundled imitation-trained fly. The teacher searches for faster valid
laps using racing lines and grip-aware corner speeds, with straight speed determined by power and drag.
The Shanghai road uses GPS-based centerline data and varying widths. A separate resumable
PPO trainer supports further reinforcement-learning experiments.

All driving modes use the updated TUM Shanghai circuit. `watch` shows the racing teacher,
with an explicit teacher label and inactive fly panel. `watch --fly` runs the best saved
corrected-track controller with real neural activity. The bundled conservative fly completes
validated full laps; see [driving results and limits](docs/checkpoints/faster-neural-laps-36mps.md).
Historical circuit models and playback options have been removed.

## Run it

Install Python 3.11 and [uv](https://docs.astral.sh/uv/), then open a terminal in this folder:

```powershell
uv sync --locked
uv run --no-sync python -m flydriver play
uv run --no-sync python -m flydriver teacher
uv run --no-sync python -m flydriver train
uv run --no-sync python -m flydriver fly
```

Dependencies use CPU PyTorch wheels. The extracted fly graph ships with the package, so driving
and controller diagnostics need no data download after installation.
`play` lets you drive. `teacher` runs the optimized teacher live on corrected Shanghai;
its fly panel is inactive. `fly` loads the best saved updated-Shanghai checkpoint with actual
neuron activity and direct action outputs. It is a fresh live attempt, not a recorded best
lap. R resets the attempt, P pauses, V toggles rays, and Esc quits.

The circuit map sits at lower left; both track views use F1's Shanghai orientation.
Beside it, a live 3D map shows the controller's 256 neurons at actual FlyWire positions.
Blue/pink encode signed activity; changing activity produces rings. Gray reference somata
provide anatomical context. Drag to orbit, scroll over the brain to zoom, click a neuron
or heatmap cell to inspect it, and press B to reset the brain view. The inspector shows its
cell label, predicted transmitter, weighted sensor input, and steering/pedal readout terms.
These terms describe the controller's computation; other neurons and the displayed baseline
also contribute to the final command. The sidebar adds active-neuron count, activity-change
RMS, and saturation. This visualizes the selected controller subset; reference cells have
no simulated activity and straight links illustrate connectivity rather than neuron morphology.

`train` opens no window. By default it fine-tunes the best saved fly on the frozen corrected-track
curriculum and prints training/validation loss and checkpoint selection. Run it from this project
folder. New candidates are compared with the existing best over the same ten fixed starts.
An improvement becomes the default for the next `fly` launch immediately; later regressions
keep the earlier winner. Stop with Ctrl+C to retain the best checkpoint already saved.

Training sessions share a cumulative global epoch counter stored with the best fly.
Starting another training run keeps that counter even if its best weights came from an earlier
epoch. Each imitation invocation starts a fresh optimizer and learning-rate schedule.

`artifacts/imitation.pt` holds this run's selected output. The persistent winner, evaluation
and epoch counter live in `artifacts/best-fly.json` and `artifacts/best-fly/`; keep those files
between sessions. An open viewer keeps its loaded weights; relaunch `fly` to load a newly
saved winner. The terminal identifies the checkpoint's global epoch when playback starts.

`watch` remains compatible and shows the teacher by default; `watch --fly` selects the fly.
Use `teacher --teacher-plan path/to/plan.npz` for a custom teacher, or
`fly --checkpoint path/to/model.pt` for a particular neural model.

Evaluate or continue experimental training locally:

```powershell
uv run --no-sync python -m flydriver evaluate --report artifacts/evaluation.json
uv run --no-sync python -m flydriver evaluate --sections --report artifacts/sections.json
uv run --no-sync python -m flydriver evaluate --teacher --report artifacts/teacher.json
uv run --no-sync python -m flydriver train --epochs 500 --evaluation-interval 25 --cpu-percent 75
uv run --no-sync python -m flydriver fly
```

The repository includes demonstrations, an accepted racing teacher, and a frozen initializer.
Further training is experimental. The bundled default provides a conservative full-lap
baseline; new candidates must improve its measured driving score before replacing it.
Training uses batch size 512, seed 7, and a default budget of 75% of available logical CPU
threads. On a 16-thread CPU this selects 12 training threads. `--cpu-percent 50` leaves a larger
share available for other work; `--threads 1` restores the original single-thread setting.
The budget controls the training thread pool, rather than enforcing a constant CPU-use quota
or reserving RAM/GPU memory. Actual CPU use depends on the workload. Each driving worker
uses one inference thread; optimization restores its pool afterward. Those checks remain
part of elapsed training time.
Use `--evaluation-workers 4` to run independent neural starts in parallel within that pool;
each worker uses one inference thread. The default is one worker. Standalone learned
evaluation uses `--workers 4`; see [parallel checks](docs/checkpoints/parallel-driving-checks.md).
Thread counts are recorded in training reports and saved candidate metadata. Different thread
counts can produce slightly different floating-point reductions and learned weights.

For gentle teacher fine-tuning, `--teacher-mix 0.2` trains toward action targets consisting
of 80% frozen starting-fly outputs and 20% teacher labels. The reference stays fixed for
that invocation; it does not follow the model as it trains. This is a training target,
not a guarantee that every learned action changes by only 20%. Combine it with a lower
learning rate, for example `--learning-rate 0.00001`. Default training still uses full
teacher targets (`--teacher-mix 1`). Mixtures below 1 need saved starting weights:
the default curriculum automatically initializes from the best fly; an explicit `--data`
also needs `--initialize-from`. Held-out loss always measures the original teacher labels,
and best-checkpoint selection still requires an actual unassisted driving improvement.
The teacher is never called during `fly` or learned evaluation.

Checkpoint 4 adds a separate headless PPO trainer that learns from on-track progress:

For development, keep the project installed editably (`uv pip install --editable . --no-deps`).
This lets `uv run --no-sync` use the current checkout after updates or branch changes.

```powershell
uv run --no-sync python -m flydriver train-ppo --timesteps 100000 --output artifacts/ppo
uv run --no-sync python -m flydriver train-ppo --resume artifacts/ppo/latest.json --timesteps 100000
```

It starts from the best saved fly, with four environment processes and one CPU thread per
worker. Optimization uses the requested CPU budget (`--cpu-percent 75` by default).
The default curriculum uses short circuit sections with temporary speed regulation.
For an already reliable full-lap driver, `--initial-stage 3` starts directly on
unassisted full laps; the default remains stage 0 for initial learning. Resuming
restores the saved stage and configuration. At the final stage, the canonical
full-lap check also measures curriculum completion; earlier stages retain their
separate section/recovery checks.
`--curriculum recovery` selects experimental practice mixing sections with slightly
perturbed, real-speed states collected from the best fly's strongest attempt. Recovery
attempts use the actor's pedal without assistance; section braking assistance fades to zero
over `--assistance-steps 20000` decisions. `--clearance-weight 2` enables
an experimental training penalty within 0.75 m of the full car footprint's road-edge margin;
the default weight is zero. Recovery mode also supports `--anchor-weight 10` to penalize
departures from the starting best's recorded decisions during optimization. Full-lap evaluation
always uses the unassisted fly. Only a driving improvement
replaces the persistent best used by `fly`; training reward alone cannot promote a model.
PPO's decision count and optimization passes are reported separately from imitation epochs.

Ctrl+C saves weights, optimizer, curriculum, environment states and random state. Keep the
entire session directory: `latest.json` points to complete snapshots under `snapshots/`.
Recovery snapshots include the source states and their checksum; they remain portable
even if a later model becomes best. Older sessions resume their original section settings.
Resume restores its saved settings, so pass additional timesteps and optionally a CPU budget;
use a new output directory to start a different configuration. A partial rollout at interruption
is discarded before collecting fresh experience. Snapshot `actor.pt` files work with
`fly --checkpoint`; resuming training requires the full session. This milestone is in progress;
the first PPO trial is not a validated full-lap driver. See
[Checkpoint 4 results and training details](docs/checkpoints/checkpoint-4.md).

For a bounded refinement of the current best's neural output biases, with the usual
driving comparison plus an additional perturbed-start acceptance check:

```powershell
uv run --no-sync python scripts/refine_policy_bias.py --output artifacts/bias-refinement-new --workers 4
```

This tests twenty small candidates from the same starting model, preserves all other
neural weights, and only promotes an improvement passing both checks. Choose a new
output directory each time. Refinement rounds, candidate counts and PPO optimizer
passes are distinct workloads; see [refinement measurements](docs/checkpoints/policy-refinement.md).

Best-checkpoint selection ranks
completed-lap fraction first, then faster median valid lap time; when no lap completes,
it ranks mean route distance. Ties keep the incumbent. Held-out prediction loss is reported
separately. Candidates are checked at epoch 1, the evaluation interval, and the final epoch.
`--output` can choose an experiment file without changing where the persistent winner is stored.
Even `--no-driving-selection` only changes the experiment output's loss-based selection;
the default fly still requires measured driving improvement. `--initialize-from` overrides
the starting weights; explicit `--data` starts from scratch unless an initializer is provided.
Initializers, demonstrations, evaluation and playback must match the updated
Shanghai geometry; cross-track transfer is unavailable.
`--mirror-augmentation` adds physically reflected training observations/actions while keeping
held-out episodes separate. It changes training data only.

Continue teacher experiments or collect fresh demonstrations:

```powershell
uv run --no-sync python -m flydriver optimize-teacher --resume src/flydriver/assets/racing-teacher.npz --output artifacts/racing-teacher.npz --trials 32
uv run --no-sync python -m flydriver optimize-teacher --resume src/flydriver/assets/racing-teacher.npz --output artifacts/visible-teacher.npz --visibility-distance 100 --trials 32
uv run --no-sync python -m flydriver collect-demos --teacher-plan artifacts/racing-teacher.npz --sections 64 --standing-starts --output artifacts/demonstrations.npz
```

Search saves each faster valid teacher and records failed experiments. Use `--trials 0` to
continue until Ctrl+C, or `--resume` to begin from an accepted plan. Training freezes that
plan and records its hash. Add `--rollout-checkpoint`, `--policy-probability`, and `--policy-laps`
to label states visited by an imperfect fly. Teacher access ends when collection finishes.
This is imitation learning; resumable PPO is a later checkpoint.

To benchmark CPU thread counts on your machine without publishing new weights:

```powershell
uv run --no-sync python scripts/benchmark_training.py --threads 1 12 --report artifacts/cpu-thread-benchmark.json
```

See the [CPU training measurements](docs/checkpoints/cpu-training-budget.md) for the measured
speedup, workload and limits of this benchmark.

Full-lap evaluation uses ten fixed starts with small position and heading variations. Section
evaluation uses eight fixed 15-second approaches and reports survival separately from reaching
75 m. Completion, distance, valid lap times, and failure reasons are recorded even when driving
fails. Driving reports include the updated track identity and the best valid completed-lap
time, which is null when no lap completes. See the [best-fly playback update](docs/checkpoints/best-fly-playback.md)
for provenance, training details, results, and the limits of real-F1 comparisons.

| Key | Action |
|---|---|
| W / Up | Accelerate |
| S / Down / Space | Brake |
| A / Left, D / Right | Steer left/right relative to the car |
| R | Reset |
| V | Toggle sensor rays |
| P | Pause/resume |
| Esc | Quit |

Keyboard controls progressively build steering and braking, ease braking during turns, and
trail brake pressure off before restoring throttle. Add `--raw-inputs` for immediate inputs.
Losing window focus pauses the simulation and releases the controls.

Cross the start line forward to start timing, pass all 32 gates in order, and cross it again
to finish. Leaving the road, skipping a gate, or crossing one backwards ends the attempt.
Press R to restart; the best lap remains available for the current session.

To see real neural activity while you drive:

```powershell
uv run --no-sync python -m flydriver play --probe
```

The probe observes the car's sensors through an **untrained** controller. Its outputs appear
in the viewer but never control the car. Without `--probe`, neural activity and training
metrics stay at zero and are labeled inactive.

Other useful commands:

```powershell
uv run --no-sync python -m flydriver --help
uv run --no-sync python -m flydriver graph-info
uv run --no-sync python -m flydriver check-controller
uv run --no-sync python -m flydriver benchmark --report artifacts/controller-benchmark.json
uv run --no-sync python -m flydriver play --headless --frames 3 --screenshot artifacts/manual.png
```

The default window is 1440 × 900. Use `--width` and `--height` to change it; the minimum is
1000 × 700. From PowerShell, `.\.venv\Scripts\python.exe` can also replace
`uv run --no-sync python`.

## Architecture

```text
Keyboard / input assistance ──> DrivingEnv ──> vehicle + track + lap rules
                                    │
                              20 sensor values
                                    │
                           trained FlyController ──> driving actions
                                    │
                          measured activity snapshot
                                    │
                                  viewer
```

`DrivingEnv` exposes a Gymnasium `reset`/`step` interface with 20 normalized observations and
two continuous actions. Vehicle physics run at 120 Hz; each 30 Hz action advances four
physics steps. Rendering independently targets 60 FPS and never advances the simulation.
The scripted teacher uses geometry to collect training targets; the learned driver receives
only observations. Evaluation and playback never call the teacher.

| Module in `src/flydriver/` | Responsibility |
|---|---|
| `sources.py`, `prepare.py`, `graph.py` | Verify source data, extract neurons, and load the signed graph |
| `sensing.py`, `controller.py` | Define the observation schema and neural controller |
| `track.py`, `vehicle.py`, `laps.py` | Road geometry, car dynamics, and ordered lap validation |
| `environment.py` | Combine physics and sensors behind the Gymnasium interface |
| `manual_inputs.py`, `probe.py` | Shape keyboard inputs and optionally observe neural responses |
| `teacher.py`, `racing.py`, `learning.py` | Search racing teachers, collect demonstrations, imitate actions, and evaluate |
| `telemetry.py`, `viewer.py` | Validate activity snapshots and draw the car and live graphs |
| `cli.py`, `diagnostics.py` | Launch the app and measure controller correctness and throughput |

Shanghai uses the attributed TUM GPS/satellite dataset, calibrated to 5,451 m, with asymmetric
widths totaling about 10–18 m. Raw source data, provenance, and licenses ship with the package.
The 2D car uses published AMR24 dimensions alongside estimated power, drag, and grip;
[vehicle modeling notes](docs/vehicle-reference.md) distinguish sources from assumptions.
Lap times describe this simulation.

## How the fly controller works

The bundled network contains **256 actual FlyWire neurons, 7,305 directed connections, and
251,332 underlying synapses**. Extraction uses the pinned version-783 files distributed by
[Shiu's brain-model repository](https://github.com/philshiu/Drosophila_brain_model).
Starting from the neuron with the greatest total absolute incident weight, it expands along
the strongest frontier edge, breaking ties with the smallest exact neuron ID. All directed
connections within the selected population retain their source strengths and modeled signs.
See [attribution and biological modeling notes](THIRD_PARTY_NOTICES.md).

Each driving decision follows the same path:

1. **Sense:** 17 road-edge rays span the forward semicircle at 11.25° intervals, up to 180 m.
   Forward speed, lateral speed, and yaw rate bring the input to 20 normalized values.
2. **Encode:** a trainable linear layer maps those 20 inputs to 256 activities, bounded by `tanh`.
3. **Propagate:** activity passes through the fly graph three times, applying `tanh`
   after each round. The matrix uses `A[postsynaptic, presynaptic]`; each row is divided by
   its total absolute incoming strength. The faster model learns positive strength multipliers
   on existing edges, then renormalizes incoming magnitudes. Neurons, edge pattern, directions,
   and signs remain unchanged.
4. **Read out:** the racing model's trainable 128-unit nonlinear readout and `tanh` produce steering and a signed pedal command
   in `[-1, 1]`. Positive pedal values mean throttle; negative values mean braking.

There are 45,835 trainable parameters in the racing model, including 7,305 edge gains.
Neural state resets for every
observation: the three propagation rounds do not retain memory across driving decisions.
Version-2 checkpoints retain fixed wiring and a linear readout; version 3 adds positive edge
gains, and version 4 records the optional nonlinear readout. All record the graph identity and
17-ray sensor schema and reject incompatible graphs or older 12-input checkpoints.

Imitation training holds out whole demonstration
episodes, standardizes inputs using training episodes alone, and folds that transformation
into the saved encoder. Runtime still takes the same 20 normalized sensor values. Positive
edge gains are bounded before incoming normalization; no edge can change sign or appear where
the source graph has none. The checkpoint records
training settings, dataset hash, and track identity; playback rejects a different track.

The probe and learned-driver modes display measured neuron traces, activity across all 256
neurons, propagation RMS, and readout values. The probe remains untrained and never drives.
The experimental fly is evaluated on this circuit, not on unseen tracks or arbitrary starts.
This is a simplified connectivity-based controller,
not a whole-brain simulation or a model of how a biological fly would drive.

To reproduce the graph rather than use the bundled copy:

```powershell
uv sync --locked --no-editable --extra data
uv run --no-sync python -m flydriver prepare-data
uv run --no-sync python -m flydriver graph-info --graph data/processed/flywire783-256.npz
```

Preparation downloads about 104 MB of pinned public files into `data/raw/`, verifies their sizes
and Git blob hashes, and records SHA-256 hashes and extraction provenance. Add `--offline` to
require a verified existing cache, or `--neurons 128` to extract a smaller graph.
