# F1 Fruit Fly

A Python driving simulation that connects real fruit-fly brain wiring to artificial car
sensors and controls on a simplified Shanghai circuit. Drive manually or watch the bundled
imitation-trained fly controller. The faster model targets 250 km/h on suitable sections and
brakes for corners. It completed ten of ten fixed evaluation laps with a median time of
138.25 simulated seconds, averaging 141.18 km/h and reaching 252.64 km/h. Reinforcement
learning comes next.

## Run it

Install Python 3.11 and [uv](https://docs.astral.sh/uv/), then open a terminal in this folder:

```powershell
uv sync --locked --no-editable
uv run --no-sync python -m flydriver play
uv run --no-sync python -m flydriver watch
```

Dependencies use CPU PyTorch wheels. The extracted fly graph ships with the package, so driving
and controller diagnostics need no data download after installation.
The trained controller also ships in the package. `watch` uses its sensor observations alone;
R resets the attempt, P pauses, V toggles rays, and Esc quits. Its neural panel shows actual
policy activity and action outputs; training metrics remain zero during playback.

Evaluate or train locally:

```powershell
uv run --no-sync python -m flydriver evaluate --report artifacts/evaluation.json
uv run --no-sync python -m flydriver evaluate --sections --report artifacts/sections.json
uv run --no-sync python -m flydriver evaluate --teacher --report artifacts/teacher.json
uv run --no-sync python -m flydriver train --data data/demonstrations/fast-250.npz --initialize-from data/checkpoints/fast-initializer.pt --epochs 250 --learning-rate 0.001 --output artifacts/imitation.pt
uv run --no-sync python -m flydriver watch --checkpoint artifacts/imitation.pt
```

The repository includes the faster demonstrations and frozen training initializer. The command
above reproduces the final fine-tuning stage. Training uses batch size 512, seed 7, and one CPU
thread, saving the checkpoint with the best held-out episode loss and a JSON training report.
The original slower model remains at `src/flydriver/assets/imitation-baseline.pt`.

To regenerate the faster dataset:

```powershell
uv run --no-sync python -m flydriver collect-demos --target-speed-kmh 250 --sections 32 --standing-starts --policy-laps 8 --rollout-checkpoint data/checkpoints/fast-labeler.pt --policy-probability 1 --output artifacts/demonstrations.npz
```

Three full laps use the teacher. Section and policy attempts use the frozen labeler to visit
imperfect driving states; their action targets always come from the teacher. Teacher access
ends when collection finishes. The original conservative dataset remains under
`data/demonstrations/checkpoint-3.npz`; `collect-demos` without speed options retains that
teacher's 86.4 km/h cap. Training from scratch defaults to the original linear readout;
`--learn-edge-gains` and `--readout-hidden 64` enable the faster model's additional capacity.
This command performs imitation learning; resumable PPO training is a later checkpoint.

Full-lap evaluation uses ten fixed starts with small position and heading variations. Section
evaluation uses eight fixed 15-second approaches and reports survival separately from reaching
75 m. Completion, distance, valid lap times, and failure reasons are recorded even when driving
fails. See the [faster-driving measurements](docs/checkpoints/faster-driving.md) for limits and
provenance, including why constant 250 km/h through the tight corners fails.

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
| `teacher.py`, `learning.py` | Collect teacher demonstrations, imitate actions, and evaluate independently |
| `telemetry.py`, `viewer.py` | Validate activity snapshots and draw the car and live graphs |
| `cli.py`, `diagnostics.py` | Launch the app and measure controller correctness and throughput |

Shanghai is a smooth trace with a nominal 5,451 m length and a simplified 26 m road width.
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
   and signs remain unchanged; the original model keeps strengths fixed.
4. **Read out:** the faster model's trainable 64-unit nonlinear readout and `tanh` produce steering and a signed pedal command
   in `[-1, 1]`. Positive pedal values mean throttle; negative values mean braking.

There are 29,259 trainable parameters in the faster model, including 7,305 edge gains. The
original linear model has 5,890. Neural state resets for every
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
The trained baseline is evaluated on this circuit, not on unseen tracks or arbitrary starts.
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
