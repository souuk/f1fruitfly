# F1 Fruit Fly

A simplified controller based on real fruit-fly brain connectivity, built toward learning to
drive a recognizable Shanghai circuit through assisted reinforcement learning.

The project follows [PLAN.md](PLAN.md). **Checkpoints 1 and 2 are complete:** real-data extraction,
a neural controller, and a keyboard-drivable Shanghai simulation. The current driving mode is
manual; teacher demonstrations and reinforcement-learning training come later.

## Development setup

Install Python 3.11 and [uv](https://docs.astral.sh/uv/), then run:

```powershell
uv sync --locked --extra data --extra dev
uv run python -m flydriver --help
```

The lockfile uses CPU PyTorch wheels. No GPU or cloud account is required.

## Drive Shanghai

```powershell
uv run --no-sync python -m flydriver play
```

From the project directory, the existing Windows environment can also launch directly:

```powershell
.\.venv\Scripts\python.exe -m flydriver play
```

| Key | Action |
|---|---|
| W / Up | Accelerate |
| S / Down / Space | Brake |
| A / Left, D / Right | Steer left/right relative to the car |
| R | Reset the attempt |
| V | Toggle sensor rays |
| P | Pause/resume |
| Esc | Quit |

Keyboard driving uses progressive steering and brake pressure. Holding brake while turning
automatically eases the brake to leave tire grip for the corner; straight-line braking can still
reach full strength. Releasing the brake trails pressure to zero before throttle returns. Tap
steering or brake for smaller inputs. Acceleration, braking, power, drag, and grip limits still
come from the calibrated physical car; this assistance shapes only manual keyboard commands.

For immediate keyboard inputs without assistance, run:

```powershell
.\.venv\Scripts\python.exe -m flydriver play --raw-inputs
```

The follow camera and full-circuit overview sit on the left; live information sits on the right,
following the supplied reference. Start behind the checkered line. Crossing it forward starts the
lap timer. Complete all 32 ordered gates and cross the line again to finish. Going off road,
crossing a gate backwards, or skipping a gate ends the attempt; press R to restart. Losing
window focus pauses and releases the controls. Best lap time persists for the current session.

The smooth circuit is a recognizable trace of the user's diagram, with a nominal 5,451 m length
and simplified 26 m road width. Vehicle handling and lap times are specific to this simulation.
Physics runs at 120 Hz, actions at 30 Hz, and rendering independently targets 60 FPS.

The car now uses the AMR24's published mass, width, and maximum wheelbase, with estimated
power, drag, speed-dependent grip, and combined braking/cornering forces calibrated to public
F1 performance envelopes. See the [vehicle reference](docs/vehicle-reference.md) for sources,
assumptions, and limitations. It remains a simplified 2D model.

The display follows the user's sketch at the existing GUI scale, using the portfolio's white/gray
surfaces, blue telemetry, blossom-pink car, and Segoe UI regular/semibold type. Keybinds sit under
the racing scene; total and remaining distance sit under the map. The lower-right panel contains
all 256 neurons and their activity history. **In manual mode, all neural and training values are
zero and labeled inactive.** The panel accepts real controller/training snapshots, but the training
and trained-driving commands remain future checkpoints. Driving telemetry is compact so the fly
has room for six continuous neuron traces, three propagation-RMS traces, a map of all 256 neurons,
and measured network/readout statistics. Auto-scales are labeled and preserve the actual values.

To watch real neural activity while driving manually, enable the optional untrained sensor probe:

```powershell
.\.venv\Scripts\python.exe -m flydriver play --probe
```

The probe reads real sensor observations. Its outputs are displayed and never drive the car;
it performs no training. Ordinary manual mode keeps the inactive zero panel.

![Live untrained sensor probe with continuous activity](docs/checkpoints/continuous-fly-telemetry.png)

For an offscreen smoke test or reproducible still image:

```powershell
uv run --no-sync python -m flydriver play --headless --frames 3 --screenshot artifacts/manual.png
```

`--width` and `--height` configure the window (default 1440 × 900; minimum 1000 × 700).
See [checkpoint 2 results](docs/checkpoints/checkpoint-2.md) for validation and limitations.
The [handling and theme update](docs/checkpoints/handling-update.md) records the earlier arcade tuning.
The [F1 calibration and dashboard update](docs/checkpoints/f1-dashboard.md) supersedes that earlier
handling profile and records the current validation.
See [manual input assistance](docs/checkpoints/manual-inputs.md) for its behavior and checks.
The [continuous telemetry update](docs/checkpoints/continuous-telemetry.md) records the latest
viewer and sensor changes.

## Try checkpoint 1

The extracted graph is included in the package. These commands need no network access:

```powershell
uv run --no-sync python -m flydriver graph-info
uv run --no-sync python -m flydriver check-controller
uv run --no-sync python -m flydriver benchmark --report artifacts/benchmark.json
```

With the existing local environment, `.\.venv\Scripts\python.exe` can replace
`uv run --no-sync python` in PowerShell.

The bundled graph contains **256 actual neurons, 7,305 directed connections, and 251,332
underlying synapses**, with 3,779 positive and 3,526 negative modeled connections.
Large FlyWire IDs remain exact integers throughout extraction and storage.

The controller maps 20 numerical sensor values to two bounded actions: steering and signed
throttle/braking. Its input encoder and output readout learn; the biological wiring stays fixed.
Every action passes through three graph-propagation rounds. Neural state resets on each observation.

The input layout is 17 road-edge rays (11.25° spacing across the forward semicircle), then forward
speed, lateral speed, and yaw rate. Controller checkpoint version 2 records this sensor schema;
earlier 12-input/version-1 checkpoints must be regenerated and are rejected on load. The real
biological graph and its identity are unchanged. Training benefit from the denser rays remains
to be evaluated in the next checkpoints.

The synthetic task verifies that optimization works. It does **not** demonstrate driving ability,
reinforcement learning, or an advantage over a conventional neural network.

## Reproduce the biological graph

```powershell
uv run --no-sync python -m flydriver prepare-data
uv run --no-sync python -m flydriver graph-info --graph data/processed/flywire783-256.npz
```

The first command downloads approximately 104 MB of public source files into the ignored
`data/raw/` cache. The repository revision, file sizes, and Git blob hashes are pinned and
verified; SHA-256 hashes are recorded in the generated manifest. Cached files are reverified
on every run. Use `--offline` to require the cache, or `--neurons 128` for a smaller graph.

Extraction starts from the neuron with the highest total absolute incident weight, expands
along the strongest frontier edge, and breaks ties with the smallest FlyWire ID. Selection
uses both directions; retained edges keep their original direction, strength, and modeled sign.
The output `.npz` and `.json` files carry the graph identity and extraction provenance.

The runtime matrix uses `A[postsynaptic, presynaptic]` and divides each row by its total absolute
incoming strength. It is a fixed PyTorch buffer. Source weights remain unchanged in the graph artifact.

Read [the attribution and modeling notes](THIRD_PARTY_NOTICES.md) before interpreting the graph
as a biological model.

## Verification

```powershell
uv run --no-sync pytest
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv build
```

The full-source integration test runs when the raw cache exists and otherwise skips. A physical
full-lap fixture takes about 25 seconds locally and exercises the environment through actions;
it is a validation fixture, not a shipped teacher or trained fly policy. To run only
portable tests, use `pytest -m "not integration"`. If a restricted Windows environment blocks
renaming files in its temporary directory, use `pytest --basetemp artifacts/pytest-local`.

See [checkpoint 1 results](docs/checkpoints/checkpoint-1.md) for measured performance,
acceptance evidence, and the handoff to checkpoint 2. Controller checkpoints reject mismatched
graph identities or incompatible observation/action dimensions.

## Git conventions

Match `souuk/bubbles-pm`: short imperative Conventional Commit messages such as
`feat(data): extract a reproducible fly subgraph`, and branches such as
`feat/connectome-pipeline`, `fix/controller-validation`, or `docs/checkpoint-results`.
Commit meaningful increments and preserve each completed checkpoint on a pushed feature branch.

## Biological interpretation

This project uses fly connectivity with simplified continuous neural activity and artificial
sensor/action mappings. It is not a whole-brain simulation and makes no claim to reproduce
how a biological fly would drive.
