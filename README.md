# F1 Fruit Fly

A simplified controller based on real fruit-fly brain connectivity, built toward learning to
drive a recognizable Shanghai circuit through assisted reinforcement learning.

The project follows [PLAN.md](PLAN.md). **Checkpoint 1 is complete:** real-data extraction,
a working neural controller, acceptance checks, and CPU measurements. Driving physics and
reinforcement-learning training come later.

## Development setup

Install Python 3.11 and [uv](https://docs.astral.sh/uv/), then run:

```powershell
uv sync --locked --extra data --extra dev
uv run python -m flydriver --help
```

The lockfile uses CPU PyTorch wheels. No GPU or cloud account is required.

## Try checkpoint 1

The extracted graph is included in the package. These commands need no network access:

```powershell
uv run --no-sync python -m flydriver graph-info
uv run --no-sync python -m flydriver check-controller
uv run --no-sync python -m flydriver benchmark --report artifacts/benchmark.json
```

With the existing local environment, `\.venv\Scripts\python.exe` can replace
`uv run --no-sync python` (use `.\.venv\Scripts\python.exe` in PowerShell).

The bundled graph contains **256 actual neurons, 7,305 directed connections, and 251,332
underlying synapses**, with 3,779 positive and 3,526 negative modeled connections.
Large FlyWire IDs remain exact integers throughout extraction and storage.

The controller maps 12 numerical sensor values to two bounded actions: steering and signed
throttle/braking. Its input encoder and output readout learn; the biological wiring stays fixed.
Every action passes through three graph-propagation rounds. Neural state resets on each observation.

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

The full-source integration test runs when the raw cache exists and otherwise skips. To run only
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
