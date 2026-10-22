# F1 Fruit Fly

A simplified controller based on real fruit-fly brain connectivity, built toward learning to
drive a recognizable Shanghai circuit through assisted reinforcement learning.

The project follows [PLAN.md](PLAN.md). Checkpoint 1 establishes the biological data pipeline
and neural controller; driving physics and reinforcement-learning training come later.

## Development setup

Install Python 3.11 and [uv](https://docs.astral.sh/uv/), then run:

```powershell
uv sync --extra data --extra dev
uv run python -m flydriver --help
```

The lockfile uses CPU PyTorch wheels. No GPU or cloud account is required.

## Git conventions

Match `souuk/bubbles-pm`: short imperative Conventional Commit messages such as
`feat(data): extract a reproducible fly subgraph`, and branches such as
`feat/connectome-pipeline`, `fix/controller-validation`, or `docs/checkpoint-results`.
Commit meaningful increments and preserve each completed checkpoint on a pushed feature branch.

## Biological interpretation

This project uses fly connectivity with simplified continuous neural activity and artificial
sensor/action mappings. It is not a whole-brain simulation and makes no claim to reproduce
how a biological fly would drive.
