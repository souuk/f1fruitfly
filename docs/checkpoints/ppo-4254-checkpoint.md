# PPO training checkpoint: epoch 4,254

The continued PPO session improved the persistent best on the updated Shanghai circuit.
Epoch **4,254** averages **1,163.112 m** over the ten fixed unassisted starts, versus
epoch 225's **1,043.579 m** (+11.45%). Its furthest attempt reaches **1,583.254 m**
(29.05% of the circuit). None of its ten attempts completes a lap; lap times remain
unavailable. Peak speed is 309.914 km/h. These are neural, sensor-only results.

Track identity: `c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
Graph identity: `09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.
Best actor SHA-256: `9e4c54fc6a0601d3b4488733549760c9278e4f131c7f89a4a68be14ac8bde213`.

The bundled `imitation.pt` filename is retained for package compatibility; it now contains
the best PPO-trained actor. Its matching `best-fly.json` includes the measured evaluation,
selected epoch 4,254 and cumulative trained-epoch ledger **4,974**. A clean checkout
therefore starts playback and new training from this best, rather than epoch 225.
PPO optimization passes and imitation epochs remain distinct workloads despite sharing
the cumulative ledger.

## Completed experiments

| Session | Final PPO decisions | Strongest evaluated mean | Final mean | Final assisted sections |
|---|---:|---:|---:|---:|
| Original session continued from 20,480 | 120,832 | **1,163.112 m** at 36,864 | 625.636 m | 25/32 |
| New session initialized from epoch 4,254 | 100,352 | 788.505 m at 10,240 | 609.608 m | 24/32 |

Both sessions finished normally and stayed in stage 0. The fresh session evaluated twenty
candidates and promoted none. Its 392 PPO optimization passes advanced the cumulative
ledger from 4,582 to 4,974. The original session used evaluation every four rollout
updates; the fresh session used the default five. Both used four workers, 256 steps per
worker, four optimizer passes per update and learning rate 0.00001.

Full recorded reports: [continued session](ppo-continuation-120832.json) and
[fresh session](ppo-from-best-4254.json). They preserve the actual unassisted evaluations,
separate assisted section checks, configuration, counters and available training diagnostics.
The archived first pilot remains historical evidence in [Checkpoint 4](checkpoint-4.md).
Checkpoint 4 remains **in progress**: improvement is demonstrated, but a full unassisted
lap is still required. The repeated stage-0 plateau and unrestricted driving regressions
justify investigating failures before another unchanged long training run.

[Measured failure investigation](ppo-failure-analysis.md) confirms centimetre-scale
clearance, sensitivity to small state changes, and braking/path regression in newer
candidates, while separating these observations from proposed curriculum changes.

## Saved sessions

Three complete, hash-checked snapshots are committed:

- `data/checkpoints/ppo-best-4254/`: actor, critic, optimizer, workers and RNG immediately
  after the promotion at 36,864 decisions. Its status is `running` because this is an
  intermediate snapshot, not the end of the experiment.
- `data/checkpoints/ppo-continuation-120832/`: completed original session.
- `data/checkpoints/ppo-from-best-4254/`: completed fresh session.

Each contains `latest.json` and the referenced immutable snapshot. JSON bytes use LF
before computing hashes, so Git checkout normalization preserves integrity. Older
per-update local snapshots remain ignored; the saved states suffice to resume each
selected point. Resuming requires the recorded SB3 2.9.0 / CPU PyTorch 2.14.1 runtime.

To continue the best point with its original optimizer and worker state, choose a new
local output directory:

```powershell
uv run --no-sync python -m flydriver train-ppo --resume data/checkpoints/ppo-best-4254/latest.json --output artifacts/ppo-best-4254-continuation --timesteps 100000
```

A fresh session without `--resume` also copies the bundled/current best actor, but
reinitializes the critic, optimizer and stage-0 curriculum. Neither mode automatically
rolls back later regression to the best. Only the persistent best used by `fly` is
protected by the ten-start promotion comparison.

Verification: all 333 tests passed (one full-source integration test deselected), Ruff
lint/format and whitespace checks passed. Each archived session passes the production
hash/runtime checks, and each actor loads against the unchanged graph and track. A clean
best-store instance selects bundled epoch 4,254 with cumulative ledger 4,974.
