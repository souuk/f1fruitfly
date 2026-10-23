# Reliable 179-second neural laps

The bundled fly now completes **10/10 canonical laps and 20/20 additional starts**
with canonical median **179.339 seconds**, fastest **179.337 seconds**. This reduces
the previous 258.975-second median by **30.75%**, and the first full-lap model's
379.465-second median by **52.74%**. Selected global epoch **7,035** becomes the
default for neural playback, evaluation and fresh default training initialization.
The completed epoch ledger is **7,160**.

All metrics use updated TUM Shanghai, identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
The twenty sensors, three propagation rounds, 256 identified neurons, biological
graph identity and two direct actions are unchanged. Physical car dynamics, road,
collision footprint and lap rules are unchanged. There is no teacher at runtime.

## Failure-state recovery

The [initial 36 m/s trial](cruise-36-recovery.md) fails all checked laps. Its retained
local-epoch-100 actor, global epoch 6,910, is the strongest failed candidate. Four
independent source starts, seed 20261202, provide **17,562** teacher-labeled prefix
and recovery samples, including **36/36 accepted teacher rescues**. Rescue outcomes
are training-data results, not neural lap completions.

Merge those labels with the committed 68,458-sample base curriculum. The completed
inputs are `data/demonstrations/conservative-36mps.npz` and
`data/demonstrations/conservative-36mps-recovery.npz`. The merged dataset contains
**72,219 training and 13,801 validation samples**, split by source episode. Related
rescues can share a source trajectory, so supervised validation loss alone does
not establish independent driving reliability.

Initialize from the retained failed actor and fit 150 epochs, seed 59, learning
rate 0.0001, batch size 512 and steering weight 64, preserving the existing learned
positive edge gains and 128-unit nonlinear readout. The global ledger begins at
7,010. Canonical driving checks select local epoch 25, global epoch 7,035:

| Local epoch | Canonical completed laps | Median valid lap |
|---|---:|---:|
| 1 | 0/10 | unavailable |
| 25 | 10/10 | **179.339 s** |
| 50 | 10/10 | 179.846 s |
| 75 | 10/10 | 180.215 s |
| 100 | 10/10 | 180.140 s |
| 125 | 10/10 | 179.797 s |
| 150 | 10/10 | 179.657 s |

On twenty additional starts, seed 20261203, the incumbent completes 20/20 at
median **258.975 s**, and the candidate completes 20/20 at **179.339 s**. Both
acceptance gates pass. The additional starts participate in selection; this is
not an unseen-track test or a guarantee against arbitrary mid-lap disturbances.
[Complete fitting and gate report](cruise-36-recovered-trial.json).

Fitting plus canonical checks takes **1,165.737 seconds**; total including the
additional-start comparison and I/O is **1,497.583 seconds**. This trial uses the
existing serial evaluation path. A separate [parallel evaluation update](parallel-driving-checks.md)
is verified while the final gate runs. Runtime: Windows, eight available logical
CPUs, six optimization threads, one inference thread, Python 3.11.15, CPU PyTorch
2.14.1 and NumPy 2.4.6. Local work overlaps; no training-speedup claim is made.

## Saved model and next stage

Checkpoint SHA-256:
`cdf6c9ca45d742fac59c54feade3581586b5366dfb844d34f11967b4db16cb70`.
The package weights and manifest match the portable archive under
`data/checkpoints/conservative-lap-7035/`. The earlier epoch-6,710 and epoch-6,260
archives remain available.

The conservative 36 m/s teacher's two laps take 179.695 seconds each. The neural
result is slightly quicker than those demonstrations; the separate optimized
racing-teacher benchmark is still **100.476 seconds**. Matching that pace and
sub-90-second laps remain outstanding. The [prepared 48 m/s racing-line dataset](racing-48mps-curriculum.md)
offers a next stage, with teacher laps around 128.430 seconds. Its neural result
still needs the same independent driving checks. PPO improvement over this new
full-lap baseline also remains outstanding.

```powershell
uv run --no-sync python -m flydriver fly
uv run --no-sync python -m flydriver fly --checkpoint data/checkpoints/conservative-lap-7035/actor.pt
```

Release verification: **436 tests pass**, one integration test deselected, plus
Ruff lint/format and whitespace checks. Default headless playback loads epoch
7,035; the archive and bundle have identical weights and matching manifests,
validated through the standard best-store hash, graph, track and scoring checks.
