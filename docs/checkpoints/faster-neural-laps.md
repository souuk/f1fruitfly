# Faster full laps after collecting the actor's own failure states

Historical milestone: the [subsequent 36 m/s recovery checkpoint](faster-neural-laps-36mps.md)
supersedes this bundled default while preserving its portable archive.

The bundled fly now completes **10/10 canonical laps and 20/20 additional starts**
at a canonical median of **258.975 seconds**, fastest **258.942 seconds**. This
reduces the previous 379.465-second median by **31.75%**, preserving completion
on both measured start sets. Selected global epoch **6,710** is the default for
`fly`, `watch --fly`, learned evaluation and fresh default training initialization.
The completed epoch ledger is **6,810**.

All results use updated TUM Shanghai, identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
The ordinary twenty sensors, 256 identified neurons, three propagation rounds,
graph identity, edge directions/signs and two direct action outputs are unchanged.
The teacher is absent from neural evaluation and playback. Car dynamics, road,
collision footprint and lap rules are unchanged.

## Failed speed stage to successful recovery

The [initial 24 m/s speed trial](faster-curriculum-recovery.md) failed all checked
laps. Retaining rejected checkpoints made it possible to collect teacher labels
on its strongest failed actor's actual states, plus 36 accepted recovery handoffs.
Teacher recovery success was a data-collection result, not neural performance.

Merge the committed 24 m/s base and recovery datasets, then initialize from the
retained failed local-epoch-100 actor. Fit 150 imitation epochs, seed 41, learning
rate 0.0001, batch size 512, steering weight 64, learned positive gains on existing
edges and the existing 128-unit nonlinear readout. The dataset has 84,789 training
and 14,652 validation samples, split by source episode.

| Local epoch | Canonical completed laps | Median valid lap |
|---|---:|---:|
| 1 | 0/10 | unavailable |
| 25 | 10/10 | 261.773 s |
| 50 | 10/10 | **258.975 s** |
| 75 | 10/10 | 259.546 s |
| 100 | 10/10 | 259.589 s |
| 125 | 10/10 | 259.237 s |
| 150 | 10/10 | 259.418 s |

Selection retains local epoch 50 rather than the last actor. The global ledger
starts at 6,660, so the selected weights are epoch 6,710 and all 150 fitted epochs
advance the completed counter to 6,810.

Final validation was interrupted after fitting, then restarted without additional
epochs using `--validate-only`. On twenty additional perturbed starts, seed
20261116, the incumbent completes 20/20 at median **379.481 s** and the candidate
completes 20/20 at **258.975 s**. These starts participate in the acceptance gate;
they are not a blind post-selection audit, unseen-track evidence or a guarantee
against arbitrary mid-lap disturbances. Both gates pass, and the persistent best
is promoted. [Complete training and validation report](cruise-24-recovered-trial.json).

The original fitting report includes an overnight suspension in its elapsed time,
so its 22,352.486 seconds must not be interpreted as active training throughput.
The validation-only invocation takes 1,118.961 seconds, without the subsequently
published [inference cache](inference-connectivity-cache.md). Runtime: Windows,
eight available logical CPUs, six fitting threads, single-thread evaluation,
Python 3.11.15, CPU PyTorch 2.14.1 and NumPy 2.4.6.

## Saved checkpoint and remaining pace gap

Checkpoint SHA-256:
`6d7b1899aa14e6e0385cea8c285f69d029f533f3611bbb86f0464006ada89faf`.
The package weights and matching manifest are also archived under
`data/checkpoints/conservative-lap-6710/`. The earlier full-lap checkpoint remains
available under `data/checkpoints/conservative-lap-6260/`.

The 24 m/s conservative teacher's two demonstrations take 259.982 and 260.070 s.
The new neural median is slightly quicker than those demonstrations, but this is
not a win over the optimized racing teacher: its separate benchmark remains
**100.476 s**. Matching or beating that teacher and reaching sub-90-second laps
remain outstanding. This result comes from imitation and recovery labels; PPO
improvement over the new full-lap baseline remains an open experiment.

```powershell
uv run --no-sync python -m flydriver fly
uv run --no-sync python -m flydriver fly --checkpoint data/checkpoints/conservative-lap-6710/actor.pt
```

Publication checks: the bundle and portable archive have identical actor bytes
and manifests; hash, track, graph and evaluation validation passes. Headless default
playback loads epoch 6,710. The full source suite passes 407 tests before the weight
update; all 67 best-store, CLI and PPO recovery tests also pass with the new bundle,
along with Ruff lint/format and whitespace checks.
