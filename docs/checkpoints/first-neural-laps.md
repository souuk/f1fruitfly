# First validated neural laps on updated Shanghai

Historical milestone: the [subsequent faster checkpoint](faster-neural-laps.md)
supersedes this bundled default while preserving its portable archive.

The fresh conservative curriculum produces the first saved fly that finishes the
updated TUM Shanghai circuit: **10/10 canonical laps and 20/20 additional-start laps**.
Selected global epoch **6,260** is bundled and is the default for `fly`, `watch --fly`,
learned evaluation and fresh default training initialization. Its unassisted median
canonical lap is **379.465 seconds**, with fastest **379.430 seconds**.

Every result uses updated Shanghai identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
There are no runtime teacher actions, geometry inputs, position-dependent overrides
or changes to road, collision, car physics or lap timing. The controller uses the
ordinary twenty sensors, three fly-graph rounds, 256 identified neurons and two actions.

## Training progression

Train a fresh controller on the [15 m/s conservative curriculum](conservative-curriculum.md),
with learned positive gains on existing edges, the existing 128-unit nonlinear readout,
seed 17, 400 epochs, batch size 512 and initial learning rate 0.003. This changes learned
weights while preserving graph identity, edge pattern, directions and signs. It does
not continue the old fragile racing actor or add controller architecture.

The global ledger starts at 5,860 and finishes at 6,260. Evaluation uses the same
ten full-lap starts and 600-second limit at local epoch 1, every 50 epochs and epoch 400.

| Local epoch | Valid canonical laps | Median valid lap | Mean route distance if no laps complete |
|---|---:|---:|---:|
| Starting protected epoch 5,856 | 0/10 | unavailable | 1,377.828 m |
| 1 | 0/10 | unavailable | 3,153.994 m |
| 50 | 0/10 | unavailable | 4,810.984 m |
| 100 | 10/10 | 395.381 s | — |
| 150 | 10/10 | 384.089 s | — |
| 200 | 10/10 | 380.800 s | — |
| 250 | 10/10 | 385.299 s | — |
| 300 | 10/10 | 381.800 s | — |
| 350 | 10/10 | 380.567 s | — |
| 400 | 10/10 | **379.465 s** | — |

Lower prediction loss and more epochs do not ensure monotonically faster driving:
epoch 250 is slower than epoch 200. Selection retains the fastest checked candidate
at equal completion, rather than automatically taking the most recent weights.

After training, selected epoch 6,260 completes **20/20** additional starts, seed
20261103, with median **379.485 s**. The original incumbent has no completed laps on
those same starts. This passes both publication gates. The ten canonical starts and
twenty additional starts participate in selection; they are not a blind post-selection
audit or evidence about unseen tracks, arbitrary mid-lap disturbances or all start states.

The two 15 m/s teacher demonstrations take 377.793 s and 377.704 s. Neural pace is
close to this conservative teacher. It remains substantially slower than the separate
optimized racing teacher's **100.476 s** median. The earlier neural 309 km/h peak was
from failed partial attempts; it is not comparable completed-lap pace. This new policy's
canonical peak is **57.913 km/h**, including brief speed-control overshoot.

## Saved model and runtime

Checkpoint SHA-256:
`d38767c38d8b896bb22cadef5b0aeac5d52282fceb636a78d5df00928d0951e9`.

The package's `assets/imitation.pt` and matching `assets/best-fly.json` contain the
selected weights, ten-start evaluation and completed global counter. A portable
milestone copy lives under `data/checkpoints/conservative-lap-6260/` as `actor.pt`
and `best-fly.json`. Loading the archive validates its hash, graph, track, sensor
contract and evaluation aggregates. The original racing checkpoints remain on
their preserved branches; the active best is protected against later regressions.

The [full training and validation report](conservative-first-laps.json) records all
90 canonical candidate attempts and the two twenty-start parent/candidate comparisons.
Training plus its canonical checks takes **1,682.935 s**; total including final
validation and I/O is **1,965.643 s**. These are wall times, not training-only throughput.
Environment: Windows, eight available logical CPUs, Python 3.11.15, CPU PyTorch 2.14.1,
NumPy 2.4.6. Optimization uses six threads; driving checks use one and restore the
requested pool. No serial/parallel speedup claim is made.

```powershell
uv run --no-sync python -m flydriver fly
uv run --no-sync python -m flydriver evaluate --report artifacts/full-lap-evaluation.json
uv run --no-sync python -m flydriver fly --checkpoint data/checkpoints/conservative-lap-6260/actor.pt
```

This establishes full-lap control through imitation. Faster cruise stages are the
next experiment. Resumable PPO exists, but this result does not establish that PPO
improves the new full-lap baseline; checkpoint 4 remains in progress.

Release verification: **393 tests pass**, with one full-source integration test
deselected, plus Ruff lint/format and whitespace checks. Default headless `fly`
loads epoch 6,260 and renders the existing neural activity dashboard. Bundled and
archived actor bytes match. Two tests were made independent of the previous bundled
actor: CLI routing reads the selected epoch from its manifest, and recovery reset
explicitly verifies preservation of an 83.7 m/s state instead of assuming the bundled
policy must drive at racing speed. Both preserve the underlying behavior checks.
