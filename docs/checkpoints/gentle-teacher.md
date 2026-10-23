# Gentle teacher fine-tuning

Added an opt-in `train --teacher-mix` setting and tested two gentle teacher-guided
fine-tuning runs from the saved epoch-225 fly. Neither beat the incumbent's ten-start
mean distance. The persistent best, bundled weights and default live driver stay at
**epoch 225**, with **0/10 completed laps**. The local epoch ledger advances from 4,000
to **4,110**; previously trained epochs are not discarded.

## Training behavior

For each training observation, capture the starting fly's action once before normalization
changes or optimization, then train against:

```text
target = starting_fly_action + teacher_mix * (teacher_action - starting_fly_action)
```

`--teacher-mix 0.2` makes the target 80% frozen starting-fly output and 20% teacher label.
This is a target-space blend, not live steering assistance, a hard action-change limit,
or a guarantee of improved driving. The model can deviate from the targets; Adam's
gradient normalization also means a smaller target correction does not proportionally
scale parameter updates. The reference remains fixed throughout one invocation.

Default `--teacher-mix 1` preserves existing full-teacher training. Values must be finite
and in [0, 1]; values below 1 require an initializer. Default training automatically uses
the best saved fly. An explicit dataset requires explicit `--initialize-from`.
All validation errors remain measured against the original, unblended teacher actions.
Training loss under different blends is therefore not directly comparable. Reports and
checkpoint training metadata record the blend and target type.

The runtime sensor contract, neuron IDs, connectivity pattern/directions/signs, controller
architecture, propagation, car physics and circuit geometry are unchanged. The teacher
supplies offline labels only; learned driving and evaluation use direct neural outputs.

## Correction collection

The saved starting fly visited states on the updated TUM Shanghai road; the existing
sensor-visible racing teacher supplied target actions at those states. Collection uses
seed 20261023, separate from the canonical driving-evaluation seed:

- One required successful teacher lap.
- 32 perturbed sections, including standing starts, with 50% probability of executing
  the fly action at each section decision. The other actions come from the teacher.
- 16 fly-driven attempts from independently sampled start offsets, labeled by the teacher.

This yields **27,103** new samples in 49 episodes. They augment the unchanged **96,046**
base samples, for **123,149** total. Source episode IDs are remapped into disjoint ranges
before the whole-episode split: **92,511 training** and **30,638 validation** samples.
The correction set contains teacher labels, not blind imitation of the fly's mistakes.
It includes states approaching failures but does not guarantee coverage of recovery after
every dangerous state or of later corners the fly has never reached.

The correction artifact is committed as
`data/demonstrations/gentle-teacher-corrections.npz`; the larger merged duplicate stays
under ignored `artifacts/`. The [collection manifest](gentle-teacher-collection.json)
records input hashes, starts and teacher configuration. The exact same observation,
teacher-action and episode-ID arrays were reconstructed from the committed correction file
and base curriculum. Rebuilt NPZ file hashes can differ because path/provenance JSON and
archive metadata differ; array equality was checked directly.

Teacher plan: `src/flydriver/assets/imitation-teacher.npz`, visibility distance 100 m,
SHA-256 `769406119562cbb42ad6f4980f488bc73429fc8094f32f39ee6d03dd58df70a2`.
Correction-file SHA-256:
`2bf2c24f945d3ee30f83ef4cdd260769c5dfcdfb1af9d575e465c8a1d02c293b`.
Merged training-file SHA-256:
`d5779f47cd234b16d29b3ab527151aa45f85341dc12fe3f1907b2a919491d623`.

Rebuild the combined curriculum without rerunning the teacher:

```powershell
uv run --no-sync python scripts/collect_teacher_corrections.py --corrections data/demonstrations/gentle-teacher-corrections.npz --output artifacts/gentle-teacher-rebuilt.npz
```

Alternatively collect new data with `--rollout-checkpoint` and a fresh output path. The
script preserves existing files and the base curriculum.

## Measured results

Both experiments start from the exact same epoch-225 weights and use seed 7, batch size
512, steering loss weight 64, 128-unit nonlinear readout, existing learned positive edge
gains and no mirror augmentation. Adam and the cosine schedule are fresh per run.
The CPU budget is 75% of the available 16 logical CPUs: 12 training threads, restored
after each single-thread driving evaluation. Training is headless.

| Measurement | Incumbent 225 | 20% teacher trial | 5% teacher trial |
|---|---:|---:|---:|
| Additional epochs | — | 100 | 10 |
| Global epoch range | selected 225 | 4001–4100 | 4101–4110 |
| Initial learning rate | — | 0.00001 | 0.000001 |
| Driving evaluation interval | — | 10 epochs, plus epoch 1 | Every epoch |
| Best checked global epoch in this trial | 225 | 4040 | 4108 |
| Best checked mean route distance | **1,043.579 m** | 989.484 m | 840.520 m |
| Furthest individual attempt across checked candidates | 1,575.462 m | 1,594.891 m | 1,082.507 m |
| Completed laps at any check | 0/10 | 0/110 attempts | 0/100 attempts |
| New candidate promoted | incumbent | No | No |
| Training + driving-check wall time | — | 168.359 s | 78.595 s |

The 20% trial reached slightly farther once, but its best mean remained **5.18% below**
the incumbent. All 210 new driving attempts ended off track. Failed attempts have no valid
lap time. The final freshly reevaluated incumbent reproduces its prior ten-start distance
and weights; see [after evaluation](gentle-teacher-after.json).

On this merged dataset, initial held-out weighted teacher MSE was 0.2061995. The 20% trial's
minimum was 0.1848473 (about 10.36% lower), and the 5% trial's minimum was 0.2040347.
These prediction improvements did not produce better driving. The merged curriculum has
a different episode split from earlier runs, so its loss values must not be compared
directly with the older dataset's 0.177172 baseline.

Full candidate evaluations, candidate hashes and loss histories:
[20% report](gentle-teacher-training.json), [5% report](gentle-teacher-micro-training.json).
Each trial's selected output remains a byte-identical copy of the incumbent. Transient
worse candidate binaries are not retained or published. The ten starts are repeated
development checks used for selection, not a new blind generalization test.

## Repeating an experiment

This command is an experimental configuration, not a demonstrated driving improvement:

```powershell
uv run --no-sync python -m flydriver train --data artifacts/gentle-teacher-rebuilt.npz --initialize-from data/checkpoints/shanghai-500-epochs.pt --output artifacts/gentle-teacher-next.pt --epochs 100 --learning-rate 0.00001 --teacher-mix 0.2 --evaluation-interval 10 --cpu-percent 75
```

The automatic best store still promotes only a measured improvement across the same ten
fixed starts and 600-second limit. Completion ranks first, then median valid time, or mean
distance when no laps complete; ties/regressions keep the incumbent. Running the command
continues the global ledger from its current value, rather than recreating the old numbers.

## Identity and checks

- Updated Shanghai:
  `c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
- Graph:
  `09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.
- Starting and retained best weights:
  `caadd0434ba1eae458c500ef208f3bbb97995d4eee38394514a719a650b21bee`.

All **312 tests pass**, with one full-source integration test deselected; Ruff lint/format
and whitespace checks pass. Added checks cover the actual blended training loss at mixes
0/0.2/1, teacher-only validation, source-checkpoint immutability, invalid mixes, missing
initializers, CLI routing, label preservation and disjoint episode IDs during data reuse.
The rebuilt noneditable wheel exposes the new flag through `uv run --no-sync`, and bounded
installed-package `fly` playback still selects epoch 225. Tests use workspace temporary
directories because sandbox redirected Windows temp paths reject atomic replacements.

The full reports include elapsed time, which includes validation and checkpoint I/O rather
than measuring training-only throughput. Environment: Windows, Python 3.11.9,
NumPy 2.4.6, CPU PyTorch 2.14.1, Intel i5-12600KF. No speedup claim is made here.
