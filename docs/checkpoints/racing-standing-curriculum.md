# Introduce the racing line with standing-start coverage

The first direct jump from the reliable 36 m/s conservative fly to the bounded
48 m/s racing teacher is rejected. All fifty checked neural attempts fail. Later
candidates time out near the start rather than completing a lap. The protected
epoch-7,035 fly retains its **179.339-second median and 30/30 completed gate laps**.

All data and results use updated TUM Shanghai, identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
Car dynamics, sensor schema, graph identity, physical road and lap rules are unchanged.

## Rejected first racing stage

Use the [61,332 accepted racing-teacher samples](racing-48mps-curriculum.md),
initialize from epoch 7,035, and fit 200 epochs, seed 61, learning rate 0.0003,
batch size 512 and steering weight 64. Six single-thread workers perform the
same ten canonical starts at each check.

| Local epoch | Completed canonical laps | Mean route distance |
|---|---:|---:|
| 1 | 0/10 | 249.960 m |
| 50 | 0/10 | 3.921 m |
| 100 | 0/10 | 0.151 m |
| 150 | 0/10 | 0.609 m |
| 200 | 0/10 | 0.564 m |

Failed attempts have unavailable lap times. No candidate earns an additional-start
gate or promotion. The completed counter advances from 7,160 to **7,360**, with
selected weights still epoch 7,035. The trial takes **355.962 seconds** including
fitting, driving checks and I/O. Runtime is Windows, eight available logical CPUs,
six optimization threads and up to six one-thread inference workers, Python
3.11.15, CPU PyTorch 2.14.1 and NumPy 2.4.6. This is not a controlled comparison
against a different dataset or model. [Full rejected trial](racing-48mps-rejected-trial.json).

## Separate line adaptation from the next speed increase

This jump changes both target pace and path through corners. Its teacher sections
start at speed, leaving the two full laps as the source of launch examples.
The observed stalls motivate broader low-speed coverage and gentler adaptation;
they do not prove that missing launch data alone explains the failed trial.

Retain the same optimized line, lower its offline target bound to **36 m/s**, and
collect two laps plus 128 sections with `standing_starts=True`, seed 20261208.
Both teacher laps complete in **158.362 seconds**. Retain **125/128** successful
sections, including all **64 standing-start sections**. The prepared curriculum
contains **65,828 samples across 127 successful episodes**. Raw outcomes and
filter provenance remain available in the [collection record](racing-36mps-standing-accepted.json).

The committed plan is `data/teachers/racing-cap-36mps.npz`. Its raw and accepted
datasets are `data/demonstrations/racing-36mps-standing-raw.npz` and
`data/demonstrations/racing-36mps-standing.npz`. The cap changes offline targets,
without adding a limiter to the learned controller or physical car.

For the next isolated trial, use learning rate 0.0001 and `--teacher-mix 0.5`.
This blends teacher labels with the frozen starting actor's predictions on the
training observations. Validation loss still measures the original teacher labels.
The reference stays fixed for that invocation; this is not a bound on every
individual learned action change. Runtime uses the single neural controller, and
both unassisted driving gates still determine promotion.

```powershell
uv run --no-sync python scripts/train_curriculum_trial.py --dataset data/demonstrations/racing-36mps-standing.npz --output artifacts/racing-line-36-new --initialize-from data/checkpoints/conservative-lap-7035/actor.pt --epochs 200 --learning-rate 0.0001 --teacher-mix 0.5 --seed 79 --validation-seed 20261209 --evaluation-workers 4
```

Twenty-two isolated-trial tests pass, including routing the explicit mixture and
finishing an interrupted validation without repeating fitting. The underlying
teacher-blend loss and frozen-reference behavior retain their existing regression
coverage. Ruff lint/format and whitespace checks pass. This preparation does not
claim that the new neural trial has completed or improved the incumbent.
