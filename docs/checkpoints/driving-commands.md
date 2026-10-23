# Driving commands

Historical checkpoint documentation. Current commands and measurements use only the
updated Shanghai circuit; see [current status](current-shanghai-only.md). Removed
executable artifacts and old-road result files remain available in prior Git branches.

The four entry points are `play`, `teacher`, `train`, and `fly`.

- `play`: keyboard driving on the corrected Shanghai road.
- `teacher`: live optimized racing teacher on that road. The window and driving label identify
  the teacher; fly activity stays inactive, with no invented propagation or readout data.
- `train`: headless behavior cloning of the frozen recovery curriculum. No arguments are
  required when launched from the project directory. Training starts from the matching frozen
  initializer, reports sample counts, and prints training/validation loss and selected epoch
  every epoch. Development evaluation also stays headless. Candidates save under `artifacts/`.
- `fly`: live sensor-only driving with the best validated bundled checkpoint, currently on
  its recorded schematic road. `--checkpoint` can select a research candidate explicitly.

`watch` remains compatible, defaulting to the teacher. `watch --fly` and explicit neural
checkpoints retain fly playback. A teacher plan cannot be combined with a fly checkpoint.
Both drivers support bounded headless renders, screenshots, pause, reset and sensor toggles.
Teacher plans and neural checkpoints retain strict track identity checks.

The commands do not promote failed research candidates over the validated fly. `train`
optimizes imitation weights; it does not start PPO, open a driving display or continuously
search for a new teacher. `fly` is a fresh rollout of the selected model, not a saved best-lap
replay. The faster teacher's measured lap remains 100.476 s; these command changes do not alter
driving physics, sensor inputs, graph connectivity or the default neural checkpoint.

## Validation

- 218 regression tests pass; one raw-source integration test is excluded. Ruff lint/format
  and whitespace checks pass.
- Regression tests cover command routing, no-argument curriculum defaults, per-epoch output,
  actual teacher acceleration, inactive fly telemetry, and conflicting driver rejection.
- Installed-package `play`, `teacher`, `fly` and legacy `watch` each complete bounded headless
  runs. Two real installed training epochs complete without a display, using 72,732 training
  samples and 23,314 validation samples. Their research checkpoint is not promoted.
- The teacher screenshot was visually inspected for the corrected road, teacher label and
  inactive fly panel. The local non-editable environment was rebuilt so `uv run --no-sync`
  picks up the commands immediately.
