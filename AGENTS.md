# Repository workflow

- Work from this `f1fruitfly` folder. Follow `PLAN.md` for checkpoint scope and acceptance.
- Keep the user's active `.venv` on an editable checkout install. Verify built wheels in
  a separate environment; replacing the active install with an old wheel can hide current
  viewer features when the user runs `uv run --no-sync`.
- The full unit suite needs both development and data extras (`uv sync --extra dev
  --extra data`); its small source-extraction test imports pandas even when full-source
  integration tests are excluded.
- Validate with the CI entry point, `uv run --no-sync pytest -m "not integration"`.
  Pytest explicitly adds the repository root for script imports. Keep `src` off this
  test-only path so installed-wheel smoke checks still exercise the installed package.
- Match the existing branch conventions: `feat/<short-description>`,
  `fix/<short-description>`, or `docs/<short-description>`. Create a new branch for each
  checkpoint or substantial new increment of progress; preserve completed branches.
- Use short imperative Conventional Commit messages, for example
  `fix(controller): reject invalid checkpoint weights`.
- Commit and push each completed update to GitHub. Push new branches with an upstream.
  Do not leave a completed update only in the local checkout. Do not merge automatically.
- Keep README.md limited to architecture, how the fly controller works, and how to run it.
  Put development conventions here and validation results under `docs/checkpoints/`.
- Run appropriate regression tests for bug fixes, plus Ruff lint/format checks. Record
  measured performance with the workload, environment, and limitations; preserve driving
  behavior, sensor accuracy, and graph identity when optimizing.
- Use only the updated TUM Shanghai circuit for driving, training, playback, and metrics.
  Its identity is `c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
  Record this identity with driving measurements. Report lap records only for this road;
  keep teacher and neural results distinct, and leave failed-attempt lap times unavailable.
  Do not restore schematic-track code, assets, models, datasets, or machine-readable history.
  Historical prose and reference images may remain as documentation; old branches preserve
  the executable artifacts. Generic controller/vehicle calibration is separate from lap pace.
- Keep `fly`, `watch --fly`, default learned evaluation, and default training initialization
  on the persistent best saved neural checkpoint. Compare candidates against the incumbent
  on the same ten fixed starts and 600-second limit. Rank completion first, then median valid
  lap time, or mean distance when none complete; retain the incumbent on ties/regression.
  Preserve the global epoch ledger across sessions. Publishing new bundled weights requires
  updating `assets/best-fly.json` with the matching hash, evaluation and global epoch counts.
- Honor the CPU training budget (CLI default 75% of available logical CPUs). Driving checks
  use single-thread inference; always restore the requested training thread count afterward,
  including on failure/interruption. Benchmark identical data, batch size and model before
  claiming a speedup, and distinguish training-only epoch time from total time with driving checks.
