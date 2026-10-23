# Runtime audit — 2026-10-22

Historical checkpoint documentation. Current commands and measurements use only the
updated Shanghai circuit; see [current status](current-shanghai-only.md). Removed
executable artifacts and old-road result files remain available in prior Git branches.

Reviewed the graph pipeline, controller/checkpoint loading, physics/environment, lap rules,
manual inputs, telemetry, viewer, CLI, and packaging. This maintenance update does not advance
checkpoint 3 or add a trained driver.

## Bugs fixed

- Checkpoints containing NaN or infinite learned weights loaded successfully and could produce
  invalid controller output. Loading now requires finite tensors with the expected keys, shapes,
  and dtypes, in addition to the existing graph-identity and adjacency checks.
- Non-dictionary checkpoint payloads and state dictionaries raised internal `AttributeError`
  exceptions. They now produce explicit `ValueError` diagnostics. Seven new regression cases
  failed against the original loader before the fix; the final suite covers additional malformed
  states and architecture mismatches.
- A fresh Windows Python 3.11 editable install in this Unicode workspace did not resolve its
  UTF-8 absolute `.pth` path under the system locale. README installation commands now use
  `uv sync --locked --no-editable`. A fresh regular installation was verified here; local source
  tests used an ASCII relative `.pth` path in the ignored development environment.

README now contains only run instructions, architecture, and the neural-controller explanation.
The user's branch, commit, and push conventions live in the root `AGENTS.md`.

## Optimizations

Raycasting previously intersected all 17 rays with all 4,370 boundary segments on every
observation. It now filters segments by their precomputed bounding boxes against the sensor's
180 m range, then performs the same exact intersections on candidates. Long segments whose
endpoints lie outside range are retained; an empty candidate set returns maximum range.

Rendering now projects center markings in a batch and loops only over visible markings.
The 256-neuron map also computes colors in a batch. These changes preserve the existing layout,
values, scales, and colors. No inference, physics, or learned wiring was approximated.

Paired measurements against `95a8c2d`, in milliseconds:

| Workload | Before median | After median | Time reduction |
|---|---:|---:|---:|
| 17-ray sensing around the circuit | 0.482 | 0.250 | 48.2% |
| Environment action / four physics ticks | 1.363 | 1.030 | 24.5% |
| Offscreen dashboard with probe activity | 7.877 | 6.998 | 11.2% |
| Action + probe + offscreen draw | 9.943 | 7.921 | 20.3% |

Runs alternate before/after/after/before/before/after in one process, with one PyTorch CPU
thread, 20 warmups and 200 samples per workload per run. Values above are medians of three
run medians. The comparison replaces only the original raycast and drawing methods; other
code is identical. Sensing samples the entire centerline; simulation/rendering measurements
use a stationary car, 1440 × 900 offscreen surface, and full 360-sample history. They exclude
window presentation, frame limiting, PPO, and changing camera positions. They are not live FPS
or training-throughput claims. The unchanged probe-only workload varied by about 5%, illustrating
timing noise. These measurements were collected on this execution host, not the user's previously
documented i5-12600KF.

See [all samples and environment details](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/runtime-audit-results.json) and the updated
[20-input controller microbenchmark](runtime-controller-benchmark.json). Standalone controller
inference measured 0.057 ms for one observation; neural math was not changed by this update.

## Verification

- Full suite: **145 passed, 1 skipped**. The skipped test requires the absent full upstream
  connectome cache; the bundled graph, source verification fixtures, and extraction unit tests
  were exercised.
- The physical full-lap test still completes Shanghai with all 32 ordered checkpoints.
- Accelerated rays agree with independent Shapely boundary intersections across 96 perturbed
  positions/headings, including off-road positions. Long-edge and empty-range cases also pass.
- Manual and probe screenshots at five headless frames match the originals pixel for pixel.
- Ruff lint, Ruff formatting, and `git diff --check` pass.
- Source distribution and wheel build successfully and exclude local Python environments,
  caches, and benchmark artifacts. A fresh regular install and the built wheel both pass the
  controller acceptance check and five-frame headless manual/probe runs in isolated Python mode.

Reproduce development checks from the repository root:

```powershell
uv sync --locked --extra data --extra dev
New-Item -ItemType Directory -Force artifacts | Out-Null
uv run --no-sync pytest --basetemp artifacts/pytest-local
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv build
```

For a Unicode path on Windows Python 3.11, use a regular install as in README, or supply the
source directory explicitly to development commands, for example
`$env:PYTHONPATH = Join-Path (Get-Location) 'src'`.

Reproduce the benchmark (run without other CPU-intensive work):

```powershell
uv run --no-sync python scripts/benchmark_runtime.py --report artifacts/runtime.json
uv run --no-sync python scripts/benchmark_runtime.py --compare-ref 95a8c2d --report artifacts/comparison.json
uv run --no-sync python -m flydriver benchmark --report artifacts/controller.json
```

`--compare-ref` loads the historical hot-path functions from a trusted local Git revision and
restores current methods afterward. It is intended for this compatible pre-audit revision.
The audit does not establish complete absence of bugs, a successful human-driven lap in the
current window, or any learned driving performance.
