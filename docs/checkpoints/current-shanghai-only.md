# Updated Shanghai only

Historical cleanup baseline. The subsequent [best-fly update](best-fly-playback.md) seeds
default playback with the improved epoch-225 checkpoint and selects later improvements automatically.

The updated TUM GPS/satellite Shanghai circuit is now the only supported driving road.
Its 5,451 m calibrated centerline and asymmetric widths have identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
Track geometry, vehicle physics, sensing and neural graph propagation are unchanged.

## Current measurements

Fresh evaluations use the normal ten fixed starts, 120 Hz physics, 30 Hz actions, and a
600-second attempt limit. Neural actions are applied directly, without either teacher.

| Driver | Completed laps | Best valid lap | Median valid lap | Peak speed |
| --- | --- | --- | --- | --- |
| Bundled racing teacher | 10/10 | 1:40.462 | 1:40.476 | 346.254 km/h |
| Bundled experimental recovery fly | 0/10 | Unavailable | Unavailable | 307.259 km/h |

Evidence: [teacher evaluation](current-teacher-evaluation.json) and
[recovery baseline evaluation](recovery-baseline-evaluation.json). The fly's mean route distance reached is
573.964 m; its speed describes unsuccessful partial attempts, not completed-lap pace.
These are simulation regression measurements, not unseen-track or real-F1 benchmarks.

The bundled `assets/imitation.pt` is a byte-for-byte copy of the existing corrected-track
`data/checkpoints/visible-recovery-initializer.pt`, SHA-256
`27bab4715b3f16e87f83f7ab6e59461594a6067323ceb07165c2a1ffd0b30e78`.
It replaces the removed schematic-road default so `fly` can only use updated Shanghai.
This is an experimental training input, not a newly trained or validated successful driver.
The previously reviewed user-trained candidate has a different hash; its corrected-track
reports remain, but its ignored binary was not present in this checkout. No candidate has
been retrained or represented as that reviewed model.

## Removed and retained

- Removed schematic geometry/interpolation, `--legacy-track`, automatic old-road selection,
  cross-track initializer transfer, three old policy binaries (including the replaced default),
  two old training checkpoints, and two old demonstration datasets.
- Removed 23 machine-readable driving/validation reports containing old-road results, including
  mixed dashboard/runtime reports. Historical Markdown and reference screenshots remain.
  Links from historical prose to removed evidence resolve to revision `f25df69` on GitHub.
- Cleared generated old-road local builds, captures and test output under `artifacts/`.
  Current-track outputs remain. Source datasets, the real fly graph, licenses, corrected-track
  curricula/checkpoints, and track-independent controller diagnostics remain.
- Playback, collection, training, evaluation and rollouts require updated Shanghai. Reports
  reject other or unidentified driving geometry, including nested results. Environment info,
  individual rollouts, teacher searches and runtime benchmarks record track identity. Evaluations
  expose `best_valid_lap_time_seconds`, null when no valid lap completes.
- `AGENTS.md` records this metric policy for future development and performance summaries.
  Keep teacher and neural results distinct. Historical documentation is not current performance.

## Validation

- 236 regression tests passed; one full-source connectome integration test was deselected.
  Coverage includes retired-option rejection, incompatible checkpoint/data/road rejection,
  nested report identity validation, every retained policy/curriculum/report, and independent
  neural driving with teacher calls forbidden.
- Ruff lint/format and whitespace checks pass.
- Wheel and source archives build successfully and contain no retired assets or generated caches.
  A separate wheel installation passes controller checks, bounded manual/probe/teacher/fly
  rendering, and learned evaluation with the updated track identity.

Measurements were collected locally on Windows with Python 3.11.9, NumPy and CPU PyTorch,
using one PyTorch thread per driving process. Teacher evaluation took approximately 34 s and
fly evaluation approximately 4.4 s of wall time. Rendering smoke tests are bounded offscreen
launch checks, not visual redesign or training-performance evidence.
