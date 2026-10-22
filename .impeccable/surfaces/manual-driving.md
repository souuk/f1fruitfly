# Manual-driving surface

Scope: user-sketch extension of the native Python/Pygame dashboard. Sources:
`src/flydriver/viewer.py` and `src/flydriver/telemetry.py`. Mode: Operate.

`docs/references/dashboard-sketch.png` is the current composition authority at the existing
GUI scale. `docs/references/display-layout.png` remains historical context. Preserve the
approved white surfaces, gray track, blue telemetry, blossom-pink vehicle, and explicit
Segoe UI regular/semibold faces on Windows, with portable fallbacks. Exact tokens and native
measurements are recorded in `DESIGN.md`; no new visual world or composition workshop applies.

- **Task:** drive the schematic Shanghai circuit, read actual car state, and reset or pause an attempt.
- **First view:** upper-left Racetrack scene and follow camera, with keybinds beneath; lower-left
  Circuit map, with total/remaining distance, completion percentage, passed/32 checkpoints,
  and road width in the footer. Upper-right F1 Fruitfly Shanghai title, status, speed, current/best
  lap, steering angle, measured acceleration in G, throttle/brake command meter, 0–370 km/h
  speed graph, and nine-ray clearance. Lower-right Fly neural activity includes all 256 heatmap
  cells, per-neuron history traces, mean/peak activity, updates, reward, and loss.
- **Controls:** WASD/arrows drive; Space brakes; R resets; V toggles the scene sensor fan;
  P pauses/resumes; Esc quits. Focus loss pauses and clears held controls. Off-track and finish
  states wait for reset. Current and best timing are session values. Heatmap hover displays
  the real neuron ID and signed activity value.
- **Manual input behavior:** sample progressive steering/braking at the fixed 30 Hz action rate.
  A held brake key eases toward 55% pressure at full steering and can reach full pressure when
  straight. Brake release tapers to zero before held throttle returns. `--raw-inputs` disables
  these filters; car physics and direct policy/environment actions retain their calibration.
  Reset, pause, and focus loss clear pending filter state. The command meter shows applied input.
- **Resizing:** default 1440 × 900, minimum 1000 × 700, persistent side-by-side panes; sidebar
  `max(360, round(width / 3))`. Preserve the 69% stage split and height-scaled native type with
  a 12 px minimum. Keybinds and map metrics occupy their own left-pane footers.
- **Vehicle:** top-down geometry shares collision world units. AMR24 reference proportions use
  a 3.6 m wheelbase maximum, 2.0 m overall width, and estimated 5.6 m collision envelope length.
- **Manual truth boundary:** omitting `NeuralTelemetry` means all 256 activities, mean, peak,
  updates, reward, and loss are zero. The panel explicitly reads `MANUAL / 256 neurons / inactive`.
  Zero heatmap cells use `#eeeeee`; all history traces coincide at zero. The manual runner does
  no controller inference or training.
- **External snapshot boundary:** a future runner supplies validated `NeuralTelemetry` with
  `graph_id`, activity in that graph's neuron order, mode `policy` or `training`, and
  updates/reward/loss. The activity is finite and normalized to [−1, +1]; the viewer checks
  graph identity and vector shape. Positive activity blends toward blue, negative toward
  blossom-pink. The renderer displays the snapshot without inference or training.
- **Review evidence:** independent reviewer disposition is **SHIP** at the supplied user-sketch
  extension scope. `.impeccable/review/desktop.png` (1440 × 900), `compact.png` (1024 × 720),
  `minimum.png` (1000 × 700), `terminal.png` (1440 × 900), and `controller-diagnostic.png`
  (1440 × 900) were confirmed without clipping. The diagnostic shows actual **UNTRAINED**
  controller activity; it makes no learned-driver or training-success claim. The shipped main
  screenshot, `docs/checkpoints/f1-dashboard.png`, shows manual zeros. Separately, 107 local
  tests passed; visual-review scope and test coverage are distinct evidence.

Maintain car heading readability against road and rays, legible terminal explanations, and
the complete lower-right neural panel at compact and minimum desktop sizes. Preserve the
approved light palette and portfolio-related type. This extension does not establish a trained
policy, replay controls, or completion of checkpoint 6's full presentation/replay scope.
