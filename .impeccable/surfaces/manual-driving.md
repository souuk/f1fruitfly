# Manual-driving surface

Scope: compact continuous-telemetry refinement of the native Python/Pygame dashboard.
Sources: `src/flydriver/viewer.py`, `telemetry.py`, `probe.py`, and `sensing.py`. Mode: Operate.

The latest compact-display request in `PRODUCT.md` is the composition authority. Earlier
sketch/display-layout references remain historical context; the Nori screenshot informs
information density and continuous charts only. Preserve white surfaces, gray road, blue
telemetry, blossom-pink vehicle, and explicit Segoe UI regular/semibold Windows faces with
portable fallbacks. `DESIGN.md` records actual tokens and native measurements.

- **Task:** drive the schematic Shanghai circuit, read actual car/network state, and reset or
  pause an attempt. The optional probe lets the user observe an untrained network while driving.
- **First view:** upper-left follow camera starts at the top edge, without a scene header or
  reference block; keyboard guidance follows beneath. The lower-left Circuit map retains total
  and remaining distance, completion percentage, and passed/32 checkpoints; road width is removed.
  Compact upper-right telemetry contains title, status, speed, lap times, steering, measured G,
  applied command, speed chart, and 17-ray clearance. Fly neural activity begins at nominal
  y=365 (previously y=679) and occupies most of the sidebar.
- **Hierarchy:** at 900 px height, speed is 42 px semibold, dashboard title 22 px semibold,
  neural heading 21 px semibold, lap times 20 px regular, and status/scales/legends/statistics
  12 px. Native type scales with height and retains a 12 px minimum.
- **Controls:** WASD/arrows drive; Space brakes; R resets; V toggles the scene sensor fan;
  P pauses/resumes; Esc quits. Focus loss pauses and clears held controls. Off-track and finish
  states wait for reset. Current/best timing belongs to the running session.
- **Manual input behavior:** progressive steering/braking samples at the fixed 30 Hz action rate.
  Held brake eases toward 55% pressure at full steering and can reach full pressure when straight.
  Brake release tapers to zero before held throttle returns. `--raw-inputs` bypasses these filters.
  Reset, pause, and focus loss clear pending filters. The command meter shows applied input.
- **Resizing:** default 1440 x 900, minimum 1000 x 700, persistent side-by-side panes; sidebar
  `max(360, round(width / 3))`. Preserve the 69% stage split, 24 px horizontal insets, and
  height-scaled coordinates. Keybinds and map metrics retain their own left-pane footers.
- **Vehicle:** authored top-down geometry shares collision world units: AMR24 reference uses
  a 3.6 m wheelbase maximum, 2.0 m width, and estimated 5.6 m envelope length.
- **Continuous traces:** six real channels with current-value legends and labeled automatic
  limits; up to 360 snapshots. Before 15 nonmanual samples, select by current absolute activity.
  At sample 15, choose the six highest temporal variances and retain channels until reset or
  mode change. Display channels in neuron-index order. Three propagation-RMS curves use a
  labeled zero-based automatic scale when supplied; absent data reads `Not supplied`.
- **All-neuron map:** all 256 neurons form a 16 x 16 continuous amplitude map with a labeled
  symmetric bound at 110% of current peak (+/-1 for all zeros). Zero cells use `#eeeeee`;
  signed values blend toward blue or blossom. Hover reveals ordinal, real neuron ID, and value.
  Mean/RMS/peak, steer/pedal readout, and updates/reward/loss sit alongside. Small channel
  legends use darker matching colors with at least 5.11:1 contrast on white; curve hues remain.
- **Manual truth:** omitting `NeuralTelemetry` gives `MANUAL / inactive`, all activity,
  propagation RMS, readout, and training statistics zero. Flat traces coincide at zero.
  Ordinary manual driving runs no controller inference or training.
- **Probe truth:** `play --probe` creates an untrained deterministic seed-7 controller in the
  runner. It observes the initial/reset state and every actual 30 Hz action result. The viewer
  labels it `PROBE / untrained / outputs not applied`; outputs never drive the car and no
  training occurs. Pausing or rendering the same state performs no inference or new sampling.
- **Snapshot boundary:** validated graph-bound `NeuralTelemetry` accepts `policy`, `training`,
  or `probe` mode; finite normalized final activity; optional three-round activity and two-action
  readout; and updates/reward/loss. Final-round activity must equal displayed activity. The
  renderer checks graph identity/vector shape and only displays supplied snapshots.
- **Sensor and graph truth:** 17 road rays span the forward 180 degrees at 11.25-degree intervals
  to 180 m. Forward speed, lateral speed, and yaw rate complete the 20-input version-2 sensor
  contract. Graph: 256 real neurons, 7,305 directed connections, 251,332 underlying synapses.
- **Review evidence:** fresh independent reviewer disposition **SHIP** after the small channel
  legend contrast fix. Root's second/final visual pass confirmed
  `.impeccable/review/desktop.png` (1440 × 900), `compact.png` (1024 × 720),
  `minimum.png` (1000 × 700), `manual.png` and `terminal.png` (both 1440 × 900).
  All five passed without clipping.
  `docs/checkpoints/continuous-fly-telemetry.png` is the main screenshot: actual probe data
  from the actual environment driven by the QA helper, with no trained-driver claim.
  Separately, all 130 tests passed; 33 targeted tests passed after the contrast change;
  installed-wheel controller and plain/probe launch checks passed. Implementation CI passed
  (run 39736477043). Visual and test evidence cover different scopes. Local results are recorded
  in `docs/checkpoints/continuous-telemetry.md` and `continuous-telemetry-results.json`.

Keep car heading, terminal explanations, scale labels, and the complete neural panel legible
at desktop, compact, and minimum sizes. This refinement does not establish a trained policy,
training success, replay controls, or checkpoint 6's full presentation/replay scope.
