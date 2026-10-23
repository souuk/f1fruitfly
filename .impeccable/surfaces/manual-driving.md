# Manual-driving surface

Scope: compact continuous telemetry and live anatomical controller view in the native
Python/Pygame dashboard. Sources: `src/flydriver/viewer.py`, `brain_view.py`, `brain.py`,
`telemetry.py`, `probe.py`, and `sensing.py`. Mode: Operate.

The compact-display and approved live-brain requests in `PRODUCT.md` are the composition authority. Earlier
sketch/display-layout references remain historical context; the Nori screenshot informs
information density and continuous charts only. Preserve white surfaces, gray road, blue
telemetry, blossom-pink vehicle, and explicit Segoe UI regular/semibold Windows faces with
portable fallbacks. `DESIGN.md` records actual tokens and native measurements.

- **Task:** drive the attributed TUM Shanghai circuit, read actual car/network state, and reset or
  pause an attempt. The optional probe lets the user observe an untrained network while driving.
- **First view:** upper-left follow camera starts at the top edge, without a scene header or
  reference block; keyboard guidance follows beneath. The lower-left Circuit map uses 39% of
  stage width, retaining total/remaining distance, completion percentage, and passed/32 checkpoints.
  The remaining lower-middle region holds Fly brain / live 3D and a selected-cell inspector.
  Compact upper-right telemetry contains title, status, speed, lap times, steering, measured G,
  applied command, speed chart, and 17-ray clearance. Fly neural activity begins at nominal
  y=365 (previously y=679) and occupies most of the sidebar.
- **Hierarchy:** at 900 px height, speed is 42 px semibold, dashboard title 22 px semibold,
  neural heading 21 px semibold, lap times 20 px regular, and status/scales/legends/statistics
  12 px. Native type scales with height and retains a 12 px minimum.
- **Controls:** WASD/arrows drive; Space brakes; R resets; V toggles the scene sensor fan;
  P pauses/resumes; Esc quits. Drag the brain plot to orbit, scroll over it to zoom, click a 3D
  cell or all-neuron-grid cell to inspect, and press B to reset brain camera and selection.
  Focus loss pauses and clears held controls. Off-track and finish
  states wait for reset. Current/best timing belongs to the running session.
- **Manual input behavior:** progressive steering/braking samples at the fixed 30 Hz action rate.
  Held brake eases toward 55% pressure at full steering and can reach full pressure when straight.
  Brake release tapers to zero before held throttle returns. `--raw-inputs` bypasses these filters.
  Reset, pause, and focus loss clear pending filters. The command meter shows applied input.
- **Resizing:** default 1440 x 900, minimum 1000 x 700, persistent side-by-side panes; sidebar
  `max(360, round(width / 3))`. Preserve the 69% stage split, 24 px horizontal insets, and
  height-scaled coordinates. The lower region splits at `round(stage_width * .39)`; the brain
  region divides its own width 61% plot / 39% inspector. Keybinds, map metrics, and brain
  legend/interaction guidance retain their own footers.
- **Track orientation:** the overview and following cameras share a display rotation matching
  the [official Formula 1 Shanghai map](https://www.formula1.com/en/information/china-shanghai-interational-circuit-shanghai.7ESK3ZQ5DHqihx3DpPZKWL):
  the T13–T14 long back straight runs across the bottom heading left; the main straight rises
  toward T1. Track identity, source geometry, physics, sensors, checkpoints, and training are
  unchanged. This is an orientation change to the view, not a new circuit.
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
  Clicking pins the cell in the 3D inspector. Mean/RMS/peak, steer/pedal readout, and
  updates/reward/loss sit alongside. A rightmost column adds active count (`abs(a) > .05`),
  RMS change per decision, saturated count (`abs(a) > .95`), and zero-activity pre-tanh readout
  baselines S/P; missing baselines are explicit. Small channel
  legends use darker matching colors with at least 5.11:1 contrast on white; curve hues remain.
- **Live 3D brain:** real graph-bound FlyWire 783 positions show 251 selected somata plus five
  explicit anchor locations within 2,200 static reference somata. Blue/pink cell marks show
  signed activity, and rings show measured change per decision. A 100 µm central-depth scale
  bar follows zoom. Depth ordering and perspective support orbit inspection. Strongest directed
  final-round messages use effective controller weights multiplied by the preceding round's
  presynaptic activity; the view draws up to 56 overall and 20 incident to the inspected cell,
  with pre-to-post chevrons. Straight links are schematic and reference somata are not simulated.
- **Cell inspector:** real cell ID, type, predicted transmitter, side, soma/anchor location,
  current activity, and incoming/outgoing degrees remain visible together. Steer/pedal terms
  are exact baseline-relative contributions in pre-tanh logit units. The strongest absolute
  weighted encoder input supplies the current sensory-drive label and value. Missing terms are
  explicit. Hover temporarily inspects a 3D cell; clicking a 3D/grid cell pins it. Without a pin
  or hover, auto selection uses largest total absolute readout contribution, falling back to
  absolute activity. These readout terms are an engineering decomposition, not claims about
  biological cell function. No neuron morphologies or whole-brain simulation are shown.
- **Inactive fly truth:** omitting `NeuralTelemetry` gives `MANUAL / inactive`, all activity,
  propagation RMS, readout, and training statistics zero. Flat traces coincide at zero.
  Ordinary manual driving runs no controller inference or training. Teacher playback gives
  `TEACHER DRIVING / fly inactive` with the same zero activity; playback training metrics are zero.
- **Probe truth:** `play --probe` creates an untrained deterministic seed-7 controller in the
  runner. It observes the initial/reset state and every actual 30 Hz action result. The viewer
  labels it `PROBE / untrained / outputs not applied`; outputs never drive the car and no
  training occurs. Pausing or rendering the same state performs no inference or new sampling.
- **Snapshot boundary:** validated graph-bound `NeuralTelemetry` accepts `policy`, `training`,
  or `probe` mode; finite normalized final activity; optional three-round activity and two-action
  readout; and updates/reward/loss. Final-round activity must equal displayed activity. Optional
  finite immutable arrays also include `readout_contributions (n, 2)` paired with
  `readout_baseline (2,)`, `sensory_drive (n, 20)`, and `edge_messages (m,)` in adjacency nonzero
  order `(post, pre)`. Validation reconstructs the command as
  `tanh(baseline + contributions.sum(axis=0))`. The renderer checks graph identity, neuron
  shape, and message count and only displays supplied snapshots. Repeated draws and pausing
  add no decisions, activity deltas, or inferred messages.
- **Sensor and graph truth:** 17 road rays span the forward 180 degrees at 11.25-degree intervals
  to 180 m. Forward speed, lateral speed, and yaw rate complete the 20-input version-2 sensor
  contract. Graph: 256 real neurons, 7,305 directed connections, 251,332 underlying synapses.
- **Current visual evidence:** after the initial screenshot batch and one fix batch, the
  independent reviewer disposition is **SHIP**, with no material issues across
  `.impeccable/review/desktop.png`, `compact.png`, `minimum.png`, `inspected.png`,
  `terminal.png`, and `manual.png`. These exercise desktop, compact, minimum, selected-cell,
  ended-attempt, and inactive-manual views. This visual review does not establish a full test
  suite result, a trained driver, or biological functional validity. The graph and bundled
  checkpoint are unchanged by this display extension.
- **Historical continuous-telemetry evidence:** the earlier legend-contrast refinement's
  second/final visual pass confirmed
  `.impeccable/review/desktop.png` (1440 × 900), `compact.png` (1024 × 720),
  `minimum.png` (1000 × 700), `manual.png` and `terminal.png` (both 1440 × 900).
  All five passed without clipping.
  `docs/checkpoints/continuous-fly-telemetry.png` is the main screenshot: actual probe data
  from the actual environment driven by the QA helper, with no trained-driver claim.
  For that earlier increment, all 130 tests passed; 33 targeted tests passed after the contrast change;
  installed-wheel controller and plain/probe launch checks passed. Implementation CI passed
  (run 39736477043). Visual and test evidence cover different scopes. Local results are recorded
  in `docs/checkpoints/continuous-telemetry.md` and `continuous-telemetry-results.json`.

Keep car heading, terminal explanations, scale labels, brain inspector, and complete neural panel legible
at desktop, compact, and minimum sizes. This refinement does not establish a trained policy,
training success, replay controls, or checkpoint 6's full presentation/replay scope.
