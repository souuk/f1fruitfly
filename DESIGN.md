---
name: F1 Fruit Fly
description: Native Pygame driving simulation with measured telemetry.
colors:
  ground: "#ffffff"
  panel: "#ffffff"
  road: "#cacdd0"
  road-edge: "#777d82"
  ink: "#202020"
  muted: "#686868"
  rule: "#d7d7d7"
  blue: "#006fa6"
  blossom: "#da6796"
  sensor-line: "#5a8fad"
  warning: "#915f10"
  red: "#b83745"
  neural-zero: "#eeeeee"
  trace-teal: "#248778"
  trace-purple: "#9170b9"
  trace-ochre: "#b47f30"
  trace-slate: "#556e8b"
  trace-text-blue: "#005781"
  trace-text-blossom: "#aa5075"
  trace-text-teal: "#1c695e"
  trace-text-purple: "#715790"
  trace-text-ochre: "#8c6325"
  trace-text-slate: "#42566c"
typography:
  display:
    fontFamily: "Segoe UI, DejaVu Sans, Liberation Sans, Arial"
    fontSize: "42px"
    fontWeight: 600
  headline:
    fontFamily: "Segoe UI, DejaVu Sans, Liberation Sans, Arial"
    fontSize: "21px"
    fontWeight: 600
  title:
    fontFamily: "Segoe UI, DejaVu Sans, Liberation Sans, Arial"
    fontSize: "22px"
    fontWeight: 600
  body:
    fontFamily: "Segoe UI, DejaVu Sans, Liberation Sans, Arial"
    fontSize: "14px"
    fontWeight: 400
  label:
    fontFamily: "Segoe UI, DejaVu Sans, Liberation Sans, Arial"
    fontSize: "12px"
    fontWeight: 400
spacing:
  scene-inset: "24px"
  panel-inset: "24px"
components:
  telemetry-panel:
    backgroundColor: "{colors.panel}"
    textColor: "{colors.ink}"
  speed-readout:
    textColor: "{colors.ink}"
    typography: "{typography.display}"
  map-footer:
    textColor: "{colors.muted}"
  neural-cell-zero:
    backgroundColor: "{colors.neural-zero}"
  neural-cell-positive:
    backgroundColor: "{colors.blue}"
  neural-cell-negative:
    backgroundColor: "{colors.blossom}"
---

# Design System: F1 Fruit Fly

## Overview

This records the compact continuous-telemetry dashboard in `src/flydriver/viewer.py`.
It is a native desktop Python/Pygame application. White surfaces, gray road geometry, blue
telemetry, and a blossom-pink vehicle make driving state clear against a quiet background.

The latest compact-display request in `PRODUCT.md` governs the composition: a larger driving
stage on the left and compact driving telemetry above a dominant neural panel on the right.
The earlier dashboard sketch and display-layout reference are historical context. The Nori
screenshot informs information density and continuous charts only. Preserve the approved light
palette and portfolio-related Segoe UI regular/semibold typography.

**Key Characteristics:**
- Larger driving stage and persistent telemetry sidebar.
- Flat white surfaces with gray track, blue data marks, and a blossom-pink vehicle.
- Portfolio-related Segoe UI regular text and semibold principal headings.
- Numeric state, timing, and keyboard guidance available together.
- Actual manual-driving telemetry and an explicitly inactive, zeroed manual neural panel.
- Six measured continuous neuron traces, three optional propagation-RMS curves, and all-neuron amplitude map.
- Optional untrained probe observes real sensors while the user retains driving control.

## Colors

The palette pairs portfolio-related white and dark neutral text with blue telemetry and a
blossom-pink car; frontmatter records the renderer's shared RGB constants as hex values.

### Primary
- **Blue:** live telemetry, positive neural activity, ray endpoints, ready/running state, and valid completion.
- **Sensor Line:** quieter blue rays keep the 17-ray fan distinct from telemetry marks.

### Secondary
- **Blossom:** the car body, its circuit-overview position marker, and negative neural activity.
- **Trace Teal / Purple / Ochre / Slate:** additional continuous channels alongside blue and blossom.
  Channel legends use the corresponding darker trace-text tokens, whose white-background contrast
  is at least 5.11:1; curve hues remain unchanged.

### Tertiary
- **Warning:** paused state and road-clearance readings at 10 m or below.
- **Red:** braking input and an ended invalid attempt.

### Neutral
- **Ground / Panel:** white scene and information surfaces; rules and composition separate panes.
- **Road / Road Edge:** gray drivable area with darker boundaries.
- **Ink:** main text, tires, cockpit, front wing, and dark start-line checks.
- **Muted:** supporting text and input-meter center marks.
- **Rule:** separators, meter tracks, chart baselines, and overview sector markers.
- **Neural Zero:** zero-valued heatmap cells; interpolate toward blue or blossom by activity magnitude.

**The Measured State Rule.** Status text accompanies state colors; charts represent actual
simulation data rather than decorative activity.

## Typography

On Windows, Pygame loads `segoeui.ttf` for regular text and `seguisb.ttf` for semibold directly
from the Windows Fonts directory. Explicit faces avoid `SysFont` selecting Segoe UI Light.
When these files are unavailable, `SysFont` requests DejaVu Sans, Liberation Sans, then Arial;
the fallback's bold face and installed-font resolution are platform-dependent. The frontmatter
records the Windows regular (400) and semibold (600) roles, with nominal sizes at the reference
height (900 px).
Rendered sizes are rounded after multiplying by `height / 900`, with a minimum of 12 px.

Speed uses the 42 px display role; Fly neural activity uses the 21 px headline role;
F1 Fruitfly Shanghai uses the 22 px title role. Lap times use regular 20 px. Driving labels use
13–14 px; neural chart titles use 14–15 px; status, scales, legends, and statistics use 12 px.
Keybinds use 13 px, the map title 16 px, and its distance/progress lines 14/13 px.
Semibold is limited to speed and the two principal headings. Line positions are explicitly placed,
not governed by a browser line-height or letter-spacing scale.

## Layout

The default window is 1440 × 900; the minimum is 1000 × 700. The sidebar width is
`max(360, round(width / 3))`; the left stage occupies the remainder. Both panes stay side by side
when resized. Vertical positions and font sizes scale with height; horizontal insets remain fixed.

The follow-camera scene begins at the top edge with no racetrack header or reference block.
The total upper-stage split remains at 69% of window height. Its scene ends 56 scaled pixels
before that split to reserve two keyboard
guidance lines. The lower Circuit map begins after a nominal 34 px label strip and reserves a
56 scaled pixel footer for distance and progress. The follow view looks 28 m ahead of the car
and expands its span with speed. The overview fits the full circuit.

The sidebar uses a 24 px inset on both sides. Its upper section contains F1 Fruitfly Shanghai,
status, speed, current/best lap, steering angle and meter, measured acceleration in G, the
throttle/brake command meter, speed graph, and 17-ray road clearance. A thin rule at nominal
y=358 separates the Fly neural activity panel, whose title begins at y=365 rather than the
earlier y=679. Mode and graph summary sit at y=397/418, trace chart at y=471–567 with two
legend rows beneath, propagation chart at y=648–691, amplitude-map label at y=708, and map
at y=733. Mean/RMS/peak, readout, and training statistics sit beside the map from y=728.
Compact evidence is 1024 × 720;
minimum evidence is 1000 × 700. This is desktop resizing, not a mobile breakpoint.

## Elevation & Depth

There are no shadows. Flat surface colors, thin rules, road boundaries, and clipped scene panes
establish separation. The car's blossom-pink body, dark tires/cockpit/front wing, and white rear
wing distinguish its heading against the gray road and blue sensor fan.

## Shapes

Panels, gates, meters, clearance bars, and amplitude-map cells are square-edged geometric marks. The car is an authored
top-down polygon in world units; its proportions correspond to collision geometry: the AMR24
reference uses 3.6 m wheelbase, 2.0 m width, and estimated 5.6 m length. The overview
uses a small circular position marker. There is no rounded-card or button system to inherit.

## Components

- **Driving stage:** upper-left follow-camera scene with keybind footer; lower-left Circuit map;
  track, start line, car, and optional
  17-ray fan. Geometry and clipping are rendered with Pygame, not bitmap assets.
- **Status and timing:** ready, running, paused, invalid attempt, and valid completion states.
  Terminal explanations appear in the sidebar status. Unavailable times use `--:--.---`; measured times
  use `MM:SS.mmm`. Best time persists within the running manual session.
- **Map footer:** total/remaining distance in km, completion percentage, and passed/32 checkpoint
  count. The road-width label is removed. Progress belongs here rather than in a sidebar gate bar.
- **Input meters:** centered signed steering and throttle/brake tracks; blue for steering and
  throttle, red for braking. Steering shows measured degrees; acceleration shows measured G,
  while the labeled throttle/brake meter shows the command. Tracks are 4 px thick.
- **Speed graph:** up to 360 distinct simulation-tick samples, a 0–370 km/h display scale,
  and a 1 px blue line. A reset clears history; drawing the same simulation tick adds no samples.
- **Road clearance:** 17 bars in right-to-left ray order, a `17 rays / 180 m` label, and
  warning-colored readings at 10 m or below. Rays cover 180° at 11.25° intervals. Together
  with forward speed, lateral speed, and yaw rate they form the 20-input version-2 contract.
- **Continuous activity:** six actual neuron histories use labeled automatic limits with
  padding, up to 360 stored snapshots, and current-value legends. During the first 14 snapshots,
  channels follow largest current absolute activity. At the 15th nonmanual snapshot, the six
  neurons with highest temporal variance are selected and kept stable until reset or mode change;
  displayed channels are ordered by neuron index. Three propagation RMS histories have a
  zero baseline and labeled automatic ceiling when round activity is supplied; otherwise they
  explicitly read `Not supplied`. Curves and scales preserve measured values.
- **All-neuron map:** all 256 neurons appear in a 16 × 16 continuous amplitude map, with its
  own labeled symmetric scale at 110% of current peak magnitude (±1 for all-zero activity).
  Zero is light gray; signed magnitude blends toward blue or blossom. Hover reveals the
  ordinal, real neuron ID, and signed value. Mean, RMS, peak absolute activity, steer/pedal
  readout, updates, reward, and loss sit alongside. Missing readout is explicit.
- **Manual truth:** no snapshot gives `MANUAL / inactive`, with a separate graph summary
  (`256 neurons / 7,305 links / 20 inputs`). Every activity, RMS, readout, and training value
  is zero; histories coincide at zero. The biological graph contains 251,332 underlying synapses.
- **Snapshot boundary:** validated `NeuralTelemetry` carries graph identity, finite normalized
  activity in graph neuron order, mode `policy`, `training`, or `probe`, updates/reward/loss,
  and optional three-round activity and two-action readout. The last round equals displayed
  activity. The viewer checks graph identity and vector shape; rendering performs no inference
  or training and repeated draws do not invent telemetry samples.
- **Probe boundary:** `play --probe` creates a deterministic seed-7 untrained controller in the
  runner. It observes the initial/reset observation and every actual 30 Hz action result.
  Its measured activity, propagation RMS, and readout are shown under
  `PROBE / untrained / outputs not applied`. Outputs never control the car; no training occurs.
- **Keyboard guidance:** WASD/arrows drive; Space brakes; R resets; V toggles scene sensors;
  P pauses; Esc quits. Focus loss clears held keys and pauses. Ended attempts wait for reset.
  Manual inputs now use progressive steering and braking with automatic trail-braking;
  `--raw-inputs` restores immediate keyboard commands. The existing meter shows the actual
  applied throttle/brake command after assistance. Reset, pause, and focus loss clear input filters.
  These are keyboard actions, not clickable widgets with hover or focus styles.

## Do's and Don'ts

### Do:
- **Do** follow the latest compact-display request, larger-left simulation, and dominant neural sidebar.
- **Do** use white surfaces, a gray track, blue telemetry, and a blossom-pink vehicle.
- **Do** use explicit Segoe UI regular and semibold faces on Windows.
- **Do** pair state colors with readable text and show measured simulation values.
- **Do** retain readable dark channel legends and labeled automatic amplitude scales.
- **Do** check the authored car, terminal status, and all-neuron panel at desktop, compact, and minimum window sizes.

### Don't:
- **Don't** present manual zero values or untrained controller diagnostics as learned driving or training success.
- **Don't** treat native keyboard guidance as evidence of a web button or form system.
- **Don't** replace the confirmed light palette with the reference image's former dark palette.
