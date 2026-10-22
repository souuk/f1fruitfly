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
typography:
  display:
    fontFamily: "Segoe UI, DejaVu Sans, Liberation Sans, Arial"
    fontSize: "74px"
    fontWeight: 600
  headline:
    fontFamily: "Segoe UI, DejaVu Sans, Liberation Sans, Arial"
    fontSize: "32px"
    fontWeight: 600
  title:
    fontFamily: "Segoe UI, DejaVu Sans, Liberation Sans, Arial"
    fontSize: "25px"
    fontWeight: 600
  body:
    fontFamily: "Segoe UI, DejaVu Sans, Liberation Sans, Arial"
    fontSize: "18px"
    fontWeight: 400
  label:
    fontFamily: "Segoe UI, DejaVu Sans, Liberation Sans, Arial"
    fontSize: "13px"
    fontWeight: 400
spacing:
  scene-inset: "24px"
  panel-inset: "28px"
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

This records the user-sketch dashboard extension in `src/flydriver/viewer.py`.
It is a native desktop Python/Pygame application. White surfaces, gray road geometry, blue
telemetry, and a blossom-pink vehicle make driving state clear against a quiet background.

The user's `docs/references/dashboard-sketch.png` governs the current composition at the
existing GUI scale. `docs/references/display-layout.png` remains historical context. The approved
light palette and portfolio-related Segoe UI regular/semibold typography remain in force.
No new visual world or creative metaphor has been chosen.

**Key Characteristics:**
- Larger driving stage and persistent telemetry sidebar.
- Flat white surfaces with gray track, blue data marks, and a blossom-pink vehicle.
- Portfolio-related Segoe UI regular text and semibold principal headings.
- Numeric state, timing, and keyboard guidance available together.
- Actual manual-driving telemetry and an explicitly inactive, zeroed manual neural panel.
- All-neuron activity may be supplied by a validated external policy/training snapshot.

## Colors

The palette pairs portfolio-related white and dark neutral text with blue telemetry and a
blossom-pink car; frontmatter records the renderer's shared RGB constants as hex values.

### Primary
- **Blue:** live telemetry, positive neural activity, ray endpoints, ready/running state, and valid completion.
- **Sensor Line:** quieter blue rays keep the nine-ray fan distinct from telemetry marks.

### Secondary
- **Blossom:** the car body, its circuit-overview position marker, and negative neural activity.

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

Speed uses the display role; Racetrack scene uses headline; F1 Fruitfly Shanghai uses title. Timing uses
regular 27 px. Section labels use 16–19 px; status/subtitle use 15 px; support text uses 12–14 px.
Semibold is limited to speed and the two principal headings. Line positions are explicitly placed,
not governed by a browser line-height or letter-spacing scale.

## Layout

The default window is 1440 × 900; the minimum is 1000 × 700. The sidebar width is
`max(360, round(width / 3))`; the left stage occupies the remainder. Both panes stay side by side
when resized. Vertical positions and font sizes scale with height; horizontal insets remain fixed.

The left header ends at nominal y=100. The total upper-stage split remains at 69% of window
height. Its follow-camera scene ends 56 scaled pixels before that split to reserve two keyboard
guidance lines. The lower Circuit map begins after a nominal 34 px label strip and reserves a
56 scaled pixel footer for distance and progress. The follow view looks 28 m ahead of the car
and expands its span with speed. The overview fits the full circuit.

The sidebar uses the panel inset on both sides. Its upper section contains F1 Fruitfly Shanghai,
status, speed, current/best lap, steering angle and meter, measured acceleration in G, the
throttle/brake command meter, speed graph, and nine-ray road clearance. A thin rule at nominal
y=664 separates the lower Fly neural activity panel, whose title begins at y=679, heatmap and
history at y=731, and training metrics footer at y=880. Compact evidence is 1024 × 720;
minimum evidence is 1000 × 700. This is desktop resizing, not a mobile breakpoint.

## Elevation & Depth

There are no shadows. Flat surface colors, thin rules, road boundaries, and clipped scene panes
establish separation. The car's blossom-pink body, dark tires/cockpit/front wing, and white rear
wing distinguish its heading against the gray road and blue sensor fan.

## Shapes

Panels, gates, meters, and histograms are square-edged geometric marks. The car is an authored
top-down polygon in world units; its proportions correspond to collision geometry: the AMR24
reference uses 3.6 m wheelbase, 2.0 m width, and estimated 5.6 m length. The overview
uses a small circular position marker. There is no rounded-card or button system to inherit.

## Components

- **Driving stage:** upper-left Racetrack scene with keybind footer; lower-left Circuit map;
  track, start line, car, and optional
  nine-ray fan. Geometry and clipping are rendered with Pygame, not bitmap assets.
- **Status and timing:** ready, running, paused, invalid attempt, and valid completion states.
  Terminal explanations replace the subtitle. Unavailable times use `--:--.---`; measured times
  use `MM:SS.mmm`. Best time persists within the running manual session.
- **Map footer:** total/remaining distance in km, completion percentage, passed/32 checkpoint
  count, and road width in meters. Progress belongs here rather than in a sidebar gate bar.
- **Input meters:** centered signed steering and throttle/brake tracks; blue for steering and
  throttle, red for braking. Steering shows measured degrees; acceleration shows measured G,
  while the labeled throttle/brake meter shows the command. Tracks are 5 px thick.
- **Speed graph:** up to 360 distinct simulation-tick samples, a 0–370 km/h display scale,
  and a 2 px blue line. A reset clears history; drawing alone does not add samples.
- **Road clearance:** nine bars in right-to-left ray order, right 90° / front / left 90° labels,
  a 180 m display scale, and warning-colored readings at 10 m or below.
- **Fly neural activity:** all 256 neurons appear in a 16 × 16 heatmap beside per-neuron history
  traces, with up to 120 snapshots and a −1 to +1 range. Positive values blend toward blue;
  negative values blend toward blossom. Hovering a cell shows its real neuron ID and signed
  value. Mean, peak magnitude, updates, reward, and loss are explicit values. With no snapshot,
  the label is `MANUAL / 256 neurons / inactive`; every activity and neural metric is zero,
  with coincident flat history traces. The renderer performs no inference or training.
- **Snapshot boundary:** a future runner may pass `NeuralTelemetry` with graph identity,
  finite normalized activity in the graph's neuron order, mode `policy` or `training`, and
  updates/reward/loss. The viewer checks graph identity and vector shape. Diagnostic controller
  activity is untrained evidence, not a learned-driver or successful-training claim.
- **Keyboard guidance:** WASD/arrows drive; Space brakes; R resets; V toggles scene sensors;
  P pauses; Esc quits. Focus loss clears held keys and pauses. Ended attempts wait for reset.
  Manual inputs now use progressive steering and braking with automatic trail-braking;
  `--raw-inputs` restores immediate keyboard commands. The existing meter shows the actual
  applied throttle/brake command after assistance. Reset, pause, and focus loss clear input filters.
  These are keyboard actions, not clickable widgets with hover or focus styles.

## Do's and Don'ts

### Do:
- **Do** preserve the user's dashboard sketch, larger-left simulation, and right-hand information composition.
- **Do** use white surfaces, a gray track, blue telemetry, and a blossom-pink vehicle.
- **Do** use explicit Segoe UI regular and semibold faces on Windows.
- **Do** pair state colors with readable text and show measured simulation values.
- **Do** check the authored car, terminal subtitle, and all-neuron panel at desktop, compact, and minimum window sizes.

### Don't:
- **Don't** present manual zero values or untrained controller diagnostics as learned driving or training success.
- **Don't** treat native keyboard guidance as evidence of a web button or form system.
- **Don't** replace the confirmed light palette with the reference image's former dark palette.
