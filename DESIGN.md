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
  progress-passed:
    backgroundColor: "{colors.blue}"
  progress-pending:
    backgroundColor: "{colors.rule}"
---

# Design System: F1 Fruit Fly

## Overview

This records the functional checkpoint-2 manual-driving surface in `src/flydriver/viewer.py`.
It is a native desktop Python/Pygame application. White surfaces, gray road geometry, blue
telemetry, and a blossom-pink vehicle make driving state clear against a quiet background.

The user's confirmed direction preserves the larger simulation at left and information sidebar
at right from `docs/references/display-layout.png`, with a light palette and typography matching
the portfolio. The native implementation uses Segoe UI regular and semibold to follow that
portfolio's Segoe UI Variable/Segoe UI typography. Camera arrangement and exact measurements
remain implementation choices. No creative metaphor has been chosen.

**Key Characteristics:**
- Larger driving stage and persistent telemetry sidebar.
- Flat white surfaces with gray track, blue data marks, and a blossom-pink vehicle.
- Portfolio-related Segoe UI regular text and semibold principal headings.
- Numeric state, timing, and keyboard guidance available together.
- Actual manual-driving telemetry; policy and neural displays remain later work.

## Colors

The palette pairs portfolio-related white and dark neutral text with blue telemetry and a
blossom-pink car; frontmatter records the renderer's shared RGB constants as hex values.

### Primary
- **Blue:** live telemetry, passed gates, ray endpoints, ready/running state, and valid completion.
- **Sensor Line:** quieter blue rays keep the nine-ray fan distinct from telemetry marks.

### Secondary
- **Blossom:** the car body and its circuit-overview position marker.

### Tertiary
- **Warning:** paused state and road-clearance readings at 10 m or below.
- **Red:** braking input and an ended invalid attempt.

### Neutral
- **Ground / Panel:** white scene and information surfaces; rules and composition separate panes.
- **Road / Road Edge:** gray drivable area with darker boundaries.
- **Ink:** main text, tires, cockpit, front wing, and dark start-line checks.
- **Muted:** supporting text and input-meter center marks.
- **Rule:** separators, unpassed gates, meter tracks, chart baseline, and overview sector markers.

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

Speed uses the display role; Shanghai uses headline; Driver telemetry uses title. Timing uses
regular 27 px. Section labels use 16–19 px; status/subtitle use 15 px; support text uses 12–14 px.
Semibold is limited to speed and the two principal headings. Line positions are explicitly placed,
not governed by a browser line-height or letter-spacing scale.

## Layout

The default window is 1440 × 900; the minimum is 1000 × 700. The sidebar width is
`max(360, round(width / 3))`; the left stage occupies the remainder. Both panes stay side by side
when resized. Vertical positions and font sizes scale with height; horizontal insets remain fixed.

The left header ends at nominal y=100. The follow-camera view extends to 69% of window height;
the lower circuit overview begins after a nominal 34 px label strip. The follow view looks 28 m
ahead of the car and expands its span with speed. The overview fits the full circuit.

The sidebar uses the panel inset on both sides. Its order is heading/status, speed, lap times,
progress, steering and longitudinal input, speed history, road clearance, then keyboard guidance.
The current compact evidence is 1024 × 720; this is desktop resizing, not a mobile breakpoint.

## Elevation & Depth

There are no shadows. Flat surface colors, thin rules, road boundaries, and clipped scene panes
establish separation. The car's blossom-pink body, dark tires/cockpit/front wing, and white rear
wing distinguish its heading against the gray road and blue sensor fan.

## Shapes

Panels, gates, meters, and histograms are square-edged geometric marks. The car is an authored
top-down polygon in world units; its proportions correspond to collision geometry. The overview
uses a small circular position marker. There is no rounded-card or button system to inherit.

## Components

- **Driving stage:** follow camera plus circuit overview; track, start line, car, and optional
  nine-ray fan. Geometry and clipping are rendered with Pygame, not bitmap assets.
- **Status and timing:** ready, running, paused, invalid attempt, and valid completion states.
  Terminal explanations replace the subtitle. Unavailable times use `--:--.---`; measured times
  use `MM:SS.mmm`. Best time persists within the running manual session.
- **Progress:** percentage, 32 ordered gate segments, and passed count. Passed gates use blue;
  remaining gates use rule.
- **Input meters:** centered signed steering and throttle/brake tracks; blue for steering and
  throttle, red for braking. Tracks are 5 px thick in the current renderer.
- **Speed history:** up to 360 distinct simulation-tick samples, a 0–310 km/h display scale,
  and a 2 px blue line. A reset clears history; drawing alone does not add samples.
- **Road clearance:** nine bars in right-to-left ray order, right 90° / front / left 90° labels,
  a 180 m display scale, and warning-colored readings at 10 m or below.
- **Keyboard guidance:** WASD/arrows drive; Space brakes; R resets; V toggles scene sensors;
  P pauses; Esc quits. Focus loss clears held keys and pauses. Ended attempts wait for reset.
  These are keyboard actions, not clickable widgets with hover or focus styles.

## Do's and Don'ts

### Do:
- **Do** preserve the user's larger-left simulation and right-hand information composition.
- **Do** use white surfaces, a gray track, blue telemetry, and a blossom-pink vehicle.
- **Do** use explicit Segoe UI regular and semibold faces on Windows.
- **Do** pair state colors with readable text and show measured simulation values.
- **Do** check the authored car and terminal subtitle at desktop and compact window sizes.

### Don't:
- **Don't** present checkpoint-2 manual telemetry as trained policy or neural activity.
- **Don't** treat native keyboard guidance as evidence of a web button or form system.
- **Don't** replace the confirmed light palette with the reference image's former dark palette.
