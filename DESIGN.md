---
name: F1 Fruit Fly
description: Native Pygame driving simulation with measured telemetry.
colors:
  ground: "#182722"
  panel: "#0f1917"
  road: "#353d3e"
  ink: "#e2eae4"
  muted: "#a4baaf"
  rule: "#344c40"
  mint: "#67e0b7"
  amber: "#efc376"
  red: "#f9867a"
typography:
  display:
    fontFamily: "Segoe UI, DejaVu Sans"
    fontSize: "74px"
    fontWeight: 700
  headline:
    fontFamily: "Segoe UI, DejaVu Sans"
    fontSize: "32px"
    fontWeight: 700
  title:
    fontFamily: "Segoe UI, DejaVu Sans"
    fontSize: "25px"
    fontWeight: 700
  body:
    fontFamily: "Segoe UI, DejaVu Sans"
    fontSize: "18px"
    fontWeight: 400
  label:
    fontFamily: "Segoe UI, DejaVu Sans"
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
    backgroundColor: "{colors.mint}"
  progress-pending:
    backgroundColor: "{colors.rule}"
---

# Design System: F1 Fruit Fly

## Overview

This records the functional checkpoint-2 manual-driving surface in `src/flydriver/viewer.py`.
It is a native desktop Python/Pygame application. Dark green surfaces, direct geometric marks,
and a large speed readout keep the road and measured driving state readable.

The user's confirmed visual requirement is the larger simulation at left with a dark information
sidebar at right, following `docs/references/display-layout.png`. The palette, type choices,
measurements, and camera arrangement below are current implementation defaults, not separately
confirmed user preferences. No creative metaphor or broader brand identity has been chosen.

**Key Characteristics:**
- Larger driving stage and persistent telemetry sidebar.
- Flat, dark surfaces with mint data marks and an amber vehicle.
- Numeric state, timing, and keyboard guidance available together.
- Actual manual-driving telemetry; policy and neural displays remain later work.

## Colors

The palette uses green-tinted neutrals with three functional accents; frontmatter records the
shared RGB constants from the renderer as hex values.

### Primary
- **Mint:** live telemetry, passed gates, ray endpoints, overview position, and valid completion.

### Secondary
- **Amber:** car body, paused state, and short road-clearance readings.

### Tertiary
- **Red:** braking input and an ended invalid attempt.

### Neutral
- **Ground / Panel / Road:** distinguish the world, information surface, and drivable area.
- **Ink / Muted / Rule:** main text and front wing; supporting text and road edges; separators,
  unpassed gates, and meter tracks.

**The Measured State Rule.** Status text accompanies state colors; charts represent actual
simulation data rather than decorative activity.

## Typography

Pygame requests `Segoe UI,DejaVu Sans` through `pygame.font.SysFont`; installed-font resolution
is platform-dependent. The frontmatter sizes are nominal values at the reference height (900 px).
Rendered sizes are rounded after multiplying by `height / 900`, with a minimum of 12 px.

Speed uses the display role; Shanghai uses headline; Driver telemetry uses title. Timing uses
regular 27 px. Section labels use 16–19 px; status/subtitle use 15 px; support text uses 12–14 px.
Bold is limited to speed and the two principal headings. Line positions are explicitly placed,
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
establish separation. The car's amber body, dark wheels/cockpit, light front wing, and mint rear
wing distinguish its heading against the road and sensor fan.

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
- **Progress:** percentage, 32 ordered gate segments, and passed count. Passed gates use mint;
  remaining gates use rule.
- **Input meters:** centered signed steering and throttle/brake tracks; mint for steering and
  throttle, red for braking. Tracks are 5 px thick in the current renderer.
- **Speed history:** up to 360 distinct simulation-tick samples, a 0–310 km/h display scale,
  and a 2 px mint line. A reset clears history; drawing alone does not add samples.
- **Road clearance:** nine bars in right-to-left ray order, right 90° / front / left 90° labels,
  a 180 m display scale, and amber readings at 10 m or below.
- **Keyboard guidance:** WASD/arrows drive; Space brakes; R resets; V toggles scene sensors;
  P pauses; Esc quits. Focus loss clears held keys and pauses. Ended attempts wait for reset.
  These are keyboard actions, not clickable widgets with hover or focus styles.

## Do's and Don'ts

### Do:
- **Do** preserve the user's larger-left simulation and dark-right information composition.
- **Do** pair state colors with readable text and show measured simulation values.
- **Do** check the authored car and terminal subtitle at desktop and compact window sizes.

### Don't:
- **Don't** present checkpoint-2 manual telemetry as trained policy or neural activity.
- **Don't** treat native keyboard guidance as evidence of a web button or form system.
- **Don't** treat current implementation defaults as a user-approved final presentation identity.
