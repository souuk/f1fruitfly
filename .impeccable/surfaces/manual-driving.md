# Manual-driving surface

Scope: functional checkpoint 2, native Python/Pygame desktop. Source: `src/flydriver/viewer.py`.
The user supplied `docs/references/display-layout.png`; its larger simulation at left and dark
information sidebar at right are the confirmed composition. Other visual choices are extracted
implementation defaults; see `DESIGN.md`.

- **Task:** drive the schematic Shanghai circuit, read the car's state, and reset or pause an attempt.
- **First view:** circuit heading and manual-driving subtitle; follow camera above overview at
  left; status, speed, lap times, progress, inputs, history, clearance, and controls at right.
- **Controls:** WASD/arrows drive; Space brakes; R resets; V toggles the scene sensor fan;
  P pauses/resumes; Esc quits. Focus loss pauses and clears held controls. Off-track and finish
  states wait for reset. Current and best timing are session values.
- **Resizing:** default 1440 × 900, minimum 1000 × 700, persistent side-by-side panes.
- **Truth boundary:** show actual manual state and measured telemetry. No trained policy,
  network activity, replay controls, or training history is implemented on this surface. The
  current foundation does not fulfill checkpoint 6's final presentation/replay scope.
- **Reviewed evidence:** `.impeccable/review/desktop.png` and `compact.png`. The reviewer
  resolved the car-distinction and terminal-subtitle-overlap findings and accepted this surface
  at checkpoint-2 scope. This is visual acceptance, not a claim that all checkpoint tests passed.

Maintain car heading readability against road and rays, status explanations without subtitle
overlap, and legible sidebar controls at compact desktop sizes. Do not promote these defaults
to a final user-approved brand identity.
