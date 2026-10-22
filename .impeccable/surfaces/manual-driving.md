# Manual-driving surface

Scope: functional checkpoint 2, native Python/Pygame desktop. Source: `src/flydriver/viewer.py`.
The user supplied `docs/references/display-layout.png`; its larger simulation at left and
information sidebar at right are the confirmed composition. The user's later direction replaces
the reference's dark palette with white backgrounds, gray track, blue or blossom-pink accents,
and typography matching the portfolio. The renderer uses blue telemetry and sensor marks,
a blossom-pink car, and explicit Segoe UI regular/semibold faces on Windows, with portable
fallbacks. Exact tokens and implementation measurements are recorded in `DESIGN.md`.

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
- **Review evidence:** `.impeccable/review/desktop.png`, `compact.png`, and `terminal.png`
  show the updated light theme at desktop and compact sizes and an ended attempt. The independent
  review found the visible palette, type, car distinction, controls, and terminal subtitle
  acceptable at checkpoint-2 scope. Its remaining finding was stale palette/font documentation,
  reconciled in this update; final reviewer confirmation is separate. This records visual review
  evidence, not a claim that all checkpoint tests passed.

Maintain car heading readability against road and rays, status explanations without subtitle
overlap, and legible sidebar controls at compact desktop sizes. Preserve the confirmed light
palette and portfolio-related type while keeping later policy/replay presentation out of this scope.
