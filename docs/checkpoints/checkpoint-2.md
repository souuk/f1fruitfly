# Checkpoint 2: Shanghai manual driving

Status: implementation in progress.

## Refinement

- Trace the earlier user-supplied Shanghai diagram into periodic centripetal Catmull-Rom curves,
  resample by distance, and scale the schematic to a nominal 5,451 m. This is approximate geometry,
  with a constant simplified road width; it is not a surveyed circuit or realistic F1 timing model.
- World coordinates use meters and y-up. Positive steering turns left. Physics advances at
  120 Hz, with four substeps per 30 Hz Gymnasium action; rendering does not advance physics.
- Use a simplified bicycle model with acceleration, braking, drag, gradual steering, bounded
  lateral acceleration, and lateral slip. Braking stops the vehicle rather than engaging reverse.
- Nine rays run from -90 to +90 degrees relative to heading. Observations contain those normalized
  distances, normalized forward speed, signed lateral velocity, and signed yaw rate, in that order.
- Actions remain `[steering, signed_throttle_brake]`, each in `[-1, 1]`.
- A lap starts on a forward start-line crossing and finishes after all ordered gates and the next
  forward start crossing. Whole-car boundary violations, wrong-direction crossings, skipped gates,
  and discontinuous movement invalidate attempts. Progress rewards use a high-water mark.
- Keyboard controls: arrows/WASD, Space brake, R reset, S sensors when not using WASD braking
  (use V as the unambiguous sensor toggle), P pause, Esc quit. Losing window focus pauses and clears
  held controls. Off-track/finish states wait for reset.
- Keep the user's larger-left simulation / dark-right telemetry layout. Show a circuit overview
  plus a follow-camera driving view, live speed/inputs/rays, and timing. This is a functional
  foundation for checkpoint 6, not a substitute for later policy and neural visualization.

## Acceptance

Pending: deterministic trajectory, Gymnasium contract, grip/braking checks, road sensing,
lap validity/shortcut checks, physical complete-lap exercise, keyboard/event checks, packaged
headless rendering, and visual inspection at desktop and compact window sizes.
