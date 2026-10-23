# Checkpoint 2: Shanghai manual driving

Historical checkpoint documentation. Current commands and measurements use only the
updated Shanghai circuit; see [current status](current-shanghai-only.md). Removed
executable artifacts and old-road result files remain available in prior Git branches.

Status: **complete**. Checkpoint 3 has not started.

This records initial checkpoint acceptance. The later [handling and theme update](handling-update.md)
replaces the original fixed grip, dark palette, and initial font loading. Initial measurements below
remain historical evidence; the update records current behavior and checks.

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
- Keyboard controls: arrows/WASD, Space brake, R reset, V sensors, P pause, Esc quit.
  Losing window focus pauses and clears
  held controls. Off-track/finish states wait for reset.
- Keep the user's larger-left simulation / right-side telemetry layout. Show a circuit overview
  plus a follow-camera driving view, live speed/inputs/rays, and timing. This is a functional
  foundation for checkpoint 6, not a substitute for later policy and neural visualization.

## Acceptance

- **81 tests passed locally**, including checkpoint 1 regressions and the full-source extraction test.
- Gymnasium's environment checker passes; 12 finite, normalized float32 observations and two bounded
  actions retain the controller's existing dimensional contract.
- Identical actions and seeds reproduce identical trajectories. Rendering does not advance physics.
- Partial throttle can start from rest; braking stops without reverse; drag slows the car and grip
  bounds cornering acceleration. Positive steering means left relative to the car.
- Ray distances match known road edges. Whole-body collision detection catches a car whose center
  is still inside the road. A prepared Shapely corridor handles tight hairpin offsets consistently.
- Ordered forward crossings complete a lap exactly once. Reverse crossings, skipped gates, teleporting,
  and start-line crossings outside the gate cannot complete a lap. Oscillation cannot earn progress twice.
- A deterministic feasibility fixture drove the actual Shanghai environment through ordinary actions,
  completing all 32 gates with a valid lap of approximately **287.791 simulation seconds**. No state
  teleporting was used. This fixture has privileged geometric access and is not a learned policy.
- Synthetic keyboard events drive and brake the real environment. Focus loss clears input and pauses;
  R, V, P, and Esc have dedicated actions. Time limits truncate rather than count as a finish.
- Desktop (1440 × 900), compact (1024 × 720), and terminal-state captures were inspected. The independent
  visual reviewer scored both requested fixes resolved: distinguishable amber car and non-overlapping
  end-reason text. That scoped verdict is `ship`; final portfolio presentation remains checkpoint 6.
- Built-wheel installation and offscreen driving verify that the track asset and rendering code ship
  with the package. No raw biological data is needed for manual driving.

## Measurements and implementation notes

The diagram produces 1,816 centerline samples and 4,370 road-boundary segments. Baseline local
measurements on the i5-12600KF were approximately **537 stationary headless environment actions/s**
and **5.84 ms median offscreen frame draw time**. Clipping fill geometry before Pygame scan conversion
reduced drawing from approximately 52 ms, preserving the reviewed view (identical desktop camera
pixels; a small raster-boundary rounding difference at compact size).

These are isolated physics/sensing and software-render measurements. They do not measure real
input latency or predict PPO training speed. Frame presentation can vary with desktop load.
Machine-readable evidence is in [checkpoint-2-results.json](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/checkpoint-2-results.json).

## Public interfaces and handoff

- `python -m flydriver play` starts keyboard driving. Headless operation requires `--frames`;
  optional `--screenshot` saves the final frame.
- `DrivingEnv` implements `reset`, `step`, `render`, and `close`. The default is headless;
  `rgb_array` produces an H×W×3 uint8 image. After completion or failure, callers must reset.
- Observation order: rays from -90° (right) through 0° (forward) to +90° (left), then forward
  speed, lateral velocity, and yaw rate. Ray range is 180 m. Normalization constants and units
  are defined in `track.py`, `vehicle.py`, and `environment.py`.
- The car now uses a speed-dependent simplified grip budget and no reverse gear. Leaving the road ends
  rather than implementing recovery, damage, or collisions with opponents.
- Teacher demos, alternate starts, RL, and policy driving are not implemented here. Checkpoint 3
  should use the environment API, preserve observation ordering and graph identity, and establish
  its teacher and demonstration baseline before any RL performance claim.
