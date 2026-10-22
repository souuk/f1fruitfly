# F1 Fruit Fly

<!-- impeccable:product-schema 1 -->

## Platform

Desktop Python/Pygame application, initially Windows. This is a desktop simulation, not a web
or mobile surface; the skill's mobile/web platform classifications do not describe it.

## Users and purpose

The author drives and trains a controller based on real fly connectivity to complete a timed
Shanghai lap. Portfolio visitors watch a video or download the Python project. The project is
a funny, understandable demonstration, not a whole-brain research simulation.

## Confirmed constraints

Local CPU-first execution; i5-12600KF, 32 GB RAM, RX 7600 XT. Use the existing Python stack.
Preserve real fly wiring, a recognizable Shanghai layout, simplified 2D vehicle physics,
numerical sensors, keyboard driving, and later assisted RL. See PLAN.md for checkpoint gates.

## Display commitment

Preserve the supplied reference's larger simulation on the left, information and live graphs
on the right. The user's later direction replaces its dark palette: white backgrounds, gray
track, blue or blossom-pink accents, and typography matching the portfolio website.
The portfolio's light styles use Segoe UI Variable with Segoe UI fallback, dark #202020 text,
muted #686868 text, #d7d7d7 rules, and #006fa6 links. Use native Segoe UI regular/semibold on
Windows, blue telemetry, and a blossom-pink car.

Follow docs/references/dashboard-sketch.png at the existing window, pane, and font scale:
racetrack scene at upper left with keybinds beneath; circuit map below with total and remaining
distance; speed, timings, steering, acceleration, speed graph, and clearance at upper right;
all-neuron activity at lower right. Keep neural activity, updates, reward, and loss at zero in
manual driving, explicitly labeled inactive. Accept actual graph-bound activity snapshots from
a policy/training runner without performing inference or training inside the renderer.

The later compact-display request removes the whole left racetrack header/reference block and
the road-width label. Driving telemetry should take less vertical space so the fly dominates
the sidebar. Show measured continuous neuron traces and propagation RMS with labeled auto-scales,
an amplitude-scaled map of every neuron, and actual readout statistics. Keep default manual zeros;
an optional clearly labeled untrained sensor probe may observe manual driving without controlling
the car. The runner performs probe inference, never the renderer. No diagnostic output is training
progress. The active sensor contract is 17 forward rays plus three car-state inputs, versioned
separately from the unchanged biological wiring.

Use published real F1 specifications where available. The current car uses the AMR24's 798 kg,
2.0 m width, and published 3.6 m wheelbase maximum. Distinguish estimated dynamics from measured
team data; docs/vehicle-reference.md records primary sources and calibration assumptions.

Manual driving should feel approachable on a keyboard: progressive steering and brake pressure,
automatic reduction of brake input as steering builds, and tapered brake release. Keep this input
assistance outside the physical car and learned-controller interface; retain raw manual inputs
as an option. Do not change published car dimensions or calibrated force limits to add assistance.

## Evidence

Checkpoint 3's original fixed-strength controller completed 10/10 fixed full laps, median
265.25 simulated seconds. The later faster controller targets 250 km/h on suitable sections,
slows for corners, and completes 10/10 fixed laps with a median 138.25 s, mean speed 141.18 km/h,
and peak 252.64 km/h. It learns positive multipliers on existing connections and uses a 64-unit
nonlinear readout; neuron identity, connection pattern, directions, signs, sensors, and physics
stay unchanged. The original model remains available for comparisons. These are Shanghai
regression results, not general reliability on unseen tracks or starts. Display actual
simulation state and measured telemetry; playback is policy mode with zero training metrics.

The user subsequently replaced the cruise objective with fastest valid lap time and explicitly
authorized correcting the diagram trace. Use the attributed TUM GPS/satellite centerline and
asymmetric road widths by default, keeping the old road as `--legacy-track`. The racing teacher
experiments with line shape, corner grip, braking and acceleration feasibility. Speed follows
power, drag and available tire force; the old numerical speed clamp is removed. Frozen teacher
plans feed new demonstrations. The fly's sensor-only outputs stay unfiltered; the teacher is
absent from live learned driving. Historical schematic-track times are not corrected-track
measurements or proof of a policy improvement across geometries.
