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

The earlier `docs/references/dashboard-sketch.png` establishes historical context for the
window, pane, and font scale. Current composition follows the compact-display and live-brain
requests below. Keep neural activity, updates, reward, and loss at zero in manual driving,
explicitly labeled inactive. Accept actual graph-bound activity snapshots from a policy/training
runner without performing inference or training inside the renderer.

The later compact-display request removes the whole left racetrack header/reference block and
the road-width label. Driving telemetry should take less vertical space so the fly dominates
the sidebar. Show measured continuous neuron traces and propagation RMS with labeled auto-scales,
an amplitude-scaled map of every neuron, and actual readout statistics. Keep default manual zeros;
an optional clearly labeled untrained sensor probe may observe manual driving without controlling
the car. The runner performs probe inference, never the renderer. No diagnostic output is training
progress. The active sensor contract is 17 forward rays plus three car-state inputs, versioned
separately from the unchanged biological wiring.

The approved live-brain extension keeps the upper-left driving scene and right telemetry.
The compact circuit map uses 39% of the lower stage width, retaining distance and checkpoint
metrics. The freed lower-middle region shows real FlyWire 783 locations for all 256 selected
cells: 251 soma positions and five explicitly identified anchors, within 2,200 static reference
somata. Signed current activity uses blue/pink and rings show measured change per decision.
Strong directed final-round messages use the actual effective controller weights. Drag to orbit,
scroll to zoom, click a 3D cell or the all-neuron grid to inspect it, and press B to reset camera
and selection. The inspector identifies the real cell, type, predicted transmitter, side,
soma/anchor location, activity, baseline-relative steer/pedal terms in pre-tanh logit units,
strongest weighted encoder input, and incoming/outgoing degrees. Preserve the six traces,
three propagation curves, and all-256 heatmap. Add active and saturated cell counts, RMS change
per decision, and zero-activity readout baselines S/P beside existing neural statistics.

Both track cameras follow the orientation of the
[official Formula 1 Shanghai map](https://www.formula1.com/en/information/china-shanghai-interational-circuit-shanghai.7ESK3ZQ5DHqihx3DpPZKWL):
the T13–T14 long back straight crosses the bottom heading left and the main straight rises
toward T1. This is a display rotation; retain the TUM track identity, physics, sensors,
checkpoints, training, source graph, and bundled checkpoint. Manual and teacher modes keep
the fly inactive; playback does not report training progress. Straight 3D links are schematic,
reference somata are static, and per-neuron readout terms are an engineering decomposition,
not biological functional claims. This remains a selected connectivity controller, without
whole-brain simulation or neuron morphologies.

Use published real F1 specifications where available. The current car uses the AMR24's 798 kg,
2.0 m width, and published 3.6 m wheelbase maximum. Distinguish estimated dynamics from measured
team data; docs/vehicle-reference.md records primary sources and calibration assumptions.

Manual driving should feel approachable on a keyboard: progressive steering and brake pressure,
automatic reduction of brake input as steering builds, and tapered brake release. Keep this input
assistance outside the physical car and learned-controller interface; retain raw manual inputs
as an option. Do not change published car dimensions or calibrated force limits to add assistance.

## Evidence

Use only the attributed TUM GPS/satellite Shanghai centerline and asymmetric road widths for
driving, training, playback and performance metrics. The old diagram trace, models, datasets
and machine-readable history are removed; historical documentation remains. The racing teacher
experiments with line shape, corner grip, braking and acceleration feasibility. Speed follows
power, drag and available tire force; the old numerical speed clamp is removed. Frozen teacher
plans feed new demonstrations. The fly's sensor-only outputs stay unfiltered; the teacher is
absent from live learned driving. Default fly playback uses the strongest saved checkpoint;
training automatically promotes driving improvements and keeps the incumbent through later
regressions. The bundled starting best is epoch 225, still without a completed valid lap.
Record the updated track identity with all driving results,
distinguish teacher from neural records, and leave lap times unavailable for failed attempts.
Display actual simulation state and measured telemetry; playback has zero training metrics.
