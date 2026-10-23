# Continuous fly telemetry and denser road sensing

Historical checkpoint documentation. Current commands and measurements use only the
updated Shanghai circuit; see [current status](current-shanghai-only.md). Removed
executable artifacts and old-road result files remain available in prior Git branches.

This refinement removes the left scene heading/reference block and the road-width footer label.
The follow-camera view uses the reclaimed space. Track geometry, physical car calibration,
keyboard assistance, and the existing window sizes remain unchanged.

## Compact display

At 1440 × 900, the neural section now starts at y=365 instead of y=679. Speed, lap times,
steering, acceleration, speed history, and road clearance fit above it. The white surfaces,
gray circuit, portfolio blue, blossom-pink car, and Segoe UI typography are preserved.

- Six neuron traces show actual continuous signed values with labeled automatic vertical scales.
  Small fractional changes remain visible without changing the measurements. After the first
  15 captured samples, the six neurons with greatest temporal variance are selected and kept
  stable until reset or a mode change. Before that, selection uses current absolute activity.
- `N001` through `N256` are graph positions. Hovering a heatmap cell reveals its actual biological
  neuron ID and signed value. The map includes all 256 neurons; color intensity varies continuously
  with amplitude against a labeled symmetric scale.
- Three propagation curves show the RMS activity of each genuine network propagation round.
  Optional propagation/readout data that a runner does not provide are explicitly marked unavailable.
- Mean, RMS, peak magnitude, steering/pedal readouts, update count, reward, and loss retain numerical
  precision rather than reducing activity to on/off values.
- Histories retain up to 360 captured action samples, nominally 12 seconds at 30 Hz. Repeated
  rendering while paused does not generate history. Charts add no synthetic noise or oscillation.
- Ordinary manual driving keeps the neural panel inactive and zero, as previously requested.

![Actual untrained probe activity during a controlled manual-environment QA run](continuous-fly-telemetry.png)

The screenshot uses real observations from the driving environment and an untrained network.
A simple geometry-following QA script supplies car commands for the capture; the network's
displayed outputs do not drive the car. Settled traces reflect settled inputs. This is not
evidence of a trained driver or completion of the teacher/training checkpoint.

## Optional live probe

```powershell
.\.venv\Scripts\python.exe -m flydriver play --probe
```

Drive normally while a deterministic, untrained controller reads the current observations.
The runner computes three propagation rounds and its two readouts on actual action updates,
outside the renderer. No optimizer runs and outputs are never applied to the car. The panel
explicitly says `PROBE / untrained / outputs not applied`; training metrics stay zero.
Creating the probe preserves the caller's Torch random state. A later training runner can
supply the same validated, immutable `NeuralTelemetry` interface with real training data.

## Seventeen road rays

The forward semicircle now has 17 rays instead of nine: 11.25° spacing, with a maximum range of
180 m. Every original direction is preserved; the new directions measure road geometry between
them. Three car-state values follow the rays: forward speed, lateral speed, and yaw rate.
The shared observation therefore contains **20 values**.

Controller checkpoints use version 2 and record `forward-road-rays-17-v2`. Old version-1,
12-input checkpoints are rejected with an architecture/schema error and must be regenerated.
The biological graph and its identity are unchanged.

A local raycast-only comparison at the same 500 m track position, with 120 samples per layout,
measured median times of approximately 0.91 ms for nine rays and 1.27 ms for 17 rays. This costs
about 0.36 ms more per observation on this machine. A separate 40-sample probe measurement was
about 0.19 ms median using the default 10 Torch CPU threads. These are local microbenchmarks,
not a complete training-speed prediction. More measurements may help road perception; their
effect on learned lap completion still needs training experiments.

## Verification

- Full suite: **130 passed**, including source-data extraction, continuous telemetry validation,
  schema/checkpoint compatibility, immutable snapshots, probe isolation, and a physical Shanghai lap.
- The physical regression driver completed all 32 ordered gates in 270.327 s over 8,148 actions.
  This is a test helper, not a learned policy. Vehicle and keyboard-assistance code were unchanged.
- After the final small-text contrast adjustment, 33 viewer/telemetry tests passed again.
- Ruff checks and formatting passed. An independently installed wheel passed controller acceptance
  and bounded manual/probe launches; CI includes both launch modes.
- Desktop 1440 × 900, compact 1024 × 720, minimum 1000 × 700, inactive manual, and off-track recovery
  captures were inspected. The independent visual reviewer returned **SHIP**. Small channel legend
  text has at least 5.11:1 contrast against white, while plot hues keep the existing accent family.

Machine-readable local results: [continuous-telemetry-results.json](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/continuous-telemetry-results.json).
Earlier dated checkpoint reports preserve their original sensor and display contracts.
