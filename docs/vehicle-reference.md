# Vehicle reference and calibration

The reference is the **2024 Aston Martin AMR24**, a real car with an official public specification.
The simulator uses its published dimensions and mass where available and calibrates the simplified
2D dynamics against public F1 performance ranges. It is not an exact AMR24 digital twin.

## Published facts used

| Quantity | Published value | Use in the simulator |
|---|---|---|
| Mass including driver, excluding fuel | 798 kg | Fixed 798 kg low-fuel reference |
| Overall width | 2,000 mm | 2.0 m collision width and drawing |
| Wheelbase | 3,600 mm maximum | Choose the published 3.6 m maximum |
| Power unit | Mercedes-AMG F1 M15 E Performance, 1.6 L turbo V6 hybrid | Reference identity; simplified effective wheel power |
| Transmission | Eight-speed semi-automatic | No discrete gear or shift simulation |

Source: [Aston Martin's AMR24 technical specification](https://www.astonmartinf1.com/en-GB/AMR24).
The technical table qualifies the wheelbase as a maximum. It does not provide an exact overall
length, power curve, drag/downforce map, or tire force map. Those values are estimates below.

## Performance targets

| Check | Public reference | Calibration scope |
|---|---|---|
| 0–100 km/h | 2.4–2.6 s | Generic F1 range, not an AMR24 measurement |
| 0–200 km/h | 4.5–5.5 s | Generic F1 range, not an AMR24 measurement |
| High-speed envelope | Up to 370 km/h | Sensor normalization/reset reference; no hard speed clamp; terminal speed comes from power versus drag |
| High-speed lateral load | Over 5 g around 260 km/h | Tune speed-dependent dry grip to this scale |
| Strong braking | Around 5 g | Speed-dependent deceleration, with a 5.5 g ceiling |

Acceleration ranges and the high-speed envelope come from
[Red Bull's F1/F2/F3 performance comparison](https://www.redbull.com/ie-en/f1-vs-f2-vs-f3-guide).
Only its acceleration/speed ranges are used; its engine-output text is not a source for this
model's effective power setting. Lateral loads come from
[Mercedes' explanation of G-force](https://www.mercedesamgf1.com/news/g-force-and-formula-one-explained),
and braking loads from
[Mercedes' explanation of F1 brakes](https://www.mercedesamgf1.com/news/formula-one-brake-systems-explained).
These are broad performance checks across cars and conditions, not one matched telemetry session.

## Estimated model parameters

All values in this section are implementation choices, not published AMR24 specifications.
The authoritative constants are in `src/flydriver/vehicle.py`.

| Parameter | Model value | Purpose |
|---|---:|---|
| Overall length | 5.6 m | Conservative rectangular collision envelope |
| Effective wheel power | 635 kW | Continuous power approximation, tuned against acceleration ranges |
| Drag area, Cd × A | 1.10 m² | Fixed aerodynamic configuration; no DRS |
| Downforce area, Cl × A | 5.7 m² | Quadratic speed contribution to tire load |
| Dry tire friction coefficient | 1.55 | Simplified warm-slick grip |
| Effective driven-grip fraction | 0.66 | Aggregate rear traction/load-transfer/launch limit |
| Rolling-resistance coefficient | 0.015 | Low-speed road load |
| Air density | 1.225 kg/m³ | Fixed reference air |
| Lateral/braking ceilings | 5.5 g each | Bound the calibrated force envelope |
| Steering slew / yaw response | 2.4 rad/s / 12 per second | Controllable keyboard response |

Drive force is the smaller of effective power divided by speed and the driven-tire traction
limit. Drag grows with speed squared. The same speed-dependent tire budget is shared between
longitudinal and lateral forces using a friction circle, so full braking reduces turning grip.
Braking capability falls with speed as aerodynamic load disappears. Releasing the brake restores
the lateral budget; tight corners still require lower speed.

Steering input remains normalized to the usable steering range at the current speed. A small
damped slip term is retained. This is a bicycle model without a suspension, thermal tires, tire
wear, a differential, fuel burn, an ERS energy budget, or a detailed powertrain. Its lap times
are not predictions for a matched real car. The current Shanghai geometry uses attributed TUM
GPS/satellite data with asymmetric widths; the earlier schematic constant-width road is retained
as `--legacy-track`. Neither road makes the simplified model a matched AMR24 digital twin.

Manual keyboard driving applies progressive steering/braking and automatic trail-braking before
commands reach this physical model. At full steering, a held brake key targets 55% brake input;
straight-line input can reach 100%. This trades braking force for cornering grip rather than
increasing tire friction. Release tapers to zero before throttle resumes. `play --raw-inputs`
disables the manual assistance. Direct environment actions, policy actions, and the standalone
calibration measurements use the same unfiltered physical interface. See
[manual input assistance](checkpoints/manual-inputs.md).

Sources checked 2026-10-21. Calibration measurements and verification are recorded with the
dashboard update in `docs/checkpoints/f1-dashboard.md`.
