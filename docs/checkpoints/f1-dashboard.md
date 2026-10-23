# F1 calibration and requested dashboard

Historical checkpoint documentation. Current commands and measurements use only the
updated Shanghai circuit; see [current status](current-shanghai-only.md). Removed
executable artifacts and old-road result files remain available in prior Git branches.

The user requested published real-F1 specifications where possible and a display matching the
[new dashboard sketch](../references/dashboard-sketch.png), keeping the existing GUI scale.
This update refines checkpoint 2. Checkpoint 3's teacher and learned driving remain future work.

## Car

The AMR24 reference uses the team's published 798 kg mass, 2.0 m width, and 3.6 m maximum wheelbase.
Estimated effective wheel power, drag, dry grip, downforce, and shared tire forces are calibrated
to public F1 performance envelopes. See [vehicle-reference.md](../vehicle-reference.md) for the
primary source links and a table distinguishing published facts from model assumptions.

Measured by directly advancing the physical car at 120 Hz:

| Model measurement | Result |
|---|---:|
| 0–100 km/h | 2.583 s |
| 0–200 km/h | 4.550 s |
| 0–300 km/h | 8.758 s |
| Terminal speed after 60 s | 350.829 km/h |
| Full-brake peak at 300 km/h | 5.500 g |
| Lateral grip budget at 260 km/h | 5.157 g |

These are simulator outputs, not AMR24 telemetry. The terminal speed follows from power versus
drag; 370 km/h is the observation/graph normalization ceiling, not an asserted real-car top speed.
The simplified car retains normalized usable-range steering, with tire force shared between
braking/acceleration and cornering. Brake before a tight corner and release or modulate braking
to recover lateral grip.

Reproduce the standalone measurements:

```powershell
uv run --no-sync python scripts/measure_vehicle.py
```

## Display

- Preserve default 1440 × 900, minimum 1000 × 700, pane widths, native font scale, white/gray
  surfaces, blue telemetry, blossom-pink car, and Segoe UI typography.
- Upper-left racetrack scene, with keyboard controls immediately beneath it.
- Lower-left circuit map, with total/remaining distance, percent, checkpoint count, and road width.
- Right title, status, speed, current/best lap, steering angle, measured longitudinal acceleration
  in g, throttle/brake command, speed history, and nine-ray road clearance, in the requested order.
- Lower-right all-neuron activity: 256 cells in real graph order, blue positive/pink negative
  activity, all-neuron history, mean and peak, and updates/reward/loss. Hover a cell for its actual
  neuron ID and value. The grid and history use the fixed normalized activity range `[-1, 1]`.
- In manual driving the panel explicitly says inactive; activity, histories, and training metrics
  stay zero. Rendering performs no inference or training.

![Manual dashboard with inactive neural values](f1-dashboard.png)

## Neural snapshot interface

A future policy/training runner can pass `NeuralTelemetry` to `RaceView.draw(..., neural=sample)`.
Construct the sample with `graph_id`, the final propagation-round activity in graph neuron order,
mode `policy` or `training`, and measured `updates`, `reward`, and `loss` where available.

For the existing `FlyController.forward_with_activity` output, use the final propagation round
(`activity[-1]` for one unbatched observation), detached and moved to CPU as a NumPy vector.
The renderer validates graph identity, neuron count, finite values, normalized activity, and
training metadata. Snapshots copy their input buffer, preventing later training mutations from
changing an already captured sample. Different training update counts can add samples while
the car is stationary. Repeated rendering of the same sample does not generate fake history.

Omit the sample for manual driving: the viewer clears any previous policy/training activity and
returns to explicit zeros. This interface does not introduce a training command or a learned
driver. The reviewed nonzero diagnostic capture came from the real **untrained** controller on
environment observations, verifying only that actual activity reaches the panel.

## Verification

- **107 local tests pass**, including a complete valid physical Shanghai lap through all 32 gates,
  real-data/controller regressions, calibrated acceleration/load checks, shared tire forces,
  true controller-to-viewer activity, snapshot validation, manual zeros, and reset/history behavior.
- Ruff checks and formatting pass. The rebuilt wheel, installed in the separate smoke environment,
  launches headless driving and passes the bundled controller diagnostic without raw source data.
- Default, compact 1024 × 720, minimum 1000 × 700, off-track recovery, and real untrained-controller
  diagnostic captures were opened and inspected. The independent review returned **ship** at the
  requested retained-scale sketch scope, with no material visual fixes.

Machine-readable results: [f1-dashboard-results.json](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/f1-dashboard-results.json).
Earlier [handling measurements](handling-update.md) remain historical and describe the replaced
arcade profile. Lap times remain specific to the schematic track and this simplified physics.
