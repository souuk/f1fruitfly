# Improve pace with the steering function fixed

The pedal-only round selects epoch **8,339**, completing **10/10 canonical and
20/20 additional laps** with medians **150.017430 / 150.017481 seconds**. This is
**1.65%** quicker than epoch 8,288 and **16.32%** quicker than the independently
reproduced 179.268688-second session baseline. The global ledger reaches **8,339**:
one completed closed-form refinement round, distinct from its six fitness probes
and prior imitation dataset epochs.

All driving uses updated Shanghai
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`
and graph `09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.
The selected checkpoint hash is
`51eae7225cfdeeab1bac67fa025965ca6273c87009d80352c97a34d6487a4dcb`.
Road, car forces, twenty sensors, fly connectivity, propagation, two direct actions
and ordered lap validity remain unchanged. No teacher acts during neural driving.

Fit on all **66,302** validated stronger-braking teacher examples, without a
separate supervised holdout. Canonical and additional-start driving select the
candidate; the training-data fit is diagnostic. Only the final pedal row changes.
The encoder, edge gains, fly propagation, first readout layer and steering row
remain fixed. Parent/teacher mixtures shrink fitting targets, not every possible
runtime action change. Different pedal outputs still change the visited states.

| Teacher mixture | Ridge | Completed canonical laps | Median valid lap if any | Mean route distance when none complete |
|---|---:|---:|---:|---:|
| 0.03 | 0.0001 | 5/10 | 151.820 s | — |
| 0.03 | 0.01 | 10/10 | 151.741 s | — |
| 0.10 | 0.0001 | 0/10 | unavailable | 4,817.977 m |
| 0.10 | 0.01 | **10/10** | **150.017 s** | — |
| 0.30 | 0.0001 | 0/10 | unavailable | 4,811.124 m |
| 0.30 | 0.01 | 0/10 | unavailable | 4,810.655 m |

The 5/10 candidate is rejected despite faster valid laps. The selected 0.10/0.01
candidate and parent each complete all twenty additional starts, seed 20261225.
These starts participate in selection. The stronger target mixture fails near
the late-lap region even with the same steering function; this motivates a
coordinated fit with teacher corrections on that rejected actor's states.

Total measured round time is **380.026 seconds**, including six fits, canonical
checks and the publication gate. Runtime remains Windows, Python 3.11.15, CPU
PyTorch 2.14.1 and NumPy 2.4.6, with six optimization threads or six one-thread
workers on the eight-CPU host. No throughput speedup is claimed.

The bundle and `data/checkpoints/centerline-lap-8339/` contain identical evaluated
bytes and manifests. Every candidate, initial actor, report and source identity
is preserved under `data/checkpoints/pedal-only-braking16/`.
[Complete round and gate](pedal-only-braking16.json).

Twenty-six targeted checks pass for best-store protection, current assets and
steering-preserving fitting/reload; Ruff lint/format and whitespace checks pass.
The unchanged source also passed all 466 non-integration tests in the preceding
release. The active environment remains editable. Matching the **100.476-second
racing teacher** and sub-90-second neural laps remain outstanding.
