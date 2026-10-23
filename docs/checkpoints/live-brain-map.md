# Live anatomical controller map

The compact circuit map now occupies the left 39% of the lower driving stage. The rest
shows the fly controller in interactive 3D, while the spare rightmost sidebar column
adds measured neural diagnostics. The driving view and overview follow the orientation
of [Formula 1's Shanghai map](https://www.formula1.com/en/information/china-shanghai-interational-circuit-shanghai.7ESK3ZQ5DHqihx3DpPZKWL):
the T13–T14 back straight is horizontal along the bottom and runs leftward; the main
straight rises toward T1. This is a rotation of the camera only.

![Actual bundled-policy dashboard](live-brain-map.png)

## What the brain shows

- All 256 controller neurons at their actual FlyWire 783 positions: 251 somata and five
  explicitly identified neuron-anchor locations. Source anisotropic 4 x 4 x 40 nm voxels
  are converted to physical micrometers. The 100 µm bar measures the central depth plane.
- A faint cloud of 2,200 sampled real somata supplies anatomical context. These reference
  cells have no simulated activity. This is a spatial point map of the selected controller,
  with schematic connection lines, rather than reconstructed neuron morphologies or an
  active whole-brain simulation.
- Blue/pink nodes encode signed final-round activity. Ring size follows measured absolute
  change since the preceding decision; pause/repeated rendering never invents changes.
  The runner ingests every decision, including multiple actions between rendered frames.
- Directed links show the strongest 56 final-round messages plus up to 20 incident to the
  inspected neuron. Messages use the loaded controller's effective adjacency multiplied
  by the presynaptic neuron's preceding-round activity. Chevrons follow pre to post. The
  display does not attempt to draw all 7,305 links at once.
- The inspector shows real FlyWire ID, cell type, predicted neurotransmitter, side,
  soma/anchor status, activity, incoming/outgoing degree, strongest weighted sensor input,
  and that neuron's steering/pedal readout contributions.
- The sidebar retains six continuous traces, three propagation-RMS curves and the entire
  256-cell heatmap. Added metrics are active count (`abs(a) > .05`), RMS activity change
  per decision, saturated count (`abs(a) > .95`), and zero-activity readout baselines S/P.
  The thresholds are engineering display definitions, not biological firing thresholds.

Drag the brain to orbit; scroll over it to zoom; click a node or heatmap cell to pin its
inspector; press B to reset the camera/selection. Hover temporarily inspects a 3D node.
Without a pin or hover, auto selection follows the greatest total absolute readout
contribution. R still resets the driving attempt and P pauses it.

## Decision interpretation

Per-neuron terms are in **pre-tanh logit units**, not action percentages. Positive steering
terms push left and negative ones right; positive pedal terms push throttle and negative
ones braking. Other neurons and the displayed baseline can outweigh the selected neuron.
The final command is `tanh(baseline + sum(neuron_terms))`.

For the nonlinear readout, each hidden unit's change from its zero-activity baseline is
distributed along its incoming weighted activity terms using the tanh secant slope.
This reconstructs the actual readout within floating-point tolerance and requires no
gradient computation or extra controller decision. For a linear readout the term is simply
activity times the corresponding readout weight. The sensor label shows the strongest
individual `encoder_weight * observation` term before encoder bias and tanh. These are
model-computation explanations, not discovered biological functions or causal guarantees.

The renderer performs no inference or training. Optional diagnostic arrays are finite,
immutable, graph-bound snapshots, with action-reconstruction validation. Ordinary manual
and teacher driving keep the fly inactive; an explicit untrained probe remains labeled
untrained and does not control the car. Playback updates, reward and loss remain zero.

## Data and invariants

Positions and annotations come from
[flyconnectome/flywire_annotations](https://github.com/flyconnectome/flywire_annotations/tree/a83b2776d60d5764cef36b927f5f9679c16c47a2),
`Supplemental_file1_neuron_annotations.tsv`, described in
[Schlegel et al., Nature (2024)](https://doi.org/10.1038/s41586-024-07686-5) with subsequent
upstream annotation updates. See THIRD_PARTY_NOTICES.md. The bundled artifact records the
pinned revision, source SHA-256 and extraction settings. Reproduce it offline with:

```powershell
uv run --no-sync python scripts/prepare_brain_atlas.py --source data/raw/brain-atlas/annotations.tsv
```

The raw table is not bundled. Startup needs no network access. Runtime validates the
derived artifact's checksum, graph identity and exact neuron order. Display annotations
do not change graph identity, connectivity, controller architecture or saved weights.

- Updated Shanghai identity:
  `c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
- Controller graph:
  `09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.
- Bundled best-policy SHA-256 remains
  `caadd0434ba1eae458c500ef208f3bbb97995d4eee38394514a719a650b21bee`.
  Its selected global epoch is 225. No weights are trained or promoted in this update.

## Validation and rendering cost

The independent native visual review returned **SHIP** across 1440 x 900, 1024 x 720,
1000 x 700, selected-cell, actual failed-attempt, and inactive-manual captures. A subsequent
bounded code review confirmed per-decision ingestion and post-reset deduplication fixes
resolved; neither changed the visual layout. Capture generation is reproducible through
`scripts/capture_brain_dashboard.py` and uses actual bundled-policy decisions.

Regression checks cover coordinate units and provenance, graph/atlas mismatches,
readout reconstruction for linear/nonlinear controllers with fixed/learned edge strengths,
unchanged action/weight values, diagnostic validation, orbit/selection/reset, repeated-draw
stability, multiple decisions per frame, and the first multi-decision frame after reset.
The full suite passes with 302 tests and one full-source integration test deselected;
Ruff lint and formatting checks pass. Tests use a workspace `--basetemp` because the
Windows sandbox's redirected temporary directory rejects atomic rename operations.
The rebuilt noneditable wheel includes the atlas and launches `fly`, `teacher` and
`play --probe` through `uv run --no-sync` without relying on source-tree imports.

[Rendering measurements](live-brain-map-benchmark.json), on this Windows i5-12600KF
machine with one PyTorch CPU thread, 1440 x 900, 360 actual policy decisions/history samples,
20 warmups and 100 measured iterations per workload:

| Workload | Median | p95 |
|---|---:|---:|
| Policy inference with propagation rounds | 0.317 ms | 0.691 ms |
| Same policy with all decision diagnostics | 0.870 ms | 1.679 ms |
| Entire offscreen dashboard | 12.091 ms | 17.176 ms |
| Brain view alone | 6.957 ms | 9.921 ms |

These are CPU wall-clock timings on a frozen real observation after the rollout, including
the full stored history. They exclude display presentation, event handling and vsync;
they establish rendering cost rather than a guaranteed live frame rate. Reproduce with:

```powershell
uv run --no-sync python scripts/benchmark_brain_dashboard.py --report artifacts/brain-render-benchmark.json
```
