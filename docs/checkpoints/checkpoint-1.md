# Checkpoint 1: real-connectivity pipeline and controller

Status: **complete**. Driving simulation work has not started.

## Refinement decisions

- Python 3.11 with an installable `src` package and a committed uv lockfile; CPU-only PyTorch
  uses an explicit per-package package index. Data-preparation dependencies are optional.
- Use public FlyWire 783 files from upstream revision
  `91bdd1e7dcf193f3e7ca5a8933497fcef63b7960`. Verify upstream Git blob identities and sizes
  before accepting downloads; record SHA-256 content hashes.
- Select 256 neurons using strongest incident-edge expansion from the maximum weighted-degree
  root. Resolve all ties using exact integer neuron IDs. Retain original directed induced edges.
- Preserve original signed strengths and unsigned synapse counts. Incoming absolute-weight
  normalization happens only in the runtime adjacency matrix.
- Use a 12-to-256 trainable linear encoder, three fixed signed-graph propagation rounds with
  tanh activity, and a trainable 256-to-2 tanh readout. There are **3,842 trainable parameters**.
- Each observation starts fresh. The current controller has no neural state across decisions;
  this keeps the future PPO integration compatible with an ordinary stateless rollout.
- Store graph/architecture identity in controller checkpoints and reject mismatches.

The population is a reproducible connectivity-based sample, not an annotated navigation circuit.
The encoder and readout are engineering adaptations, not biological sensory or motor mappings.

## Biological artifact

| Property | Result |
|---|---|
| Neurons | 256 |
| Directed connections | 7,305 |
| Underlying synapses | 251,332 |
| Positive modeled connections | 3,779 |
| Negative modeled connections | 3,526 |
| Zero-weight connections | 0 |
| Graph SHA-256 | `09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df` |

The bundled graph and manifest are installed with the package, including third-party notices.
Playback/controller inspection will not require the original data download.

## Acceptance evidence

- **Reproducibility:** two complete offline extractions from verified upstream files reproduced
  the bundled graph's arrays and identity; their `.npz` and manifest files were byte-identical.
- **Finite, bounded output:** synthetic 12-value observations produce two finite actions in `[-1, 1]`.
- **Learning:** gradients reach the encoder and readout. On 128 synthetic observations,
  100 Adam steps reduced MSE from approximately **0.08553 to 0.00008634**.
- **Connectivity dependence:** zeroing the graph changed actions by a maximum of approximately
  **0.08309** under the fixed diagnostic seed. This verifies computational dependence, not
  superiority over another network.
- **Fixed wiring:** the graph buffer remained unchanged during optimization.
- **Persistence:** controller round trips reproduce actions; changed graph identity, architecture
  metadata, or graph buffers are rejected.
- **Tests:** 48 tests passed locally, including the full-source integration test. Lint and
  formatting checks passed.
- **Distribution:** built wheel and source archive; installed the wheel into a separate environment
  and passed controller checks with pandas and PyArrow absent.

Raw machine-readable results are in [acceptance.json](acceptance.json) and
[benchmark.json](benchmark.json).

## CPU measurements

Measured on the local i5-12600KF, Python 3.11.9, CPU PyTorch 2.14.1, one PyTorch thread,
200 measured iterations after inference warmup:

| Operation | Measurement |
|---|---|
| Single-observation inference, median | 0.0378 ms |
| Batch of 64 observations, median | 0.3278 ms |
| Single-observation inference, overall throughput | approximately 25,512 observations/s |
| Batch-64 inference, overall throughput | approximately 194,303 observations/s |
| Synthetic optimizer updates, batch 64 | approximately 939 updates/s |

These measurements exclude sensing, physics, rendering, PPO rollout collection, and PPO updates.
They establish that this controller is inexpensive enough to carry forward; they do not estimate
total RL training time. Measurements can vary with background work and CPU power settings.

## Handoff to checkpoint 2

Keep the 256-neuron graph and fixed connectivity. No graph-size reduction is justified by the
current measurements. Implement the driving environment against 12 observations and two actions;
the exact ray ranges, units, vehicle parameters, and track geometry are refined at checkpoint 2.
Do not add training or represent this synthetic-fit checkpoint as a trained driver.
