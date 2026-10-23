# Reuse fixed learned connectivity during inference

Evaluation was rebuilding the learned 256-by-256 connectivity matrix on every
decision, including edge indexing, bounded gains and incoming normalization.
Evaluation now reuses that exact matrix while its inputs are unchanged. Training
and gradient-enabled calls still construct the ordinary differentiable matrix.
No model weights, graph, sensors, car dynamics or driving actions change.

The cache tracks tensor identity, mutation counters, storage pointer, device and
dtype for adjacency, gains and edge indices. Weight edits, checkpoint reloads and
dtype/device changes invalidate it. Tensors created in inference mode have no
mutation counters, so they retain the uncached path. The cache is transient and
does not enter checkpoint state dictionaries or change their format.

The [measurement](inference-connectivity-benchmark.json) uses the saved faster
candidate with SHA-256
`6d7b1899aa14e6e0385cea8c285f69d029f533f3611bbb86f0464006ada89faf`.
All measurements use updated TUM Shanghai, identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`,
Windows, Python 3.11.15, CPU PyTorch 2.14.1 and one inference thread.

Six alternating microbenchmark rounds of 1,000 actions, with 20 warmups each,
reuse the same real observations. Median action time is **0.569 ms uncached** and
**0.210 ms cached**, a 63% reduction for this inference workload. A single complete
lap pair produces **bit-identical actions at all 7,808 decisions**, identical
termination, distance and **258.976 s** simulation lap time. Wall times for that
pair are 21.252 s uncached and 19.287 s cached. The sequential pair and competing
local validation/tests limit the wall-time comparison; this is not a general
training-throughput or parallel-scaling result, or a reliability evaluation.

Reproduce with a new output path:

```powershell
uv run --no-sync python scripts/benchmark_inference.py --output artifacts/inference-benchmark-new.json
```

Verification: **407 tests pass**, one integration test deselected, plus Ruff and
whitespace checks. New regression checks cover exact actions and recorded activity,
gradients after cached inference, gain/adjacency edits, reload, dtype conversion,
cache reuse, uncached training and inference-mode-created models.
