# Conservative output-bias refinement

This bounded experiment follows the PPO recovery comparison, where no candidate beat
the protected epoch-4,254 policy. It searches small changes to the final neural readout's
steering and pedal biases while preserving every other tensor, sensor input, fly neuron,
edge sign/direction and vehicle/track rule. It is a derivative-free neural-weight search,
not additional PPO optimization or a geometry-aware driving assist.

The twenty candidates come from the same frozen parent. Steering-logit offsets are
plus/minus 0.00025, 0.0005, 0.001 and 0.002; pedal-logit offsets are plus/minus 0.002,
0.005, 0.01 and 0.02; four additional candidates combine steering plus/minus 0.001 with
pedal plus/minus 0.005. Because tanh has derivative at most one, each action difference
on an identical observation is bounded by its corresponding logit offset. This does not
bound later trajectory differences in the feedback system.

Each candidate is evaluated on the normal ten fixed unassisted starts / 600-second
protocol. Up to three candidates beating the incumbent are checked on twenty other
deterministic perturbed starts (seed 20261025). Replacement requires both a strict
canonical improvement and no regression against the parent on this additional set.
This is an extra acceptance/validation gate, not an unbiased final test after selection.
No partial result, tie or canonical regression can promote a model.

Four spawned processes each use single-thread inference. The parent checks the requested
CPU budget, saves all candidate weights and evaluations, and restores the optimizer
thread budget on exit. This is bounded parallel evaluation, not a promise of 75% CPU
utilization or a measured speedup over an identical serial workload.

One completed search round advances the global refinement-epoch ledger by one; its
twenty fitness probes are counted separately from imitation dataset epochs and PPO
optimizer passes. Candidate metadata records its method, parent epoch and exact offset.
The best store keeps its existing atomic hash-checked snapshots and promotion rules.

```powershell
uv run --no-sync python scripts/refine_policy_bias.py --output artifacts/bias-refinement --workers 4
```

Initial verification: **347 tests pass**, with one full-source integration test deselected.
New coverage checks unchanged parent/other tensors and graph, the bounded action effect
for both readout architectures, invalid offsets, deterministic distinct validation starts,
and rejection of validation regression or canonical ties. Ruff lint/format and whitespace
checks pass. Results will be added after the bounded run.

All measurements use updated Shanghai identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
