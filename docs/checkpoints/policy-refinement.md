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
checks pass.

All measurements use updated Shanghai identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.

## Two completed rounds

| Policy | Canonical ten-start mean | Additional twenty-start validation mean |
|---|---:|---:|
| Starting best, epoch 4,254 | 1,163.112 m | 1,216.569 m |
| Round 1 best, epoch 5,855 | 1,364.272 m | 1,319.775 m |
| Round 2 best, epoch 5,856 | **1,377.828 m** | **1,349.649 m** |

The first round changes only the pedal readout bias by -0.002. The second accepted
candidate changes that bias by another -0.02, for a total -0.022 relative to epoch 4,254.
No steering bias or other tensor changes. All forty probes are evaluated under the
standard ten-start protocol, and the two promising candidates in each round receive
the additional validation check. There is no teacher or online action override.

Round 2 also finds a candidate averaging 1,398.368 m canonically, but its validation mean
falls to 1,288.648 m, below the parent's 1,319.775 m. The validation gate rejects it and
accepts the lower-canonical-scoring candidate that improves both sets. Full measured
reports are [round 1](policy-refinement-round1.json) and [round 2](policy-refinement-round2.json).

The chosen best improves canonical mean distance by **18.460%** relative to epoch 4,254.
Its canonical furthest attempt reaches **1,586.468 m** (29.10% of Shanghai), and its peak
speed is 309.854 km/h. Every attempt still ends off track; there is no valid neural lap
time. The gain is primarily improved average reach, not passage beyond the existing
roughly 1.6 km failure region.

## Fresh post-selection audit

After both decisions, evaluate all three policies on twenty newly generated starts,
seed 20261026. These starts are not used in either round's candidate search or acceptance.

| Policy | Fresh audit mean | Fresh audit furthest |
|---|---:|---:|
| Epoch 4,254 | 1,318.200 m | 1,586.064 m |
| Epoch 5,855 | 1,300.846 m | 1,593.845 m |
| Epoch 5,856 | **1,383.313 m** | 1,589.052 m |

The final choice improves audit mean by **65.113 m / 4.940%**, with 11 paired starts
improving and 9 regressing. The intermediate epoch 5,855 does not improve this fresh
set, illustrating why the canonical and acceptance sets alone cannot establish general
reliability. No audit attempt completes a lap either.

A paired bootstrap over the twenty start-condition distance differences, 10,000
resamples with seed 20261027, gives a 95% interval of **[-100.260 m, +222.272 m]** for
the final-minus-original mean difference. This interval includes zero. It describes
uncertainty from this small set of starts for two fixed policies, not training-seed
variability or proof of overall improvement. The prescribed best-selection protocol
passes; broad reliable driving remains unproven. [Full audit and summary](policy-refinement-audit.json).

Reproduce an audit with `--audit-checkpoint NAME=PATH` (repeat for each actor),
`--audit-seed 20261026`, a fresh output directory and `--workers 4`. Audit-only mode
does not modify the best store or epoch ledger. Changing the seed creates another
set of initial lateral/heading perturbations, leaving the road and vehicle unchanged.

## Preservation and runtime

The global ledger advances from 5,854 to **5,856** for the two completed refinement
rounds. It does not claim forty PPO updates or two imitation dataset epochs. Candidate
and parent hashes, exact offsets, individual starts and outcomes remain in the reports.

Epoch 5,856 is bundled in `src/flydriver/assets/imitation.pt` with matching
`assets/best-fly.json`, selected/global epoch counters and evaluation. Its SHA-256 is
`a547624918f6fb71805fdb623971a7ad23144774dab075c2919ba8fd3fd5e3ee`.
Portable best-store copies are saved under `data/checkpoints/bias-refinement-5855/` and
`data/checkpoints/bias-refinement-5856/`, including the manifest and matching hashed weights.
These are complete neural actors; refinement has no PPO critic/optimizer state to save.
Old PPO session archives retain their original trajectory. New training initialization,
default evaluation, `fly` and `watch --fly` use the current best.

On the same i5-12600KF / 16-logical-CPU Windows environment, each of four worker processes
uses one PyTorch inference thread. Forty canonical ten-start probes, two parent
validation checks, four candidate validation checks and three fresh audits total **580
unassisted driving attempts**. Round wall times are 79.046 s and 79.306 s; the fresh audit
takes 29.174 s, for **187.526 s** measured overall. Deliberate idle time before inspecting
completion is excluded. This is not a controlled serial/parallel speedup measurement,
nor a promise of fixed 75% CPU usage. The parent restores the twelve-thread budget afterward.

Checkpoint 4 remains in progress: the best has improved, but completing an unassisted
lap and resolving sensitivity near 1.6 km remain outstanding.

Final verification: **347 tests pass**, with one full-source integration test deselected,
plus Ruff lint/format and whitespace checks. Both archived actors pass best-store
graph/track/hash/evaluation validation when loaded explicitly. Tensor comparison against
the starting epoch 4,254 confirms that only the two-element final bias differs, with
steering unchanged and pedal offset -0.022. The active editable `uv run --no-sync ... fly`
selects epoch 5,856, and its rendered frame retains the 3D brain panel and live metrics.
