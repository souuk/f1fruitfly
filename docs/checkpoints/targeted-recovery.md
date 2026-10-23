# Targeted recovery: early coordination and readout sensitivity

The saved best remains **epoch 5,856**. None of the 72 candidates in these three
completed rounds passes both selection checks. The global ledger advances to 5,859,
counting three refinement rounds, not three PPO updates or 72 training epochs.
`fly`, default evaluation and fresh training initialization retain the same neural
weights, with SHA-256
`a547624918f6fb71805fdb623971a7ad23144774dab075c2919ba8fd3fd5e3ee`.

Every measurement here uses updated TUM Shanghai, identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
The best's canonical ten-start mean remains **1,377.828 m**, with a furthest attempt
of **1,586.468 m** and no completed neural lap. Failed attempts have no lap time.

## What the handoffs establish

Capture the car and ordered-checkpoint tracker at five distances along the best's
strongest canonical start. Restore each exact state and continue with either the
neural controller, the racing teacher, one teacher action channel, or the conservative
teacher. Stop at 2,100 m or failure. These privileged teacher interventions are offline
diagnostics; they are never eligible neural records or live driving overrides.

| Handoff distance | Neural only | Racing teacher, both actions | Teacher pedal only | Teacher steering only | Conservative teacher |
|---|---:|---:|---:|---:|---:|
| 800 m | 1,586.5 m | **2,102.1 m** | 1,444.9 m | 1,588.7 m | **2,100.3 m** |
| 1,000 m | 1,586.5 m | **2,102.4 m** | 1,443.5 m | 1,588.8 m | **2,100.3 m** |
| 1,200 m | 1,586.5 m | **2,101.6 m** | 1,412.3 m | 1,587.9 m | **2,100.3 m** |
| 1,400 m | 1,586.5 m | **2,102.6 m** | 1,581.0 m | 1,588.6 m | 1,419.9 m |
| 1,500 m | 1,586.5 m | 1,586.0 m | 1,571.1 m | 1,581.0 m | 1,588.8 m |

Bold values pass the diagnostic target. This gives evidence that the current state
is recoverable with coordinated steering and longitudinal control when the racing
teacher starts by approximately 1.4 km. Switching only one action channel does not
solve this trajectory. The tested teachers fail when introduced at 1.5 km, suggesting
that corrections need to start earlier. This is evidence from one initial trajectory,
not proof of an unavoidable physical boundary or of full-lap teacher recovery.
[All 25 handoffs and initial actions](targeted-handoffs.json).

## Offline correction data

Collect teacher targets on the parent's own observations between 1,000 and 1,400 m,
plus teacher recovery trajectories from saved states at 900, 1,100, 1,300 and 1,400 m.
For each saved state, test zero perturbation, lateral offsets of +/-0.1 m and heading
offsets of +/-0.004 rad. Retain teacher trajectories only if they reach 2,100 m; collect
their examples until 2,500 m. The result has **7,140 correction observations**.

Preserve the parent on **4,446 anchor observations**: its successful opening and a
fixed sample of the existing visible-recovery dataset. The nonlinear round also
anchors all ten canonical opening trajectories before 1,000 m, adding 3,522 observations
for **7,968 total anchors**. Distances select offline training data only. Inference
continues to use the original twenty sensors, real fly connectivity, three propagation
rounds and two actions. No track position or teacher action is supplied at inference.

The original correction/anchor data is committed as
`data/demonstrations/targeted-recovery-5856.npz`, including graph, parent, track, teacher-plan
and base-dataset identities. A different parent best is rejected when reusing it.

## Three bounded comparisons

| Completed round | Candidates | Highest canonical mean | Additional validation | Promoted |
|---|---:|---:|---:|---|
| 5,857: anchored final-layer ridge fit | 24 | 777.728 m | No candidate qualifies | No |
| 5,858: anchored nonlinear readout training | 24 | 1,219.114 m | No candidate qualifies | No |
| 5,859: smaller fractions of fitted readouts | 24 | 1,420.014 m | 1,230.508 m vs parent 1,367.632 m | No |

The ridge round freezes the core and first readout layer. It fits final-layer logit
changes toward teacher/parent action mixtures of 0.03, 0.1, 0.3 and 1.0, with anchor
weights 0.1/1/10 and ridge penalties 0.0001/0.01. The nonlinear round optimizes both
existing readout layers while keeping the encoder, graph, edge gains and propagation
exact. It tests mixtures 0.1/0.3, anchor weights 10/100, learning rates 0.00001/0.0001,
and snapshots after 25/100/400 Adam steps, using deterministic 256-example batches.

The last round interpolates 0.003/0.01/0.03/0.1 of each of the top three fitted readouts
from each preceding round. Blending verifies that every non-readout tensor is unchanged.
Two candidates beat the parent's canonical mean. The second averages 1,401.576 m,
but its additional validation mean is 1,335.371 m, also below the parent's 1,367.632 m.
Both are rejected. This is another instance where a higher canonical result alone
does not establish a better saved model.

All candidates drive without assistance on the prescribed ten starts with a 600-second
limit. Up to the three strict canonical improvements receive twenty additional starts,
seed 20261030, and must match or improve the parent's additional-set score. The parent
check is repeated in each round and is identical. These additional starts are a
selection gate, not an independent post-selection audit; they are reused across rounds.
No model is promoted, so no new model-generalization claim is made.

The nonlinear fitting reduces the supervised loss but still worsens driving. One
candidate changes anchor actions by only 0.000609 mean absolute normalized units yet
averages about 759 m. This supports sensitivity to small policy changes; it does not
identify which individual changed neuron or action caused each collision. A furthest
experimental attempt of 1,587.759 m likewise fails the prescribed mean/validation gate.

Full records: [linear fitting](targeted-linear-readout.json),
[nonlinear fitting](targeted-hidden-readout.json), and
[interpolation](targeted-readout-blends.json). Candidate paths in these reports refer
to the original local experiment directories; rejected model files are not bundled.

## Reproduction and next work

With this branch's epoch 5,856 still selected, run each command only after the previous
one completes; choose fresh output directories if these already exist:

```powershell
uv run --no-sync python scripts/diagnose_failure_handoffs.py --output artifacts/failure-handoffs.json
uv run --no-sync python scripts/refine_targeted_readout.py --dataset data/demonstrations/targeted-recovery-5856.npz --output artifacts/targeted-readout --workers 4
uv run --no-sync python scripts/refine_targeted_readout.py --nonlinear --dataset data/demonstrations/targeted-recovery-5856.npz --output artifacts/targeted-hidden-readout --workers 4
uv run --no-sync python scripts/refine_targeted_readout.py --blend-report artifacts/targeted-readout/report.json --blend-report artifacts/targeted-hidden-readout/report.json --output artifacts/targeted-readout-blends --workers 4
```

The helper scripts provide offline diagnostics and experiments rather than changing
the default training recipe. Their readout fitting has not demonstrated improvement.
The next investigation should measure how well neural activities distinguish the
successful opening from recovery states, and consider changes to the trainable sensor
encoding with strong trajectory-preservation checks. More readout-only fitting is
not yet supported by these results. Checkpoint 4 remains in progress.

On Windows with the i5-12600KF, 16 logical CPUs and the existing CPU PyTorch runtime,
round wall times are 83.182 s, 79.163 s and 82.324 s: **244.669 s total**, excluding
deliberate idle time before checking completion and the separate handoff diagnostic.
Four evaluation workers use one inference thread each; optimization uses the bounded
twelve-thread pool and restores it after driving checks. The comparisons comprise
720 canonical attempts and 100 additional-start attempts. These single-run timings
are not a speedup measurement or a fixed CPU utilization guarantee.

Verification: **364 unit tests pass**, with one full-source integration test deselected,
plus Ruff lint/format and whitespace checks. New coverage checks known ridge recovery,
anchoring, exact frozen-core preservation, unchanged parent tensors, saved/reloaded
predictions, zero-correction identity, exact blend endpoints and invalid inputs.
The active environment remains an editable checkout; the saved best's weights and
3D brain telemetry implementation are unchanged.
