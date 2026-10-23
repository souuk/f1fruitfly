# Sensor encoder investigation

The saved best stays at epoch **5,856**, with **0/10 completed neural laps** and
**1,377.828 m** mean route distance on the canonical ten starts. Eighteen encoder
correction candidates regress. The completed refinement ledger advances to **5,860**;
this counts one search round, separately from its 18 fitness probes and Adam steps.

All measurements use updated TUM Shanghai identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
The graph, 20 sensors, three propagation rounds, vehicle and collision rules are unchanged.

## Does the encoder lose sensor distinctions?

Sample 512 observations from the existing visible-recovery curriculum and 512 from
the targeted-recovery dataset, with seed 20261031. Compute the exact local Jacobian
from all twenty sensor values to the encoder and each graph layer analytically.

| Dataset | Encoder activations with absolute value above 0.99 | Median final-layer numerical rank |
|---|---:|---:|
| Visible recovery | 65.6% | 20/20 |
| Targeted correction states | 67.4% | 20/20 |

The numerical rank uses singular values above 0.0001 times each sample's largest
value. Despite substantial saturation, the median sampled Jacobian retains all
twenty sensor directions through three graph rounds. This rules out simple local
rank collapse at the median sampled state; it does not establish global observability,
good conditioning for learning, or stable feedback control. Derivatives treat the
twenty inputs independently, rather than asserting every perturbation is physically
reachable. [Layer statistics and singular values](sensor-encoding-diagnostic.json).

## Encoder-only correction trial

Use the same 7,140 teacher correction samples and 7,968 anchors as the previous
nonlinear-readout experiment. Train an additive linear encoder correction in
standardized sensor coordinates. Fold it into the ordinary saved encoder before
driving. Existing graph weights, edge gains and readout tensors stay bitwise unchanged;
the parent model is not mutated. Inference uses the ordinary existing controller.

Test teacher target mixtures 0.1/0.3/1, anchor weights 1/10, and snapshots at
25/100/400 Adam steps, with learning rate 0.0001, batch size 256 and steering loss
weight 64. Both correction and anchoring operate on pre-tanh action logits. These
are offline fitting settings, not a guaranteed bound on runtime action changes.

All eighteen saved candidates receive the canonical ten unassisted starts and
600-second limit. Their mean route distances range from **553.998 to 845.321 m**.
The strongest is still 38.6% below the parent, so none qualifies for candidate
additional-start validation or promotion. Failed attempts have no lap time. The
parent alone is rechecked on twenty additional starts, seed 20261030.
[Complete trial](encoder-recovery-trial.json).

The strongest candidate reduces correction logit MSE from 0.152047 to 0.122908.
Its mean anchor action change is 0.009707, with maximum 0.491497. Average anchoring
therefore does not tightly preserve every opening decision. Its maximum action
difference between the fitting expression and folded checkpoint on correction samples
is 0.000007391; actual selection always uses the saved, folded checkpoint.

This trial does not support further unchanged local correction fitting. A fresh,
slower teacher curriculum is the next experiment: first establish stable full-lap
control, then increase speed. No lap completion or speed improvement is claimed here.

## Runtime and reproduction

Trial wall time is **85.172 s** in the Windows execution environment, with eight
available logical CPUs and CPU PyTorch 2.14.1. Optimization uses the bounded six-thread pool; four evaluation workers
use one inference thread each. The coordinator restores the training pool on exit.
There are 180 candidate attempts and 20 parent validation attempts. Timing includes
fitting, collection of additional prefix anchors, evaluation and checkpoint I/O. It
is a single-run measurement, not a speedup claim.

```powershell
uv run --no-sync python scripts/diagnose_sensor_encoding.py --output artifacts/encoding.json
uv run --no-sync python scripts/refine_targeted_readout.py --encoder --dataset data/demonstrations/targeted-recovery-5856.npz --output artifacts/encoder-recovery-repeat --workers 4
```

Choose a fresh output directory for the second command. It preserves the incumbent
and counts a new completed refinement round. The active environment was restored to
an editable checkout install so `uv run --no-sync` uses current source and telemetry.

Verification: **378 tests pass**, with one full-source integration test deselected,
plus Ruff lint/format and whitespace checks. Tests compare the analytic Jacobian
against autograd, check learned encoder corrections and checkpoint reloads, and
verify exact preservation of the parent, graph and readout. The asset guard now
validates the recovery archive's actual correction/anchor schema instead of trying
to read it as an episode-based imitation dataset. Malformed sensors, actions,
track and parent identities are rejected.
