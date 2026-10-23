# Recovery curriculum experiment

The new training mode addresses the measured fragile path and the gap between assisted
section practice and unrestricted driving. It preserves the existing graph, sensor schema,
actor architecture, physics, collisions and ten-start best-promotion protocol.

## Training changes

Select `--curriculum recovery` explicitly. Initial comparisons did not beat the incumbent,
so the final implementation keeps `sections` as the default. Missing curriculum fields
also mean `sections`, so pre-existing sessions resume their original behaviour.
`--resume` rejects fresh curriculum, assistance and reward overrides.

Before optimization, collect one unassisted attempt from the starting best's strongest
fixed start. Retain complete car, tracker and simulation-time states every 40 m, beginning
at 100 m and excluding the final approximately 140 m. The resulting bank records its
source checkpoint hash, track/graph identities and a content checksum. It lives inside
each resumable checkpoint, independently of later best-model promotions.

Half of early-stage resets sample this bank, weighting the measured difficult approaches
more heavily, and perturb position by up to 10 cm and heading by up to 0.25 degrees.
The original velocity, steering, lateral slip and yaw are retained. Tracker history moves
with a positional perturbation to preserve continuity. Inherited progress/checkpoints
never earn reward or immediately satisfy the section goal; only new progress counts.
Each recovery attempt receives a fresh lesson-duration budget from its saved time.

Recovery starts always use the fly's own pedal. Other section starts retain temporary
braking, with its blend strength falling linearly to zero over the first 20,000 total
environment decisions by default. The fade counter persists across reset and resume.
Final-stage driving has no automatic braking. Curriculum advancement uses 32 fixed
perturbed recovery attempts without pedal assistance, separate from full-lap promotion.

An optional `--clearance-weight` penalizes the square of `(1 - margin / 0.75)` when the
full footprint is within 0.75 m of the road edge. It is integrated per simulation second,
does not reward stationary survival, and leaves ordinary evaluation observations and
rewards unchanged. Its default is zero pending the separate comparison.

## Verification and comparison

The initial implementation passes **340 tests**, with one full-source integration test
deselected, plus Ruff lint/format and whitespace checks. Added coverage checks bank
identity/corruption, actual high-speed states, inherited-progress exclusion, continuous
perturbed resets, assistance fading, isolated clearance shaping, legacy settings and
bit-for-bit next-update resume including optimizer, RNG, fade and future reset choices.

The benchmark compares the original section trainer, recovery practice, and recovery
with clearance weight 2. Each trial starts from the same frozen best weights, uses
the same budget and optimizer settings, and evaluates the same unassisted ten starts.
Seeds 7 and 19 are tested separately. Its isolated stores prevent one trial's winner
from changing another's initialization; actual optimization passes still advance the
global epoch ledger. A candidate can only replace the real saved best through the
normal measured driving comparison. The measured results follow below.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
uv run --no-sync python scripts/benchmark_recovery_training.py --output artifacts/recovery-comparison --timesteps 20480 --seeds 7 19
```

All measurements use updated Shanghai identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
The Checkpoint 4 full-lap requirement remains outstanding.

## Reference-action anchoring

`--anchor-weight` optionally adds a fixed-reference auxiliary loss at each PPO Adam step.
The bank retains every second observation/action from the original best attempt. Sample
64 pairs per optimizer step and penalize half the squared action difference, scaled by
the original exploration standard deviations (0.03 steering, 0.1 pedal). The coefficient
controls how strongly PPO retains the original decisions. This is a fixed-covariance
Gaussian action divergence, not a claim about the full changing exploration distribution.

The auxiliary gradient joins PPO's gradient before Adam and is clipped again using
PPO's existing norm bound. The temporary optimizer hook is removed even on failure.
Coefficient, reference arrays, optimizer and RNG survive resume; an exact next-update
test covers anchoring too. Exported driving actors have no reference-data dependency.
The default coefficient is zero pending the anchored comparison; it requires recovery
mode so that its frozen reference bank is available.

## Completed bounded experiments

Ten fresh trials used 20,480 decisions each, four environments, 256 steps per worker,
four optimizer passes per update, learning rate 0.00001, evaluation every ten updates,
and seeds 7 and 19. Each starts from the identical epoch-4,254 weights. Two canonical
ten-start evaluations are made per trial. Values below are the stronger evaluated mean
from those two checkpoints, not a claim of generalization beyond the fixed starts.

| Training variant | Seed 7 strongest mean | Seed 19 strongest mean |
|---|---:|---:|
| Original sections | 788.505 m | 733.417 m |
| Recovery + fading assistance | 763.441 m | 768.705 m |
| Recovery + clearance weight 2 | 801.683 m | 764.289 m |
| Recovery + clearance 2 + anchor 0.1 | 641.365 m | 641.350 m |
| Recovery + clearance 2 + anchor 10 | **1,085.105 m** | 784.929 m |
| Preserved incumbent, epoch 4,254 | **1,163.112 m** | Same frozen model |

The strongest experimental checkpoint is global epoch **5,694**, at 20,480 decisions
in the strong-anchor seed-7 trial. Its furthest attempt reaches **1,580.323 m**. It has
no completed lap and does not beat the incumbent's mean. One further 20,480-decision
continuation of that trial evaluates at means 640.944 m and 835.740 m. Every trial and
the continuation finish normally in stage 0; no candidate is promoted.

Thus recovery and margin shaping alone do not solve the measured instability at this
budget. Strong anchoring retains more useful behaviour in one seed, but this is not a
reliable improvement, and extending that trajectory does not recover the gain. The
final default remains the original sections mode; all new options are explicit experiments.
No unassisted lap exists yet. More unchanged training is not an established fix.

In total these experiments collect **225,280 decisions** and perform **880 PPO optimizer
passes**, advancing the global ledger from 4,974 to **5,854** while retaining best epoch
4,254 and its exact weights/hash. The trials use the same local i5-12600KF / 16 logical
CPU runtime as the earlier checkpoint: four one-thread workers, one-thread driving
inference, and twelve optimizer threads (75% budget). This is not a fixed utilization
quota or a controlled throughput speedup comparison.

Measured rollout/optimization time totals **204.139 s**; validation totals **252.607 s**;
the comparison drivers plus continuation take **567.180 s** overall. Approximately
110.434 s is setup, state serialization and other overhead. Deliberate idle time while
waiting to inspect completion is excluded. The original sections and recovery variants
use different lesson-validation workloads, so their evaluation times are not directly
comparable performance benchmarks. Two seeds and this bounded budget do not establish
convergence, optimal hyperparameters or the impossibility of improving the policy.

All full recorded trials and the continuation are in
[recovery-comparison.json](recovery-comparison.json), including configuration, initial
weights, training diagnostics, unassisted runs and separately labeled section checks.
Three complete resumable snapshots are archived:

- `data/checkpoints/recovery-strong-best-trial/`: global 5,694, the strongest measured
  experimental actor with its optimizer and frozen reference data.
- `data/checkpoints/recovery-strong-continuation/`: its completed 40,960-decision continuation.
- `data/checkpoints/recovery-sections-control/`: the seed-7 original-sections control.

The ordinary `fly` command still selects epoch 4,254, never an experimental archive by
its filename. To inspect the strongest experiment, pass its archived `actor.pt` explicitly;
its manifest identifies the exact snapshot path. To resume it, use its `latest.json`
and a new local output directory. Resume preserves its original anchor, bank and optimizer.

During final verification the active environment was found to contain an outdated
noneditable package lacking `brain_view.py`. Reinstalling this checkout editably restored
the 3D panel; a headless `uv run --no-sync ... fly` frame was visually verified with its
brain atlas, circuit map and neural metrics intact. The saved best weights were unchanged.
Development guidance now keeps wheel verification separate from the user's active environment.

Final verification: **340 tests pass**, with one full-source integration test deselected,
using the development and data extras. Ruff lint/format and whitespace checks pass.
Archived snapshots pass production checksum/runtime checks and restore their actor,
optimizer, reference bank and exact saved observations. The editable installed CLI
exposes the new flags and selects the unchanged best model for playback.
