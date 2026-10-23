# Recovery curriculum experiment

The new training mode addresses the measured fragile path and the gap between assisted
section practice and unrestricted driving. It preserves the existing graph, sensor schema,
actor architecture, physics, collisions and ten-start best-promotion protocol.

## Training changes

Fresh CLI sessions default to `--curriculum recovery`. The Python configuration's missing
curriculum field still means `sections`, so pre-existing sessions resume their original
behaviour. `--resume` rejects fresh curriculum, assistance and reward overrides.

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
normal measured driving comparison. Results will be recorded after the bounded run.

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
