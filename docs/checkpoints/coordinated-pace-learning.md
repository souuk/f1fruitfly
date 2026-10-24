# Train coordinated pace on unassisted full laps

The selected neural actor improves the canonical median from **149.350193 to
149.179625 seconds**. It completes **10/10 canonical and 20/20 additional
selection laps**, with additional-start median **149.179862 seconds**. A fresh
seed-20261120 audit completes **20/20** at **149.179539 seconds**, compared with
149.360332 seconds for the session parent on the same starts. These small start
perturbations do not establish recovery from arbitrary mid-lap disturbances.

The selected global epoch is **9,360**; the completed ledger is **9,488**.
Checkpoint SHA-256:
`04579d771418c493b7181f4c7897ebfe69750f96fa824f9b15c00c39091e6ff9`.
The saved actor, bundle and manifest identify the same evaluated bytes. All
measurements use updated Shanghai
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`
and graph `09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.
Road geometry, car forces, twenty observations, fixed graph pattern/signs,
three propagation rounds and direct two-action inference are unchanged.
No teacher acts during PPO collection or learned evaluation.

## Address the training/evaluation mismatch

Fresh PPO sessions previously always started at curriculum stage 0: short,
slow sections, even when the initializer already completed full laps. Stage
progression required two successful checks per stage. This is appropriate for
initial learning but gives a reliable faster actor limited practice at its real
operating speeds during a short continuation.

`PPOConfig.initial_stage` and CLI `--initial-stage 3` now allow an explicit start
on unassisted full laps. Stage 0 remains the default. Invalid stages fail before
workers start; resume restores the saved stage/configuration. Tests exercise
interruption, worker snapshots and resume from both beginner and full-lap starts.

At stage 3, the ten-start full-lap check now also supplies the curriculum success
measure, labeled `canonical_full_laps_reused`. There is no later stage to unlock.
This removes an additional serial set of 32 curriculum continuations; it does
not remove the canonical or twenty-additional-start promotion gate. Earlier
stages retain their section/recovery assessments. Final-stage curriculum reports
must not be interpreted as independently measured disturbance-recovery results.

## Bounded PPO and rejection of regressions

Start from epoch 8,446 with four environments, 512-step rollouts, batch size 256,
four optimizer passes per update, learning rate 0.000003, seed 131, zero braking
assistance, clearance weight 2 and fixed-reference action anchor weight 0.1.
Training adjusts the ordinary fly actor's encoder, existing edge gains and
readout together. Driving uses single-thread inference; optimization restores
the twelve-thread budget. A private best store prevents a candidate from
replacing the global default before the separate promotion gate.

| Cumulative PPO decisions | Canonical completion | Median valid lap |
|---:|---:|---:|
| 16,384 | 10/10 | 149.336297 s |
| 32,768 | 0/10 | unavailable |
| 49,152 | 0/10 | unavailable |
| 65,536 | 10/10 | 149.425340 s |
| 114,688 | 10/10 | 149.258181 s |
| 229,376 | 10/10 | 149.219804 s |
| 262,144 | 10/10 | **149.179625 s** |
| 327,680 | 10/10 | 149.755888 s |

The first invocation completes 65,536 decisions and 128 optimizer passes. The
16,384-decision candidate passes its twenty-start comparison and is published
at global epoch 8,580. The invocation takes **543.355 seconds**, including
**48.342 seconds** in the collection/optimization loop and **407.181 seconds**
in canonical plus the original separate curriculum checks.

After the rejected imitation experiment below, resume the same optimizer,
random state and workers for 262,144 additional decisions. The continuation
takes **641.825 seconds** including its final promotion gate. Across both
invocations, collection/optimization totals **240.932 seconds**, evaluations
total **758.118 seconds**, and optimizer passes total **640**. Timings include
simulation in the training loop; they are not training-only neural update times.
The continuation changes evaluation overhead and budget, so these numbers are
not a controlled throughput comparison or a claimed training speedup.

Eight of twenty canonical candidate checks fail every lap. The strongest
candidate's twenty-start median is 149.179862 seconds versus 149.335633 for
the preceding winner. Full completion remains the first selection criterion.
The final optimizer actor regresses and does not become the default.

## Test coordinated racing-line corrections

The preceding direct racing-line trial's strongest failed candidate reaches
about 5,185 m. Four independent attempts with the exact matching racing teacher
produce **36/36 successful offline rescues** and **13,920 labels**. Combine those
with the original racing curriculum and fit for **300 epochs**, learning rate
0.0001, full teacher targets and evaluation every 25 epochs, seed 137.

All thirteen checked candidates fail all canonical laps (**0/130**). The
strongest early check reaches only about 318 m on average. Despite lower
supervised error, this fit destroys reliable closed-loop steering, so it is
rejected. Collection takes **38.134 seconds** and training with canonical
checks **300.775 seconds**. The 300 completed dataset epochs remain in the
cumulative ledger, separately documented from the 640 PPO optimizer passes.

## Why the pace plateau remains

The [measured speed profiles](racing-profile-refinement.md) show that the
parent fly settles near 210–220 km/h on long straights, using full throttle on
about 9% of decisions. The racing teacher reaches about 346 km/h and uses full
throttle on about 52%. The simulated car can go faster: there is no 225 km/h cap.

The neural controller inherited conservative centerline speed targets. Faster
pedal proposals reach corner entries outside its reliably learned steering
states; coordinated teacher fitting has also repeatedly lost lap completion.
This is measured evidence of a training/distribution problem, not proof that
the architecture cannot improve. Starting PPO at full-lap speed addresses one
training mismatch, but the measured improvement remains only 0.114% in this
batch. More steps alone have not produced a substantially faster racing line.

The teacher additionally has full track geometry and a braking plan; the
stateless fly receives only current road rays out to 180 m and vehicle motion.
The effect of this information gap has not been isolated. A controlled
observation/memory or wiring comparison would be needed before claiming a
fundamental sensor or fly-connectome limit. The teacher itself is about 100.5
seconds, so reproducing it would still fall short of sub-90 seconds.

## Evidence, resumption and verification

`data/checkpoints/coordinated-pace-learning-2026-10-23/` contains all evaluated
PPO and imitation actors, all invocation reports, datasets, runner copies,
test logs and a byte-exact inventory. It retains the latest complete PPO
optimizer/RNG/worker snapshot; intermediate automatic snapshots remain local
and are inventoried with their retention status. The archived latest pointer
passes the normal session hash/version validator after copying.

Copy the archive before resuming; committed evidence should remain immutable:

```powershell
Copy-Item -Recurse data/checkpoints/coordinated-pace-learning-2026-10-23/unassisted-full-lap-ppo artifacts/pace-next
uv run --no-sync python scripts/train_pace_ppo.py --output artifacts/pace-next --resume --timesteps 65536 --workers 8
```

The runner restores saved learning settings and rejects fresh learning-rate,
anchor or seed overrides during resume. The selected best actor and the
optimizer's latest actor are different; default playback loads the validated
best. [Complete measurements](coordinated-pace-learning.json).

Runtime: Windows 26200, Python 3.11.9, CPU PyTorch 2.14.1, NumPy 2.4.6, sixteen
available logical CPUs, twelve training threads, eight single-thread driving
workers and two fresh-audit workers. The active install remains editable.
**476 non-integration tests pass**, one integration test is deselected, in
**44.31 seconds**. Ruff lint/format and whitespace checks pass. Sub-90-second
neural laps remain outstanding.
