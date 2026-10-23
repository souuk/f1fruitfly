# Faster curriculum: protect completion and retain failed candidates

The first 24 m/s cruise trial does not replace the full-lap epoch-6,260 model.
All five checked candidates fail before the finish, despite improving supervised
prediction loss. The validation-gated sequence therefore stops before 36 m/s.
This is a rejected speed experiment, not a faster neural lap record.

All results use updated TUM Shanghai, identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
Physical car dynamics, collision footprint, road and lap validity rules stay fixed.

## The first speed increase

Collect two teacher laps and 128 perturbed sections at a 24 m/s (86.4 km/h) target,
seed 20261106. Both teacher laps complete in **259.982 s and 260.070 s**, and all
128 sections survive. There are **73,278 samples**. Fine-tune epoch 6,260 for 200
epochs with seed 31, learning rate 0.0003, batch size 512 and steering loss weight 64.

| Local epoch | Valid canonical laps | Mean route distance |
|---|---:|---:|
| 1 | 0/10 | 1,614.264 m |
| 50 | 0/10 | 1,583.504 m |
| 100 | 0/10 | **5,186.694 m** |
| 150 | 0/10 | 5,186.605 m |
| 200 | 0/10 | 5,186.527 m |

Every failed attempt has unavailable lap time. No candidate qualifies for the
additional-start gate. The original model retains its 10/10 canonical and 20/20
additional-start completion. The failed trial advances completed global epochs
from 6,260 to 6,460, while selected weights remain epoch 6,260.
[Full rejected trial](cruise-24-trial.json). Trial wall time is **443.865 s**;
collection plus fitting takes **699.721 s** in the Windows execution environment
with eight available logical CPUs, six training threads and single-thread driving.
This is not a controlled speedup measurement.

The [retained-candidate repeat](cruise-24-retained-trial.json) uses the same initializer,
dataset, seed and schedule and reproduces all five canonical scores exactly. Its
464.529 s wall time is a separate run, not an estimate of retention overhead. It
advances the ledger from 6,460 to **6,660**, preserving selected epoch 6,260. It is
not an independent seed comparison.

## Preserve the exact model that failed

Previously imitation training deleted checked candidates after comparing them to
the incumbent. Once the incumbent could finish, every faster failed actor ranked
lower and disappeared, preventing follow-up collection on its late-track states.

`train --evaluation-archive PATH` now retains a byte-identical copy of every checked
actor, including rejected ones, with its global epoch and measured hash. Archives
are published atomically and linked from the driving selection history. A hash
mismatch or collision with different saved bytes fails explicitly. This does not
alter which model becomes best. Isolated curriculum trials enable retention under
their own `candidates/` folder automatically; default ordinary training is unchanged.

Repeat a speed trial with retention, select a failed actor from its report, then
use `collect_failure_recoveries.py --max-speed 24` to label its own independent
starts and retain teacher recoveries that pass the failure region without leaving
the road. Merge those examples with the same-speed base dataset and fine-tune that
actor in another isolated trial. The protected full-lap model remains the comparator.
Successful teacher handoffs are training data, never neural performance records.

If fitting finishes but the final driving gate is interrupted, resume the saved
trial without running more epochs:

```powershell
uv run --no-sync python scripts/train_curriculum_trial.py --validate-only --output artifacts/cruise-24-recovery-training --validation-seed 20261116
```

Use the original additional-start seed. The restart reads the saved training report
and validated private best, reruns both parent and candidate on that start set, and
keeps the completed epoch ledger. It refuses an already completed trial or a changed
incumbent. It does not resume a partially fitted optimizer. Its report marks the
restart and records only the new validation invocation's elapsed time.

The completed recovery procedure can also run as one bounded experiment:

```powershell
uv run --no-sync python scripts/recover_curriculum_trial.py --trial artifacts/cruise-36-trial/report.json --base artifacts/cruise-36-data/demonstrations.npz --output artifacts/cruise-36-recovery
```

This requires a rejected speed trial and its byte-identical base
dataset. It chooses the best checked actor by measured driving score, verifies
its retained hash, graph and track, then collects four independent attempts,
merges accepted teacher labels and fits one separate 150-epoch trial. The teacher
target comes from the original dataset. It retains source hashes, commands,
datasets, step logs and both trial reports. A collection or fitting error stops
the sequence; it never substitutes teacher rescue outcomes for neural scores.
The isolated trial still requires canonical improvement and the additional-start
gate before promotion. Racing-plan datasets also require `--teacher-plan` with
the exact plan hash recorded by that dataset; a cruise dataset cannot use that
override. The command does not repeat indefinitely after rejection. For an interrupted final gate, use the
validation-only restart on the recovery's `training/` folder.

The bounded runner's regression checks cover selecting the strongest measured
actor, rejecting changed weights and wrong-track or already-promoted reports,
rejecting a mismatched base dataset before writing output, preserving the input
trial, stopping after collection failure, and reporting the gated trial's accepted
or rejected result. With the epoch-6,710 bundle, **414 tests pass**, one integration
test is deselected, and Ruff lint/format and whitespace checks pass.

The measured repeat's strongest failed actor is local epoch 100. Four independently
sampled starts produce **26,163** teacher-labeled prefix/recovery examples, including
**36/36 accepted teacher handoffs** passing the failed region. The follow-up model
must still demonstrate its own unassisted improvement. Recoveries sharing a source
trajectory are correlated; held-out supervised episode loss alone is insufficient.

Both inputs are committed for reproducible follow-up:

- `data/demonstrations/conservative-24mps.npz`, SHA-256
  `aa408315799d1d9fe042c54f880d9d4d1d63a5fd9f35746d4bfaface5e7f24f7`.
- `data/demonstrations/conservative-24mps-recovery.npz`, SHA-256
  `92267c34e002b10ef7931f87a253939af9a886de59b32f25ddd0dff65d90a92c`.

Rebuild their merged arrays with the correction-merging script and a fresh output
path. The merged duplicate remains in ignored experiment storage. Path/provenance
metadata can change the rebuilt NPZ file hash without changing observation, action
or episode-ID arrays.

## Bounded optimized-line stages

`RacingConfig.speed_cap_mps` adds an optional planning target bound, applied before
backward braking and forward acceleration propagation. Zero preserves the existing
uncapped planner. It changes offline teacher targets, with no limiter or action
filter added to the car or neural controller.

Capped plans use version 3 and record a matching cap in km/h. Loading rejects
inconsistent versions or cap metadata. Uncapped plans keep version 1/2 and omit the
new field when serialized, preserving their existing format and numerical profile.
The original bundled racing teachers are unchanged.

The retained visible-line plan `data/teachers/racing-cap-48mps.npz` comes from the
existing imitation teacher with a 48 m/s (172.8 km/h) target bound. On two independently
sampled pilot starts, seed 20261118, the teacher completes both laps in **128.430 s**.
[Pilot configuration and outcomes](racing-cap-48-teacher.json). These two demonstrations
do not replace the canonical racing-teacher benchmark or establish neural performance.

Once a full-lap incumbent is ready for the next pace, the same gated stage runner supports:

```powershell
uv run --no-sync python scripts/advance_cruise_curriculum.py --racing-plan src/flydriver/assets/imitation-teacher.npz --speeds 48 60 --epochs 200 --output artifacts/racing-curriculum
```

Each stage retains its generated plan, teacher dataset and checked actors, and only
advances after a canonical improvement passes the separate parent/candidate start set.
A failed stage stops the sequence. This provides a reproducible next experiment,
not a claim that those neural speed stages have succeeded.

Verification: **402 tests pass**, with one full-source integration test deselected,
plus Ruff lint/format and whitespace checks. Coverage checks exact evaluated-byte
archival including rejected candidates, hash mismatch rejection, capped braking-profile
round trips, unchanged uncapped plan formats, mismatched cap/schema rejection and all
retained teacher/demonstration track identities. The active install remains editable.
