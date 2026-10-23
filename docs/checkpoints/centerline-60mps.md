# Reject the direct 60 m/s speed step

The protected epoch-8,013 fly retains its **153.527918-second canonical median**
and **30/30 completed publication-gate laps**, plus the separately measured
32/32 checkpoint-gate starts and 32/32 disturbed continuations. The direct
60 m/s fit completes **0/110 checked attempts** and is rejected. All failed
attempts have unavailable lap times. The cumulative ledger advances from
**8,138 to 8,238**, with the selected weights unchanged.

Track identity:
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
Graph identity:
`09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.
Retained checkpoint SHA-256:
`7c660622c549f32554190bf332f012c8956076488c375a2323b29be26f19a00a`.

## A bounded smaller-step trial

The earlier 48 m/s trial succeeds at local epoch 25 and regresses later despite
lower supervised loss. Predeclare a smaller learning rate and earlier driving
checks for the next speed: **100 epochs**, learning rate **0.00003**, evaluation
every **10 epochs**, seed **101**, batch size 512 and steering loss weight 64.
Initialize from epoch 8,013 and preserve its neural architecture and edge gains.

Collect two 60 m/s centerline teacher laps and 128 perturbed sections with
alternating standing starts, seed 20261218. Both teacher laps complete in
**152.662 seconds**; every section survives. All **66,836 samples / 130 episodes**
are retained. The episode split gives **55,136 training / 11,700 validation samples**.
Collection takes **215.645 seconds**, overlapping the expanded reliability audit.

| Local epoch | Completed canonical laps | Mean route distance |
|---|---:|---:|
| 1 | 0/10 | 551.587 m |
| 10 | 0/10 | 631.321 m |
| 20 | 0/10 | 2,153.596 m |
| 30 | 0/10 | **4,808.360 m** |
| 40 | 0/10 | 4,481.618 m |
| 50 | 0/10 | 2,241.367 m |
| 60 | 0/10 | 1,463.945 m |
| 70 | 0/10 | 2,561.742 m |
| 80 | 0/10 | 1,592.778 m |
| 90 | 0/10 | 1,741.853 m |
| 100 | 0/10 | 1,580.506 m |

No actor earns an additional-start gate. The smaller step and earlier checks
are insufficient in this trial. Fitting plus canonical checks takes about
**436.4 seconds**, and the complete invocation takes **440.025 seconds**. Runtime
is Windows, Python 3.11.15, CPU PyTorch 2.14.1 and NumPy 2.4.6, with eight available
CPUs and a six-thread optimization / single-thread-worker pool. These are single
measurements, without a throughput comparison.

The raw and accepted data, all eleven checked actors, initial actor, protocol,
logs and reports remain under `data/checkpoints/centerline-60-session/`.
[Complete rejected trial](centerline-60-rejected-trial.json). Copy that archive to
the original `artifacts/centerline-60-session/` path in a fresh checkout before
using reports that refer to its candidate paths.

## Preserve exact teachers during recovery

Recovery previously routed only a centerline teacher's maximum speed. That would
silently lose nondefault braking, lookahead, minimum-speed or grip settings.
The bounded recovery runner now writes the full validated `TeacherConfig` to
JSON and passes it to `collect_failure_recoveries.py --teacher-config`. It remains
mutually exclusive with `--max-speed` and `--teacher-plan`. Racing-plan recovery
still requires the original plan hash.

The correction merger verifies matching teacher configurations and plan hashes
before writing combined data. When it collects new labels, it resolves the
teacher from the base dataset and validates its racing-plan hash before driving.
Mismatched labels cannot silently retain the base dataset's teacher provenance.

The driving CLI accepts `--braking-deceleration` for explicit centerline teacher
collection/evaluation with `--target-speed-kmh`. It rejects neural evaluation,
ambiguous teacher selection, racing-plan conflicts and nonpositive/nonfinite
targets. This changes offline labels only. Defaults, sensor observations, vehicle
forces and learned-policy action application are unchanged.

## Bounded braking probes and next experiments

Three default-start teacher laps hold the 60 m/s speed target and path fixed:

| Offline braking target | Teacher completion | Valid lap |
|---|---:|---:|
| 8 m/s² | 1/1 | 152.663 s |
| 12 m/s² | 1/1 | 146.937 s |
| 16 m/s² | 1/1 | 143.747 s |

These are teacher-only pilots, not neural performance or a full reliability gate.
[All probe results](centerline-braking-pilot.json). As scale intuition, constant
deceleration from 60 to 15 m/s needs about 211 m at 8 m/s² or 105 m at 16 m/s²,
against the existing 180 m ray range. Actual acceleration depends on the unchanged
vehicle and tire forces; this calculation does not establish fully observable
teacher targets or explain every failed neural action.

Next, run one bounded recovery from the retained local-epoch-30 actor, using its
matching 60 m/s teacher and new independent source starts. Separately validate a
16 m/s² teacher curriculum with two laps and 128 sections before considering a
neural fit. Neither experiment may replace the incumbent without both standard
completion-first gates. The **100.476-second racing teacher** and sub-90-second
neural goals remain outstanding.

The separate stronger-braking collection is now complete: seed 20261222,
60 m/s target, 16 m/s² braking target, two teacher laps and 128 sections with
alternating standing starts. Both laps complete in **143.746612 / 143.751327
seconds**, and all sections survive. The accepted data has **66,302 samples /
130 episodes**, with no rejected episodes. Collection takes **138.360 seconds**,
overlapping tests. Raw/accepted datasets, metadata and logs are preserved under
`data/checkpoints/centerline-braking-16-preparation/`.
[Full collection](centerline-braking-16-collection.json).

```powershell
uv run --no-sync python -m flydriver collect-demos --target-speed-kmh 216 --braking-deceleration 16 --laps 2 --sections 128 --standing-starts --seed 20261222 --output artifacts/braking-16-raw-new.npz
```

Verification: **464 non-integration tests pass**, one integration test is
deselected, and Ruff lint/format and whitespace checks pass. New coverage rejects
teacher/plan mismatches without mutating source data, preserves nondefault braking
and lookahead through recovery, rejects ambiguous or invalid braking options, and
keeps those settings out of learned evaluation. The default checkpoint bytes stay
unchanged; only its completed epoch ledger advances. The active install remains
editable. The preceding 153-second release also passes hosted CI and is preserved
on `master` before this increment is pushed.
