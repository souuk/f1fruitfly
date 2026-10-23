# Reliable 153-second neural laps

The 48 m/s centerline curriculum selects global epoch **8,013**, with **10/10
canonical and 20/20 additional completed laps**. Canonical median is
**153.527918 seconds**; additional-start median is **153.442064 seconds**, seed
20261217. This improves the preceding 166.065916-second median by **7.55%** and
the independently reproduced 179.268688-second session baseline by **14.36%**.
The cumulative completed ledger reaches **8,138**, while the faster earlier
epoch remains selected.

All measurements use updated TUM Shanghai:
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
Graph identity remains
`09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.
The physical car, real fly graph, twenty observations, three propagation rounds,
two direct neural actions and ordered full-lap validity rules are unchanged.
The learned controller receives no teacher or track position during evaluation.

## The early fitted actor beats later lower-loss actors

Two centerline teacher laps, seed 20261216, complete in **160.327 and 160.326
seconds**. All 128 perturbed sections survive, including alternating standing
starts. Filtering retains all **67,296 samples / 130 episodes**. Collection takes
**141.855 seconds**, overlapping release verification for the preceding model.
The offline 48 m/s target does not limit the physical car or neural outputs.
These are teacher demonstrations, distinct from neural lap measurements.

Initialize from epoch 7,988 and fit 150 epochs with seed 97, learning rate 0.0001,
batch size 512, steering loss weight 64 and the existing learned positive edge
gains / 128-unit readout. Split by episode: **55,596 training / 11,700 validation
samples**. Use six optimization threads or six single-thread evaluation workers
within the eight-CPU host's default 75% pool.

| Local epoch | Canonical completed laps | Median valid lap | Mean route distance when none complete |
|---|---:|---:|---:|
| 1 | 0/10 | unavailable | 553.235 m |
| 25 | 10/10 | **153.528 s** | — |
| 50 | 0/10 | unavailable | 1,901.869 m |
| 75 | 0/10 | unavailable | 578.581 m |
| 100 | 0/10 | unavailable | 545.066 m |
| 125 | 0/10 | unavailable | 548.101 m |
| 150 | 0/10 | unavailable | 1,491.238 m |

Weighted held-out imitation loss falls from **0.100914** initially to a minimum
of **0.024929**, even as later closed-loop driving fails. This trial supports
retaining early full-lap checkpoints and testing smaller optimization steps at
the next speed, rather than selecting by supervised loss or extending this run.
It does not isolate whether optimizer drift, coverage or action errors dominate
each later failure.

Both parent and candidate complete all twenty additional starts. The existing
completion-first scoring and separate additional-set comparison accept the
candidate. These starts participate in selection; they do not establish arbitrary
disturbance robustness. Fitting and canonical checks take **389.174 seconds**;
the complete trial, including final publication gates and I/O, takes **555.335
seconds**. This is one measured run, without a training-speedup claim.
Runtime is Windows, Python 3.11.15, CPU PyTorch 2.14.1 and NumPy 2.4.6.

Checkpoint SHA-256:
`7c660622c549f32554190bf332f012c8956076488c375a2323b29be26f19a00a`.
The bundle and `data/checkpoints/centerline-lap-8013/` preserve the exact evaluated
bytes and matching global ledger. `data/checkpoints/centerline-48-session/`
preserves both datasets, every checked actor including failures, initial weights,
logs, gate reports and exact experiment commands. The bounded imitation fit is
complete; a new fit starts a fresh optimizer from the selected actor. The earlier
resumable PPO snapshots remain separately preserved.

[Full trial and both gates](centerline-48-trial.json).

## Additional reliability audit

`scripts/audit_recovery_conditions.py` separately measures full laps from each of
the 32 checkpoint gates, plus neural continuations from eight locations along a
completed default-start lap. At each location test no disturbance, lateral shifts
of ±0.5 m, and heading shifts of ±0.02 rad. Snapshot restoration adjusts the
tracker's last position consistently. Footprints initially outside the road are
reported separately from neural failures. No teacher actions are applied.

Disturbed continuations never receive a lap time and cannot promote a checkpoint.
They report only completion of the remaining route, separating undisturbed
controls from legal disturbed starts. The runner validates checkpoint hashes,
uses single-thread workers, saves each completed model's report and supports
cooperative cancellation without accepting a partial continuation. Training
thread counts are restored on exit.

Both measured models pass every bounded audit case:

| Neural checkpoint | Gate-start full laps | Legal disturbed continuations | Undisturbed controls | Outside-road initial footprints |
|---|---:|---:|---:|---:|
| Parent epoch 7,988 | 32/32 | 32/32 | 8/8 | 0 |
| Candidate epoch 8,013 | 32/32 | 32/32 | 8/8 | 0 |

The source locations are the first action boundaries at or beyond 500, 1,000,
1,500, 2,000, 3,000, 4,000, 4,500 and 5,000 m. Every continuation is sensor-only
after its one initial displacement. These results add evidence for the specified
start/displacement set; they are not a statistical estimate of general reliability.
The two-model audit takes **431.961 seconds**, with five one-thread workers and a
single teacher collection process alongside it for part of the run, fitting the
six-CPU pool. This is not a controlled throughput comparison.
[Complete expanded audit](centerline-recovery-audit.json).

```powershell
uv run --no-sync python scripts/audit_recovery_conditions.py --checkpoint parent42=data/checkpoints/centerline-lap-7988/actor.pt --checkpoint candidate48=data/checkpoints/centerline-lap-8013/actor.pt --workers 5 --output artifacts/recovery-audit-new.json
```

The next speed experiment uses a **60 m/s centerline teacher**, a smaller learning
rate and earlier checks. Matching the **100.476-second racing teacher**, beating
it and reaching sub-90-second neural laps remain outstanding.

Release verification: **448 tests pass**, with one full-source integration test
deselected, plus Ruff lint/format and whitespace checks. Six focused audit tests
cover illegal initial footprints, inherited lap-time suppression, unchanged source
snapshots, timeouts, cooperative cancellation and reuse of a real spawned worker.
The active environment remains editable; the previous 166-second release passes
hosted CI and is preserved on `master` before this increment is pushed.
