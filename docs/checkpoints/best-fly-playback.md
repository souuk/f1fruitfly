# Automatic best-fly playback

For the current bundled model and validated laps, see the [full-lap checkpoint](first-neural-laps.md).
The measurements below record the original automatic-playback implementation.

`uv run --no-sync python -m flydriver fly` starts a fresh live attempt using the strongest
saved neural checkpoint. At this update's introduction, the bundled starting best was **global epoch 225** from the completed
500-epoch experiment, SHA-256
`caadd0434ba1eae458c500ef208f3bbb97995d4eee38394514a719a650b21bee`.
Its weights and driving behavior are unchanged: ten starts average 1,043.579 m, with no valid
completed lap. The standard live start reaches 842.489 m; the 1,575.462 m furthest evaluation
attempt uses a different perturbed start. Playback makes fresh sensor-based decisions on the
updated Shanghai circuit and does not perform training or replay a recorded trajectory.

## Persistent selection

The package includes matching weights and `assets/best-fly.json` with their ten-start evaluation
and epoch counts. New CLI training uses `artifacts/best-fly.json` and immutable, hash-named weight
snapshots under `artifacts/best-fly/`. A checkpoint is only published after its snapshot exists;
the manifest is atomically replaced. Existing readers retain a valid snapshot during promotion.
Short retries handle transient Windows file-reader/scanner locks. A per-store OS lock allows
one training writer while viewers read freely; interruption releases the lock automatically.

Candidate checks always use the same ten fixed Shanghai starts and a 600-second limit. Rank:

1. Higher valid-lap completion rate.
2. Faster median valid lap time when any lap completes.
3. Greater mean route distance when no lap completes.

Ties and regressions retain the incumbent. The original source filename, modification time,
number of epochs, peak speed and lowest imitation loss do not determine the winner. Metadata,
hashes, graph/track identity, fixed starts and metric aggregates are checked before selection.
Malformed records fail explicitly. A stronger bundled release can supersede a local winner
without rewinding the local epoch counter.

Default `fly`, `watch --fly`, learned `evaluate`, and no-argument training initialization resolve
the same winner. Explicit `--checkpoint` and `--initialize-from` remain available. Custom-graph
experiments use explicit outputs and do not update the bundled graph's best-fly record.
`--output` chooses the per-run experiment file, not the winner's location. Loss-based output
selection still cannot promote a worse driver to the default fly.

## Epoch accounting and continuation

The initial ledger records 500 completed training epochs and selected epoch 225. Another
500 epochs are globally numbered 501–1000. For example, a winning checkpoint at local epoch
371 becomes global epoch **871**, and subsequent launches use it even if training later gets
worse. Completed epoch counts are persisted even when no candidate improves; interruption in
the middle of an epoch does not count that incomplete epoch. Each invocation still creates
a fresh Adam optimizer and cosine schedule, rather than restoring optimizer state.

Checks run at local epoch 1, each configured evaluation interval (default 50), and the final
epoch. Therefore "best" refers to the evaluated saved candidates. Set `--evaluation-interval 1`
to check every epoch, at the cost of ten driving attempts per epoch. A running viewer keeps
its loaded weights; relaunch it to load a new winner. All state belongs to the current working
folder, so launch training and playback from the same project directory.

If an entire continuation regresses, both automatic playback and the default driving-selected
run output retain the initial incumbent. Research runs with a different explicit initializer
can keep their own per-run selected output while the default fly stays on the global winner.
The terminal identifies the chosen global epoch. Initial epoch 225 remains experimental;
this update does not establish a valid completed neural lap.

## Verification

- 258 regression tests pass; one full-source connectome integration test is deselected.
  Tests cover promotion and regression across sessions, the example epoch 871 selection,
  global counters, completion/time/distance ordering, ties, loss-only outputs, interruptions,
  simultaneous writer rejection, stable reader snapshots, incompatible/corrupt records,
  output collisions, and transient/persistent Windows replacement locks.
- A real one-epoch CLI continuation ran in an isolated working directory with the existing
  corrected-track curriculum. Its global counter advanced from 500 to 501. The new candidate
  averaged 757.261 m, so the following live launch retained the 1,043.579 m epoch-225 model.
  This smoke test did not advance the user's project ledger or replace its selected weights.
- The default live command and one-start evaluation load the exact epoch-225 bytes and reproduce
  that checkpoint's standard-start route distance. Bounded headless playback passes.
- Ruff lint/format, whitespace checks, source/wheel builds, and isolated installed-package
  selection checks pass. Neural connectivity, sensing, physics and runtime actions are unchanged.

Measured driving evidence is in [current fly evaluation](current-fly-evaluation.json) and the
[500-epoch experiment](shanghai-500-epochs.md). The earlier cleanup's recovery baseline remains
documented separately. Test and package smoke outputs are local under `artifacts/current-best-*`.
