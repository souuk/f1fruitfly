# Conservative full-circuit curriculum

This experiment starts with reliable low-speed driving rather than further local
corrections of the fragile racing checkpoint. It uses the existing 256 fly neurons,
real edge pattern/directions/signs, positive learned gains, three propagation rounds,
128-unit readout and twenty sensor inputs. Car physics, collision and lap rules stay
unchanged. Teacher geometry and recovery snapshots are offline training tools only.

All collection and evaluation use updated TUM Shanghai, identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.

## Initial teacher dataset

The conservative pure-pursuit teacher targets at most 15 m/s (54 km/h), with minimum
7 m/s, grip fraction 0.6, lookahead 0.65 seconds and braking estimate 8 m/s².
Collect two complete laps and 256 perturbed 15-second sections, with seed 20261102.
Sections cover all 32 starting gates eight times, with lateral offsets, heading
errors and initial speeds between 7 and 24 m/s. The two full teacher laps take
**377.793 s and 377.704 s**. All 256 sections survive without leaving the road.

The result contains **137,942 samples**, captured at 30 Hz in 258 independent
episodes. Collection takes **140.222 s** in the Windows CPU execution environment.
These are teacher demonstrations, not learned-policy lap records.

The committed dataset is `data/demonstrations/conservative-15mps.npz`, SHA-256
`ec7fb4dc4fb5f4021d56626576080f9e5b33a000d6046f493462a7ba0d31e970`.
[Collection configuration and episode outcomes](conservative-15mps-collection.json).

```powershell
uv run --no-sync python -m flydriver collect-demos --output artifacts/slow-teacher-15.npz --target-speed-kmh 54 --laps 2 --sections 256 --standing-starts --seed 20261102 --report artifacts/slow-teacher-15-collection.json
uv run --no-sync python scripts/train_curriculum_trial.py --dataset data/demonstrations/conservative-15mps.npz --output artifacts/slow-curriculum-repeat --epochs 400 --evaluation-interval 50 --seed 17
```

The trial uses a fresh controller when `--initialize-from` is omitted. Each invocation
starts a fresh Adam optimizer and cosine schedule. Whole episodes, rather than individual
samples from the same trajectory, separate training and supervised validation. The initial
trial uses learning rate 0.003, batch size 512, steering loss weight 64 and no mirroring.

## Isolated selection and speed stages

`scripts/train_curriculum_trial.py` trains against a private best store seeded from
the protected incumbent. Every driving check uses ten canonical starts and the
600-second limit, with completion ranked first, then median valid time, or mean
distance when none complete. Both partial attempts and failed laps have unavailable
lap times. Local candidate improvements cannot change the user's active default.

After fitting finishes, a strictly better canonical candidate and its parent receive
twenty additional starts from the same separate seed. The candidate must match or
improve the parent's additional-set score before publication to the active best store.
This additional set is a selection gate, not a blind post-selection audit. A fresh
audit needs a separate seed after selection.

The global epoch ledger advances for completed fitting epochs even if fitting is
interrupted or additional validation fails. Nested writer locks prevent overlapping
training writers, and the requested thread pool is restored on exit. Default training
uses 75% of available logical CPUs: this execution environment reports eight and
uses six training threads. Driving inference is single-threaded.

Once the saved incumbent completes all ten canonical laps, bounded speed stages can
run without manual polling:

```powershell
uv run --no-sync python scripts/advance_cruise_curriculum.py --output artifacts/cruise-repeat --speeds 24 36 --epochs 200
```

Speeds are metres per second. Each stage collects two teacher laps and 128 sections,
then fine-tunes the saved best with learning rate 0.0003 and a fresh optimizer. It
has its own collection/training seed and additional-start validation seed. A stage
that does not improve both selection gates stops the sequence. Datasets from different
cruise targets are kept separate: mixing them would give conflicting pedal targets
for otherwise identical observations on a straight.

## Collecting corrections near later failures

The ordinary `collect-demos` command now accepts `--policy-lap-seconds`, from any
positive value up to 600 seconds. Its default remains 200 for existing collection
recipes. This matters for a slow controller: the 200-second cutoff can precede a
late-track failure by minutes, excluding the very states needing correction.

For more focused recovery collection:

```powershell
uv run --no-sync python scripts/collect_failure_recoveries.py --checkpoint PATH_TO_ACTOR --output artifacts/late-recoveries.npz --max-speed 15 --attempts 4
```

The source checkpoint must remain unchanged during collection. Independently sampled
starts use seed 20261104 by default. Label the fly's own observations with the teacher,
omitting the final three seconds of a failed trajectory. Restore valid snapshots at
least 3/6/9 seconds before failure, with zero or paired lateral/heading perturbations.
Only retain teacher recoveries that pass the failed region by 250 m without failure,
or finish the ordered lap after handoff. Invalid off-road perturbations and failed
recoveries contribute no training examples. Sample at 15 Hz and preserve episode IDs.
An assisted continuation is never a neural full-lap performance record.

The helper is an optional data-collection experiment; it does not change live inference
or automatically train or promote weights. The existing correction-merging script can
combine its ordinary episode-based archive with a same-speed base curriculum.

Verification of the collection and isolation changes: **392 tests pass**, with one
full-source integration test deselected, plus Ruff lint/format and whitespace checks.
Coverage includes preservation of the active best and completed epochs through
rejection, interruption and failed validation; stopping a speed sequence after a
rejected stage; pre-failure snapshot timing; and actually collecting past 200 seconds.
