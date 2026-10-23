# Checkpoint 4: assisted PPO

Status: **complete through the later [full-lap PPO pilot](full-lap-ppo-pilot.md)**.
That pilot demonstrates an actual stop/load/resume and a small improvement from
179.339 to 179.269 seconds with 30/30 unassisted validation laps. The historical
initial experiment below did not meet those driving criteria.

Update: [epoch 4,254 and subsequent completed sessions](ppo-4254-checkpoint.md) records
the first unassisted mean-distance improvement and the then-bundled best. The
initial pilot results below describe the earlier epoch-225 starting point.

Latest bundled best: [epoch 7,035 after 36 m/s failure-state recovery](faster-neural-laps-36mps.md).
It completes all ten canonical and twenty additional starts. PPO improvement over this
new full-lap baseline has not yet been demonstrated.

The [targeted recovery follow-up](targeted-recovery.md) records early teacher handoffs
and 72 rejected readout candidates. It preserves epoch 5,856 and advances the completed
refinement-round ledger to 5,859.

The [sensor encoder investigation](encoder-recovery.md) rejects eighteen further
encoder-only candidates and advances the ledger to 5,860 while preserving epoch 5,856.

The [conservative curriculum](conservative-curriculum.md) adds a fresh low-speed
teacher dataset and isolated, validation-gated trials before increasing cruise speed.

## Implementation contract

- Use Stable-Baselines3 PPO on CPU, four spawned environment workers, one PyTorch thread
  per worker and single-thread coordinator inference. PPO optimization uses the requested
  training CPU budget (75% by default); inference/evaluation restore that pool afterward.
- Initialize the actor from the persistent best saved imitation-trained fly. Keep the
  same 256 identified neurons, graph directions/signs/pattern, three propagation rounds,
  20 sensor inputs and two outputs. Deterministic PPO actions must exactly match the
  starting FlyController before the first update and the exported controller afterward.
- A separate 20-input value network estimates returns. Standard SB3 independent Gaussian
  exploration adds training noise; sampled actions are clipped to the existing [-1,1]
  bounds. The deterministic mean remains the ordinary FlyController's action.
- Start with uniformly sampled short sections, mild start perturbations, and temporary
  training-only longitudinal braking above conservative speed limits. Training phases:
  180 m / 22 m/s; 450 m / 38 m/s; 1,200 m / 60 m/s; full laps without a speed cap.
  Advance only after at least 80% success on all 32 fixed gate starts in two consecutive
  curriculum assessments. Start offsets never replace the canonical full-lap test.
- Reward only valid new route high water (0.1 per meter) and newly passed ordered
  checkpoints (+0.5); charge 0.02 per simulation second, -10 for invalid attempts and -2
  for timeouts/stalls. Section success gives +5 and a genuine full lap +50. Reverse or
  oscillating motion cannot pay twice; stationary training attempts end after 10 seconds.
- Teacher geometry/labels are absent from PPO rollouts and learned evaluation. Assistance
  is confined to training starts, section goals and longitudinal speed regulation.
- Evaluate the exported deterministic actor on the same ten unassisted starts /600-second
  protocol. Only that result can promote the persistent best. Assisted section successes
  are stored separately and never count as neural lap completions.
- Save atomic, versioned sessions: SB3 actor/critic/optimizer, runtime actor export,
  curriculum state, worker/car/lap-tracker/reward state, input observations, Python/NumPy/
  PyTorch RNG, counters and configuration. Hash all checkpoint files before loading.
  Restore saved settings and exact worker states rather than restarting episodes.
- Save every completed rollout update and at most 300 seconds apart during collection or
  evaluation, plus on cooperative Ctrl+C. Mid-rollout stops retain current weights,
  optimizer, car states and RNG; the incomplete on-policy buffer is deliberately discarded
  before collecting a fresh rollout. Count collected decisions separately from optimizer
  epochs. Evaluation cancellation never produces a partial promotable score.
- Preserve the cumulative epoch ledger. PPO epochs count SB3 optimization passes over a
  fresh rollout, not fixed-dataset imitation epochs. Also retain explicit PPO decisions
  and update counts so the two training methods are not compared by epoch count alone.

All driving metrics retain updated Shanghai identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
The graph remains
`09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.

## Run and resume

```powershell
uv run --no-sync python -m flydriver train-ppo --timesteps 100000 --output artifacts/ppo --cpu-percent 75
uv run --no-sync python -m flydriver train-ppo --resume artifacts/ppo/latest.json --timesteps 100000 --cpu-percent 75
uv run --no-sync python -m flydriver fly
```

Timesteps are additional environment decisions summed across workers. Complete rollouts
may round the requested budget upward. Resume restores the session configuration;
fresh architecture/training settings cannot be passed alongside `--resume`.
The CPU budget may be changed when resuming. `latest.json` points to an immutable snapshot
directory under the session's `snapshots/`; keep the whole session directory to resume.
The ordinary `.pt` actor export in each snapshot can be inspected with `fly --checkpoint`.
An exported actor alone does not contain the PPO critic, optimizer or resumable state.

## Initial acceptance checks

Regression checks cover exact initial/exported action equivalence, unchanged biological
adjacency, real PPO actor updates, reward high water, invalid/repeated progress, stalls,
training-cap isolation, saved worker transitions and reset RNG, corrupt checkpoint rejection,
and cooperative interrupt/resume without losing the best or rewinding the epoch ledger.
A split run must reproduce the next uninterrupted PPO update bit-for-bit in the same
single-thread local test runtime, including actor/critic tensors and worker state.

Implementation uses the installed SB3 PPO and policy interfaces, with reference to
[PPO documentation](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html),
[custom policies](https://stable-baselines3.readthedocs.io/en/master/guide/custom_policy.html)
and [Schulman et al. (2017)](https://arxiv.org/abs/1707.06347).
No claim of complete Checkpoint 4 acceptance or guaranteed PPO convergence is made.

## First local pilot and real resume

Completed **20,480 environment decisions**, **20 rollout updates**, and **80 PPO
optimization passes**. The first invocation stopped normally at 4,096 decisions; a second
invocation restored all four spawned workers and continued to 20,480. Both runs used
the default configuration above except `evaluation_updates=4`.

The actor starts from the preserved epoch-225 weights, SHA-256
`caadd0434ba1eae458c500ef208f3bbb97995d4eee38394514a719a650b21bee`.
The best store's cumulative ledger advances from 4,110 to **4,190**. No candidate was
promoted; `fly` still resolves epoch 225. The PPO trial's latest actor is deliberately
separate from the persistent best, so resuming PPO continues its own optimizer trajectory.

| PPO decisions | Unassisted ten-start mean distance | Assisted 180 m section success |
|---|---:|---:|
| Starting best, epoch 225 | **1,043.579 m** | Not separately measured |
| 4,096 | 965.700 m | 25/32 |
| 8,192 | 789.552 m | 25/32 |
| 12,288 | 790.151 m | 25/32 |
| 16,384 | 754.200 m | 25/32 |
| 20,480 | 619.775 m | 25/32 |

All **50 unassisted full-lap attempts ended off track**; no valid lap time exists. The
assisted successes are section goals under temporary speed regulation, not completed
laps and not proof that the unassisted controller improved. The first stage requires at
least 26/32 successes twice in a row, so this pilot correctly stays at stage 0.
This run establishes working reward-driven optimization and continuation; it does not
satisfy Checkpoint 4's improvement/full-lap acceptance criteria. A longer run is an
experiment, not an assurance of progress. PPO settings, exploration, reward balance and
the initial curriculum still need measured tuning before calling this milestone complete.

Evidence:
[first invocation](checkpoint-4-first-run.json),
[complete pilot and evaluations](checkpoint-4-training.json),
[whole-loop measurements](checkpoint-4-benchmark.json).
The final session is committed under `data/checkpoints/checkpoint-4-ppo/`, including
`latest.json` and its complete model/optimizer, actor and state snapshot. Hash validation
passes for this archived copy. The older per-update local snapshots remain under
`artifacts/checkpoint-4-ppo/`; they are not required to use the archived final snapshot.

Continue the local pilot:

```powershell
uv run --no-sync python -m flydriver train-ppo --resume artifacts/checkpoint-4-ppo/latest.json --timesteps 100000
```

On a checkout without the ignored local artifacts, resume the committed snapshot into
a fresh local session directory:

```powershell
uv run --no-sync python -m flydriver train-ppo --resume data/checkpoints/checkpoint-4-ppo/latest.json --output artifacts/ppo-continuation --timesteps 100000
```

The archived local SB3/PyTorch runtime versions must match the installed runtime for
resumption; use the lockfile. The portable `actor.pt` export can still be loaded using
the ordinary FlyController architecture/graph checks.

## CPU workload and verification

The i5-12600KF Windows pilot used Python 3.11.9, NumPy 2.4.6, CPU PyTorch 2.14.1 and
Stable-Baselines3 2.9.0. Four environment processes each use one PyTorch thread; coordinator
inference and evaluations use one; PPO optimization uses 12 (75% of 16 available logical
CPUs). Workers wait during optimization. This thread budget is not a fixed CPU-use quota.

| Measured work | Elapsed |
|---|---:|
| Environment rollout + PPO optimization | 18.001 s |
| Unassisted full laps + assisted curriculum assessments | 85.572 s |
| Setup, worker startup, checkpoint I/O and other overhead | 10.507 s |
| Both invocations, including actual stop/load/resume | **114.080 s** |

That is about **1,138 decisions/s** during rollout/optimization and **180 decisions/s**
over the complete measured pilot. These are single-run wall-clock measurements, not a
controlled speedup comparison or a promise for longer/full-lap training. Evaluation cost
dominates this deliberately frequent-check pilot. Increasing `--evaluation-updates` on a
new session changes that tradeoff; resume retains its original configuration.

All **333 tests pass**, with one full-source integration test deselected; Ruff lint,
format and whitespace checks pass. Extra resume coverage includes pending vector reset
seeds/options, preventing an otherwise hidden RNG rewind when curriculum phases change.
The rebuilt noneditable package exposes `train-ppo` through `uv run --no-sync` and retains
ordinary best-fly playback. Checkpoint tests use a workspace temporary directory because
the Windows sandbox's redirected temp path rejects atomic replacements.

New sessions also retain per-update PPO loss/KL/entropy diagnostics and recent episode
returns in `training_history`. That logging was added after this initial pilot; its archived
state preserves the actual recorded counters/evaluations rather than fabricating a history.

Checkpoint JSON is saved with canonical LF bytes before hashing. The archived model, actor
and state checksums were also verified directly against their committed Git blob bytes,
so Windows CRLF normalization does not invalidate a fresh checkout's session.
