# Checkpoint 4: assisted PPO

Status: **in progress**. This starts the planned reinforcement-learning milestone;
completion still requires measured improvement and an unassisted full lap.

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
