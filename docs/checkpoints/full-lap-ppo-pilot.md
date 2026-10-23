# PPO improvement from the reliable full-lap checkpoint

The first bounded PPO invocation improves the learned controller's canonical
median from **179.338760 to 179.268688 seconds**, retaining **10/10** completed
unassisted laps. Twenty additional starts, seed 20261211, also complete **20/20**:
the parent median is 179.338773 seconds and the candidate median is 179.268660.
This is a small measured improvement of **0.070 seconds (0.039%)**. The additional
starts participate in acceptance, rather than testing an unseen track or arbitrary
disturbances. Evaluation uses the neural controller alone with a 600-second limit.

Track identity:
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
Graph identity:
`09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df`.

## Actual stop, load and resume

Initialize from the protected epoch-7,035 actor after the imitation ledger reaches
7,710. Train 16,384 decisions, end that process, then load its saved model,
optimizer, environment and RNG state in a second process for another 16,384
decisions. Both invocations finish their budgets.

| Cumulative decisions | Rollout updates | Canonical completed laps | Median valid lap | Outcome |
|---|---:|---:|---:|---|
| 16,384 | 16 | 10/10 | 179.268688 s | Additional-start gate passes; select epoch 7,774 |
| 32,768 | 32 | 10/10 | 179.282539 s | Retain epoch 7,774 |

The recovery curriculum advances from stage 0 to stage 1 after the second check.
The second invocation does not run another additional-start gate because it does
not improve the private best. The ledger finishes at **7,838**: 128 PPO optimization
passes across 32 rollout updates, distinct from preceding imitation epochs.

Settings: four subprocess environments, 256 rollout decisions per environment,
batch size 256, four optimization passes per update, learning rate 0.000003,
seed 73, recovery curriculum, assistance steps 0, clearance weight 2, action-anchor
weight 1, and evaluation every 16 updates. Anchoring penalizes deviation from the
reference actor during training; inference uses one learned actor. Candidates
remain private until canonical and additional-start publication checks pass.

[First invocation and acceptance gate](full-lap-ppo-invocation-1.json).
[Resumed invocation and accumulated history](full-lap-ppo-invocation-2.json).

Total wall time is **323.944 seconds** across the two invocations (214.980 and
108.964 seconds), including setup, optimization, evaluations and I/O. Runtime is
Windows, Python 3.11.15, CPU PyTorch 2.14.1, NumPy 2.4.6 and Stable-Baselines3 2.9.0.
Eight logical CPUs are available; the 75% pool supplies six optimization threads
or up to six single-thread evaluation workers. This is one pilot, without a
controlled speedup comparison or a statistical reliability estimate.

## Saved evidence and continuation

The package and `data/checkpoints/ppo-lap-7774/` contain the selected actor and
matching manifest. The complete first and final resumable snapshots, both reports,
initial actor, private-best record and exact experiment driver are archived under
`data/checkpoints/full-lap-ppo-pilot/`. Both snapshot pointers pass normal session
hash/version validation. `experiment-driver.txt` preserves the exact source bytes
and its recorded SHA-256.

Copy the archive to a fresh local path before continuing from the repository root:

```powershell
Copy-Item -Recurse data/checkpoints/full-lap-ppo-pilot artifacts/ppo-full-lap-continuation
uv run --no-sync python artifacts/ppo-full-lap-continuation/experiment-driver.txt --output artifacts/ppo-full-lap-continuation --resume --timesteps 16384
```

Resume retains saved PPO settings and runtime compatibility checks. It starts
from the final optimizer state; ordinary driving loads the faster selected actor.
The first snapshot remains available through `session/first-latest.json`.

All **442 unit tests pass**, with one full-source integration test deselected.
The active environment remains an editable checkout. This pilot meets Checkpoint
4's stop/resume, unassisted full-lap and measured-improvement criteria on the current
circuit. The pace gain is small. Matching the **100.476-second racing teacher**,
beating it, and reaching sub-90-second neural laps remain outstanding.
