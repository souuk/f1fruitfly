# Save a resumable continuation from the faster driver

A bounded **1,024-step** PPO invocation completed one rollout update and four
optimizer passes, advancing the cumulative ledger from **8,439 to 8,443**.
The protected actor remains epoch **8,339**, **150.017430 seconds** and **30/30**
completed publication-gate laps. The PPO candidate completed **10/10** canonical
laps at **150.055889 seconds**, a slight regression, so no additional-start gate
was warranted and no PPO candidate was published. This small run
saves a continuation point; it is not evidence of a successful pace-training budget.

The six-thread CPU budget, four environments, 256-step rollouts, batch size 256,
learning rate 0.000003, seed 73, zero assistance and anchor weight 1 are preserved
in the session configuration. Measured optimization took **2.298 seconds**;
the full invocation, including driving checks and snapshot I/O, took **114.979
seconds**. No training throughput improvement is claimed.

The archive retains model/optimizer state, random states, worker snapshots,
configuration, actors, reports and exact runner source under
`data/checkpoints/final-pace-ppo/`. Its final session pointer passes normal
hash/version validation after archival. [Complete result](final-pace-ppo.json).
Copy it before resuming so committed evidence remains immutable:

```powershell
Copy-Item -Recurse data/checkpoints/final-pace-ppo artifacts/pace-ppo-continuation
uv run --no-sync python artifacts/pace-ppo-continuation/experiment-driver.txt --output artifacts/pace-ppo-continuation --resume --timesteps 16384
```

Continuation retains the private candidate store, persistent-best protection and
ten-canonical-plus-twenty-additional-start promotion gate. Resume preserves saved
runtime compatibility requirements. Ordinary driving continues to load the
validated best actor, rather than the optimizer snapshot's actor.

The [rejected recovery trial](braking16-corrected-trial.md) records the next useful
bounded teacher-profile experiment. Expanded cold-start/disturbance checks were
measured on epoch 8,013; those results are not attributed to epoch 8,339.

Final local verification passes **466 non-integration tests**, with one integration
test deselected, in **91.45 seconds**. Ruff lint/format and whitespace checks pass.
