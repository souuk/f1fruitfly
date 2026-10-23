# Independent driving starts in single-thread CPU workers

Long full-lap checks can run independent starts in spawned worker processes.
Every worker loads the same verified checkpoint, uses one PyTorch thread and
performs the ordinary sensor-only rollout on updated TUM Shanghai. Results return
in the original start order before the existing completion/time/distance scoring.
The canonical ten starts, 600-second limit, car dynamics and lap rules are unchanged.

The default remains one worker. Imitation, isolated trials, bounded recovery and
curriculum stages accept `--evaluation-workers`; standalone learned evaluation
accepts `--workers`. Worker counts must fit the requested training pool, or the
default 75% pool for standalone evaluation and stage orchestration. Optimization
restores its requested thread pool after checks, including failure and interruption.

```powershell
uv run --no-sync python -m flydriver evaluate --workers 4 --report artifacts/parallel-check.json
uv run --no-sync python -m flydriver train --evaluation-workers 4 --cpu-percent 75
uv run --no-sync python scripts/train_curriculum_trial.py --validate-only --output artifacts/fitted-trial --evaluation-workers 4 --validation-seed 20261203
```

Choose a count within the pool reported on your machine. Only learned-policy
rollouts support parallel evaluation; teacher evaluation retains its existing
single-process implementation. The additional-start gate uses the same worker
option and its original independently sampled start seed.

Worker startup and the completed evaluation verify the checkpoint hash. A changed
file, worker exception or requested stop prevents any aggregate from being accepted.
A shared stop event lets active workers stop at the next action; queued work is
cancelled and process pools close. The caller retains its existing best weights.

PPO also accepts `--evaluation-workers`. It is an operational CPU setting, like
`--cpu-percent`, so it can change when resuming without replacing saved learning
settings. The active count is recorded in progress and evaluation reports; the
actor, optimizer, RNG, worker states and curriculum still resume normally.

```powershell
uv run --no-sync python -m flydriver train-ppo --timesteps 32768 --evaluation-workers 4 --output artifacts/ppo-parallel
uv run --no-sync python -m flydriver train-ppo --resume artifacts/ppo-parallel/latest.json --timesteps 32768 --evaluation-workers 2
```

The reproducible benchmark runs the same ten starts serially and in parallel and
refuses to publish a report unless every driving metric is identical:

```powershell
uv run --no-sync python scripts/benchmark_evaluation.py --workers 4 --output artifacts/evaluation-benchmark-new.json
```

Regression coverage includes real spawned workers, exact ordered results and
aggregates, unchanged parent PyTorch RNG, cooperative cancellation followed by a
new usable pool, checkpoint changes, early CPU-budget errors and training-thread
restoration. PPO lifecycle checks cover interruption and resumption with both one
and two evaluation workers while preserving the best and global epoch ledger.


The [full-circuit benchmark](parallel-evaluation-benchmark.json) uses exactly the
same epoch-6,710 actor and all ten canonical starts. Every per-run and aggregate
driving metric is identical, including the **258.975-second** median. Evaluation
wall time is **88.936 seconds serially** and **34.855 seconds with five workers**,
about **2.55 times as fast** for this measured pair, including process startup.

Runtime is Windows, eight available logical CPUs, Python 3.11.15, CPU PyTorch
2.14.1 and NumPy 2.4.6. One independent validation process runs alongside the
benchmark; five evaluation workers plus that process fit the six-thread budget.
This is one sequential pair with local competition, not a general scaling curve
or training-only throughput result. It changes evaluation wall time while
preserving the actual driving result.

The full source suite passes **435 tests**, one integration test deselected,
followed by seven targeted teacher-filter checks including the merged-correction
regression. Ruff lint/format and whitespace checks pass. The ten-start benchmark
provides full-circuit equality evidence beyond the bounded worker lifecycle tests.
