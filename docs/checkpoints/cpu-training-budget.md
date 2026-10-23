# CPU training budget

Training previously forced `torch.set_num_threads(1)`. Its periodic driving evaluation also
sets one thread, so changing the initial setting alone would silently revert to one thread
after the first driving check.

CLI training now defaults to **75% of available logical CPUs**, rounded down with a minimum of
one thread. Windows process affinity and POSIX affinity determine the available count when
possible, with the OS CPU count as a fallback. On this 16-logical-CPU execution host the default
is **12 training threads**. Flags are mutually exclusive:

```powershell
uv run --no-sync python -m flydriver train --epochs 500 --evaluation-interval 25 --cpu-percent 75
uv run --no-sync python -m flydriver train --epochs 500 --evaluation-interval 25 --threads 12
```

The Python training API accepts `threads=N` and retains its explicit one-thread default for
existing callers. Training restores its requested pool after every driving check, even if that
check raises an exception. Reports and candidate checkpoint metadata record the actual training
thread count. Standalone driving checks and playback retain their one-thread inference setting.

This is a thread budget, not an OS-enforced percentage quota. It does not reserve 75% of RAM or
GPU resources. Matrix sizes, serial work, competing programs and CPU scheduling affect actual
utilization. PyTorch documents this setting as [CPU intra-operation parallelism](https://docs.pytorch.org/docs/stable/generated/torch.set_num_threads.html);
its [tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
also describes CPU threading and affinity controls. No priority, global OS, GPU or memory
allocation settings were changed.

## Measured epoch throughput

The repeated benchmark uses the real corrected-Shanghai recovery curriculum and the same saved
epoch-225 initialization, with batch size 512 and 72,732 training / 23,314 held-out samples.
Each configuration uses one warmup epoch followed by three measured epochs. Two passes alternate
thread-count order (1→12, then 12→1). Each starts from identical weights, Adam settings and data
order. Entries are the median of the two pass medians; CPU share averages the pass measurements.

| Training threads | Epoch time | Process CPU share of machine |
| --- | --- | --- |
| 1 | 1.703 s | 6.12% |
| 12 | 0.702 s | 72.01% |

The measured training-only speedup is **2.43×**. An initial exploratory sweep also checked
2, 4, 6 and 8 threads; the 12-thread choice was fastest within the requested budget.
Full raw paired samples, model/data hashes and host details are recorded in
[the benchmark report](cpu-training-budget-benchmark.json).

These timings include optimizer updates, gradient clipping, edge-gain clamping and held-out
prediction loss. They exclude startup, preprocessing, checkpoint I/O and driving evaluation.
The benchmark uses a constant learning rate to compare computation, not to select a trained
driver. A full 500-epoch run's speedup depends on time spent in driving checks and other work.
This update does not claim a new 500-epoch driving result or a constant 75% Task Manager reading.
CPU share is process CPU time divided by wall time and 16 logical CPUs. Measurements use Windows,
Python 3.11.9, NumPy 2.4.6 and CPU PyTorch 2.14.1 on this execution host. Different thread counts
change reduction order slightly, so trained weights are not bitwise identical between settings.

Reproduce without altering the selected model or its epoch ledger:

```powershell
uv run --no-sync python scripts/benchmark_training.py --threads 1 12 --epochs 3 --passes 2 --report artifacts/cpu-thread-benchmark.json
```

## Verification

- 281 non-integration tests pass; one full-source connectome integration test is deselected.
  New tests cover thread-budget rounding, invalid values, CLI defaults/overrides, mutually
  exclusive flags, recorded thread settings and restoration after successful/failed evaluation.
- A real three-epoch CLI smoke run uses 12 training threads with driving checks at epochs 1,
  2 and 3. Its isolated ledger advances from 500 to 503 and retains best epoch 225. It does not
  change the user's saved best or project epoch counter.
- Ruff lint/format, whitespace, source/wheel builds and installed CLI checks pass.
  The user's non-editable local installation is refreshed so `uv run --no-sync` sees the new flags.
- Batch size, curriculum, neural wiring/propagation, sensor/vehicle behavior, canonical Shanghai
  geometry and the ten-start best-checkpoint selection protocol are unchanged.
