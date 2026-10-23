# The first 36 m/s speed trial is rejected

Follow-up: [failure-state recovery succeeds](faster-neural-laps-36mps.md), producing
the next validated full-lap checkpoint. The rejected initial stage below remains
the source of its retained actor and corrective data.

Increasing the conservative target from 24 to 36 m/s does not immediately produce
a faster reliable fly. All fifty canonical candidate attempts fail before the
finish. The default remains the [epoch-6,710 full-lap model](faster-neural-laps.md),
with its 258.975-second median. Failed attempts have unavailable lap times.

Updated TUM Shanghai identity:
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
The road, car, lap rules, sensors and biological graph are unchanged.

The [teacher collection](cruise-36-collection.json) produces 68,458 samples from two
valid laps and 128 valid perturbed sections, seed 20261125. The teacher laps take
179.695 seconds each. The committed input is
`data/demonstrations/conservative-36mps.npz`. Initialize from epoch 6,710 and fit
200 epochs, seed 53, learning rate 0.0003, steering weight 64, batch size 512 and
the existing learned edge gains/nonlinear readout.

| Local epoch | Canonical completed laps | Mean route distance |
|---|---:|---:|
| 1 | 0/10 | 562.513 m |
| 50 | 0/10 | 953.449 m |
| 100 | 0/10 | **5,185.721 m** |
| 150 | 0/10 | 1,611.194 m |
| 200 | 0/10 | 4,329.281 m |

The strongest checked actor is local epoch 100, not the latest. Selection retains
the full-lap incumbent. The completed global ledger advances from 6,810 to **7,010**
with selected weights still epoch 6,710. No additional-start gate is needed because
there is no canonical improvement. [Full rejected trial](cruise-36-rejected-trial.json).

The trial takes 777.807 seconds including fitting, canonical checks and I/O, using
Windows, eight available logical CPUs, six training threads and single-thread
inference with the [connectivity cache](inference-connectivity-cache.md). Python
is 3.11.15, CPU PyTorch 2.14.1 and NumPy 2.4.6. Other local collection/tests overlap;
this is not a controlled throughput comparison with earlier trials.

The retained epoch-100 actor makes the next bounded recovery experiment possible:

```powershell
uv run --no-sync python scripts/recover_curriculum_trial.py --trial artifacts/cruise-36-trial/report.json --base data/demonstrations/conservative-36mps.npz --output artifacts/cruise-36-recovery-new
```

This requires the original retained candidate files and report in local experiment
storage. It collects teacher labels on independent actor starts, retains accepted
rescues, and evaluates the fitted actor independently. This rejected stage alone
does not establish that the recovery or a later faster stage succeeds.
