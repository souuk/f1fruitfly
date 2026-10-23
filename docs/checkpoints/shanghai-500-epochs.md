# Shanghai: another 500 epochs

The subsequent [best-fly playback update](best-fly-playback.md) makes this experiment's
epoch-225 candidate the automatic default and preserves future improvements across sessions.

Completed all **500 additional epochs** on the updated 5,451 m TUM Shanghai circuit, identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
The best selected candidate travels farther, but still completes **0/10 valid laps**.

## Ten-start comparison

Both evaluations use the same ten fixed starts, unchanged physics/sensors/graph, a 600-second
attempt limit and direct neural actions without teacher assistance. All attempts end off track.

| Measurement | Starting recovery model | Best candidate after the run |
| --- | --- | --- |
| Mean route distance reached | 573.964 m (10.53%) | **1,043.579 m (19.14%)** |
| Furthest route distance reached | 634.252 m (11.64%) | **1,575.462 m (28.90%)** |
| Valid completed laps | 0/10 | 0/10 |
| Best / median valid lap | Unavailable | Unavailable |

Mean distance increases **81.82%** (469.614 m). This is progress on partial attempts, not a
completed-lap time or proof of general driving reliability. The improved candidate also exceeds
the earlier reviewed user's 761.766 m mean distance, but that historical model is not this run's
initializer: its ignored binary was absent from the checkout.

Evidence: [before](shanghai-500-epochs-before.json), [after](shanghai-500-epochs-after.json),
[complete training report](shanghai-500-epochs-training.json), and
[run manifest](shanghai-500-epochs-run.json). The final ten-start evaluation reproduces the
same selected checkpoint measured during training; its binary hash is unchanged.

## Selection and later regression

The training loop checks three fixed development starts at epoch 1 and every 25 epochs.
It ranks completion first, then median valid lap time, or mean route distance if none complete.
The selected checkpoint is **epoch 225**, not the lowest-loss epoch or the last epoch.

| Three-start development measurement | Epoch 225 | Epoch 500 |
| --- | --- | --- |
| Mean route distance reached | 1,068.818 m | 566.348 m |
| Valid completed laps | 0/3 | 0/3 |

All 500 epochs ran; later evaluated checkpoints did not beat epoch 225. Weighted held-out loss
drops from 1.354109 initially to 0.177172 at the selected checkpoint. The minimum is 0.173579 at
epoch 247; the final epoch has loss 0.181012. Prediction loss and independent driving performance
are different measurements. The result supports an early gain followed by regression on the
development driving checks; simply choosing the last trained weights would lose that gain.

The trainer retains the best selected weights. The transient epoch-500 weights were removed
before an attempted extra copy completed; their full three-start evaluation and hash remain
in the training report. No separately saved final-epoch binary is claimed.

## Setup and saved weights

This fine-tunes the available corrected-track recovery initializer, byte-identical to the
bundled experimental model, SHA-256
`27bab4715b3f16e87f83f7ab6e59461594a6067323ceb07165c2a1ffd0b30e78`.
It uses the existing 96,046-sample `visible-recovery.npz` dataset, seed 7, batch size 512,
learning rate 0.0007, steering weight 64, 128-unit readout and one CPU thread. Mirror augmentation
is off, matching the earlier user-run configuration. There are 72,732 training samples and
23,314 held-out samples, split by whole episode. Existing positive edge gains continue learning;
neuron identities, connection pattern/directions/signs and runtime propagation are unchanged.

The run starts a fresh Adam optimizer and a 500-epoch cosine schedule. It is additional
fine-tuning of the available weights, not restoration of the missing user's optimizer/session.
Training takes **936.5 s (15.61 min)** locally on Windows with Python 3.11.9, NumPy 2.4.6 and
CPU PyTorch 2.14.1. The manifest records platform details and input hashes.

Selected SHA-256: `caadd0434ba1eae458c500ef208f3bbb97995d4eee38394514a719a650b21bee`.
The checkpoint is committed as `data/checkpoints/shanghai-500-epochs.pt` and also copied to
the local `artifacts/imitation.pt`. The bundled default is unchanged. Watch the new candidate:

```powershell
uv run --no-sync python -m flydriver fly --checkpoint data/checkpoints/shanghai-500-epochs.pt
```

To fine-tune these selected weights further rather than restart from the frozen initializer:

```powershell
uv run --no-sync python -m flydriver train --data data/demonstrations/visible-recovery.npz --initialize-from data/checkpoints/shanghai-500-epochs.pt --epochs 500 --batch-size 512 --learning-rate 0.0007 --steering-weight 64 --readout-hidden 128 --seed 7 --driving-selection --evaluation-interval 25 --output artifacts/imitation.pt
```

## Verification

The experiment changes only checkpoints and reports. Checks confirm all 500 epochs and the
final driving check are recorded, the selected model/report/evaluation hashes agree, and the
dataset, graph and updated-track identity match. Retained asset/report regression checks,
bounded headless candidate playback, Ruff lint/format and whitespace checks pass.
