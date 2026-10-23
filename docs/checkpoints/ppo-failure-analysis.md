# Why the learned fly repeatedly leaves the road

The saved best has a fragile path. Newer PPO candidates also arrive at the early bend
with worse speed control. Small changes can move the car into a different sequence of
observations and actions; the resulting full-lap distance can change substantially.
This is supported by deterministic trajectory measurements and controlled perturbations,
not just the visual impression of the viewer.

All measurements use updated Shanghai identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`
and the existing graph, physics, collision rules and ten fixed starts. No weights were
trained or promoted during this investigation. Measurements are at 30 Hz action boundaries;
ordinary collision checks still run at 120 Hz. Distances are route high water, not distance
travelled through lateral wandering. Failed attempts have no valid lap time.

## 1. The best trajectory has very little spare room

Epoch 4,254's ninth fixed start reproduces **1,583.254 m**. Around **1,431.472 m**, it is
travelling **250.676 km/h**, commanding pedal **+0.991**, with only **0.0949 m** between
the full car footprint and the road edge. This occurs over two seconds before termination,
so it is a near miss earlier in the run, rather than the inevitable zero clearance at impact.
Every one of the best model's ten starts passes within 0.5 m of the road edge before its
last second; the minimum clearances range from 0.095 to 0.428 m.

The left side ray at that near miss reads **1.201 m**. Rays originate at the car centre,
while collision uses the entire **2.0 m wide, 5.6 m long** footprint. The positive ray
distance therefore does not mean that much room remains around the body. The final
1,583 m termination occurs with the front-left corner outside the road, at 238.115 km/h.
There is no simulated barrier rebound: leaving the road immediately ends the episode.

## 2. Small state changes can halve progress

Keep the best weights fixed. Replay fixed start 9 to the first action boundary at or
after 500 m; translate the car along its local lateral axis or change its heading, then
continue with the same deterministic controller. These are isolated interventions,
not changes to weights, random exploration, or the promotion protocol.

| Change near 500 m | Final route distance |
|---|---:|
| None | **1,583.254 m** |
| -10 cm laterally | 817.816 m |
| +10 cm laterally | 841.087 m |
| -0.25 degrees heading | 843.025 m |
| +0.25 degrees heading | 657.609 m |

Baseline restores at 500, 1,000 and 1,400 m all reproduce 1,583.254 m, validating the
state restoration. The effect is location-dependent: perturbations at 1,000 m still
reach about 1,557-1,583 m. Near 1,400 m, a +10 cm shift or +0.25 degree heading change
causes failure near 1,430 m, close to the measured 9.5 cm near miss.

This establishes sensitivity for these particular states. It is not an estimate of a
random perturbation distribution or proof that every small deviation will fail.

## 3. New candidates brake differently along their actual paths

Compare the same ninth fixed start with the best and the final candidate from the fresh
100k session. Positive pedal is throttle; negative pedal is braking. Rows are the first
action boundary at or after each route mark, so the two cars are not in identical states.

| Route mark | Best speed / pedal | Final candidate speed / pedal |
|---|---|---|
| 500 m | 309.9 km/h / **-0.516** | 310.0 km/h / **+0.669** |
| 550 m | 228.1 km/h / -0.536 | 260.1 km/h / +0.468 |
| 600 m | 208.2 km/h / -0.276 | 258.1 km/h / +0.599 |

The final candidate leaves the road at **611.281 m and 254.710 km/h**, with mean steering
**-0.999** over its last second. It has almost no steering command left to request; speed
control and the preceding path matter. On this run it commands full throttle for 81.2%
of action steps and braking for 3.5%, versus 40.8% and 26.9% for the best.

Importantly, this does **not** mean the new weights simply forgot to brake at every
500 m observation. Feed both brains the exact observation from the best's 500 m state:
the best produces pedal -0.516 and the final candidate -0.479, with nearly identical
steering. On their separate trajectories their observations have diverged enough to
produce opposite pedal decisions. This supports an unstable feedback path in addition
to the measured loss of braking along the candidate's actual rollout.

## 4. Training does not directly reward robust clearance or unassisted braking

The current stage-0 wrapper automatically applies full braking above 22 m/s (79.2 km/h),
regardless of the actor's pedal output. Its reward pays forward progress and checkpoints,
with failure penalties and a short-section success bonus. There is no pre-collision
footprint-margin penalty or bonus. The controller has current centre-origin rays and
velocity measurements; it has no persistent observation history or explicit footprint
clearance input.

Consequently, training can change the controller without requiring it to preserve
its old 200-310 km/h braking behaviour or widen a path with centimetres to spare.
That is a concrete design mismatch, and a plausible contributor to regression. These
experiments do not isolate how much each training design choice causes the observed drift.

The same seven assisted starting gates (4, 9, 14, 15, 18, 19 and 28) failed every check in
both saved reports: 30 checks in the original session, 20 in the new one. Other occasional
failures keep success at 24/32 or 25/32, below the 26/32 advancement threshold. A separate
geometry-aware conservative teacher passed **32/32** under the same stage-0 wrapper, so
the deterministic assessment target is attainable; the plateau is specific to this policy.

Simply slowing everything down is not a demonstrated solution. For fixed start 9:

| Diagnostic assistance | Best weights | Final candidate weights |
|---|---:|---:|
| None | 1,583.254 m | 611.281 m |
| Automatic braking above 22 m/s | 628.817 m | 768.986 m |
| Conservative teacher controls pedal only | 837.691 m | 765.598 m |

Both interventions change the steering controller's visited states; neither produces a
lap, and both shorten the best's run. They are assisted diagnostic experiments, never
unassisted performance records or promotion evidence.

## Next experiment

Preserve the best and change training deliberately before another unchanged 100k:

- Add a smooth training-only penalty for small full-footprint clearance before contact,
  without changing the actual road, collision envelope or unassisted evaluation rules.
- Gradually fade braking assistance and include higher-speed recovery states. Keep the
  actor responsible for speed control rather than masking pedal decisions indefinitely.
- Practice perturbed states on the best's path, especially approaches near 500 and
  1,400 m, and deliberately revisit the seven persistently failed starting sections.
- Compare equal-budget trials with multiple training seeds, the same ten canonical
  promotion starts and separate held-out perturbation checks. Preserve the incumbent
  unless a candidate improves the existing unassisted score.

These are proposed experiments, not implemented changes or promised improvements.

## Evidence and reproduction

[Measured report](ppo-failure-analysis.json) stores all four models' ten-start results,
15 perturbations, four assisted interventions, same-observation action comparisons and
32 teacher section checks. [Compressed trajectories](ppo-failure-traces.npz) retain
30 Hz time, distance, pose, speed, full-footprint clearance, steering/pedal and selected
sensors. Column names are in the JSON. The source is
`scripts/diagnose_driving_failures.py`; it never updates the best store.

The full command also used the local epoch-225 baseline and first 5,120-decision candidate.
The latter is saved at `data/checkpoints/ppo-failure-analysis/after-5120.pt`; the former
is recoverable from Git revision `ee03eb7`, path `src/flydriver/assets/imitation.pt`,
with its original checksum recorded in the report.

To reproduce the main comparison and all interventions from the committed best and final
candidate, run from the repository with source imports enabled:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
uv run --no-sync python scripts/diagnose_driving_failures.py --checkpoint best4254=src/flydriver/assets/imitation.pt --checkpoint final4974=data/checkpoints/ppo-from-best-4254/snapshots/000000100352-c3542aa1ea/actor.pt --output artifacts/failure-analysis/repeat.json
```

An independent end-to-end rerun exactly reproduced both models' ten trajectories, all
15 perturbations, the four assisted interventions, and all 32 teacher sections in this
local single-thread CPU runtime. The earlier checkpoint's 333-test suite passed; the
analysis script passes Ruff lint/format and whitespace checks. No production driving,
training, reward or sensor implementation changed during the investigation.
