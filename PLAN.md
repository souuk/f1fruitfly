# Fly Driver: checkpoint-based implementation plan

## Working approach

**Define the whole project now, refine each checkpoint immediately before implementing it, and review its results before advancing.**

We should settle interfaces, scope, and success criteria early. Training details should respond to measured results. Leaving refinement until the end risks discovering that the controller cannot learn after spending most of the week on presentation.

For each checkpoint:

1. Refine its implementation details using evidence from completed checkpoints.
2. Build and verify its deliverables.
3. Record results, limitations, and any changes needed downstream.
4. Advance when its acceptance criteria pass. Revisit earlier work only when evidence exposes a problem.

Routine technical decisions do not require another approval round. Changes to the project’s defining requirements—real fly connectivity, local training, Shanghai, or the downloadable Python format—return to the user.

## Checkpoints

Progress: **checkpoints 1–4 complete**. See [connectivity/controller results](docs/checkpoints/checkpoint-1.md),
[Shanghai manual-driving results](docs/checkpoints/checkpoint-2.md), and
[teacher/imitation results](docs/checkpoints/checkpoint-3.md). The
[full-lap PPO pilot](docs/checkpoints/full-lap-ppo-pilot.md) completes Checkpoint 4
with an actual stop/load/resume and a small validated pace improvement.

The [minimum-lap-time update](docs/checkpoints/minimum-lap-time.md) replaces the cruise target
with measured racing-line/corner-speed experiments. After the user's explicit request, use
the attributed TUM GPS/satellite Shanghai geometry with asymmetric widths instead of the
diagram trace. The [current-track cleanup](docs/checkpoints/current-shanghai-only.md) removes
the old circuit, policies, datasets, playback options and machine-readable driving history.
All new metrics, training and playback use the updated Shanghai identity. Historical checkpoint
prose remains documentation. The [recovered speed curriculum's epoch 7,035](docs/checkpoints/faster-neural-laps-36mps.md)
now completes ten canonical and twenty additional unassisted full laps on the updated road,
improving the canonical median from 379.465 through 258.975 to 179.339 seconds.
The subsequent PPO pilot reduces that median to **179.269 seconds**, retaining
30/30 completed validation laps. The [centerline speed curriculum](docs/checkpoints/centerline-speed-curriculum.md)
then reaches **166.066 seconds** at epoch **7,988**, again completing all 30 gate laps.
The [48 m/s centerline stage](docs/checkpoints/centerline-48mps.md) reaches
**153.528 seconds** at selected epoch **8,013**, retaining **30/30** completed gate laps.
It also passes 32 checkpoint-gate starts and 32 bounded disturbed continuations.
The [direct 60 m/s step](docs/checkpoints/centerline-60mps.md) is rejected, preserving
that actor while the completed epoch ledger reaches **8,238**.
The [bounded failure recovery](docs/checkpoints/centerline-60-recovery.md) then
selects epoch **8,288** at **152.535 seconds**, retaining **30/30** completed gate
laps and advancing the completed ledger to **8,338**.
The [pedal-only round](docs/checkpoints/pedal-only-braking16.md) improves that to
**150.017 seconds** at epoch **8,339**, retaining all **30/30** publication-gate laps.
The [stronger-braking recovery trial](docs/checkpoints/braking16-corrected-trial.md)
is rejected after 100 bounded epochs; its evidence and branch-cleanup inventory
are retained. The best actor remains unchanged.
The [saved PPO continuation](docs/checkpoints/final-pace-ppo.md) completes a bounded
1,024-step invocation and preserves optimizer/RNG/worker state. The cumulative
ledger is **8,443**, distinct from the selected actor's epoch **8,339**.
The [racing-profile refinements](docs/checkpoints/racing-profile-refinement.md)
then reach **149.350 seconds** at epoch **8,446**, retaining all 30 selection laps
and completing 20 additional fresh-audit laps. Larger throttle and coordinated
racing-line trials are rejected; the completed ledger reaches **8,548**.
The [unassisted full-lap PPO continuation](docs/checkpoints/coordinated-pace-learning.md)
reaches **149.180 seconds** at selected epoch **9,360**, passing all 30 selection
laps and 20 fresh-audit laps. A 300-epoch racing-line recovery is rejected;
the cumulative completed ledger reaches **9,488**.
The [teacher-speed distillation trials](docs/checkpoints/teacher-speed-distillation.md)
retain that validated actor. Faster experimental fly candidates reach **305 km/h**
but fail full laps; all-corner teacher-state practice advances the strongest to
about **716 m**. No pace promotion is warranted, and the ledger reaches **14,690**.
Racing-teacher pace and sub-90-second neural laps remain outstanding; broader
reliability and pace work continues in Checkpoint 5.

### 1. Establish the project and real-connectivity pipeline

**Deliver:** an installable Python package, reproducible data preparation, and a working neural controller on synthetic sensor inputs.

- Use Python 3.11, PyTorch, Gymnasium, Stable-Baselines3, NumPy, and Pygame.
- Start with a deterministic 256-neuron subset of real connectivity from [Shiu’s public repository](https://github.com/philshiu/Drosophila_brain_model), using its version 783 files.
- Select neurons through strongest-edge expansion from the highest weighted-degree neuron; retain the directed connections between selected neurons.
- Preserve neuron IDs, source revision, original connection weights, and extraction settings.
- Normalize incoming connection magnitudes for numerical stability.
- Use a trainable sensor encoder, three bounded propagation rounds through the fixed fly graph, and a trainable action readout. Reset neural activity for each observation, avoiding persistent recurrent state in the initial PPO implementation.
- Describe the model as a simplified controller based on fly connectivity.

**Pass when:** extraction is reproducible; sensor inputs produce finite actions; learning gradients reach the trainable mappings; changing the connectivity changes the output. Record CPU throughput before choosing a training budget.

### 2. Make Shanghai manually drivable

**Deliver:** the recognizable circuit, vehicle physics, numerical sensors, and keyboard controls.

- Use the attributed TUM Shanghai centerline and asymmetric measured road widths, calibrated to 5,451 m.
- Implement acceleration, braking, drag, steering, and a lateral-grip limit.
- Use the AMR24's public mass/width/wheelbase maximum and calibrate estimated 2D dynamics
  against published F1 envelopes; retain the source/estimate distinction in the vehicle reference.
- Run physics at a fixed 120 Hz and controller decisions at 30 Hz; render independently.
- Use 17 road-edge rays spanning the forward semicircle, plus speed, lateral velocity, and yaw rate.
- Provide keyboard steering, throttle, braking, reset, and sensor visibility.
- Implement ordered checkpoints, direction-aware progress, boundary detection, and valid-lap timing.

**Pass when:** a human can complete a valid lap; repeated simulation inputs reproduce the same trajectory; reversing, skipping checkpoints, or crossing the finish line incorrectly cannot create a valid lap.

### 3. Establish the teacher and learning baseline

**Deliver:** a scripted driver, demonstration data, and the first trained fly controller.

- Use a centerline-following teacher with curvature-based target speed.
- Collect demonstrations from complete laps and perturbed starts around the circuit.
- Train the fly controller to imitate the teacher’s steering and longitudinal commands.
- Keep teacher access to track geometry separate from the learned controller’s sensor observations.
- Evaluate the learned controller independently and save its initial performance.

**Pass when:** the teacher reliably completes laps, the learned controller follows representative sections without intervention, and evaluation reports completion rate, distance reached, and valid lap times.

If imitation stalls, first inspect observations, saturation, and data coverage. If necessary, allow existing fly connections to learn positive magnitude multipliers while preserving their direction, sign, and connection pattern.

### 4. Add assisted reinforcement learning

**Deliver:** resumable PPO training that improves independent driving.

- Initialize PPO’s actor from imitation training.
- Keep the same two action outputs throughout: steering and a signed longitudinal command, mapping positive values to throttle and negative values to braking.
- Begin with short sections and conservative speed limits. Progress to longer sections and complete laps as evaluation succeeds.
- Apply assistance through demonstrations, easier starting conditions, and temporary speed limits. Evaluation uses the learned controller alone.
- Reward forward checkpoint progress and completion; penalize elapsed time and leaving the road. Prevent repeated progress rewards from reversing or oscillating.
- Use CPU training, starting with four environments and one PyTorch thread per worker.
- Save model, optimizer, curriculum position, random state, configuration, and training progress every five minutes and on graceful interruption.

**Pass when:** training can stop and resume, evaluations improve over the initial checkpoint, and the controller completes an unassisted full lap.

Benchmark the complete training loop here. Reduce environment count or graph size to 128 neurons if measured throughput makes sessions impractical; retain the same biological-data requirements.

### 5. Validate reliability and lap-time improvement

**Deliver:** the release checkpoint and an honest account of its performance.

- Evaluate checkpoints using a fixed set of ten starts with small position and heading variations.
- Select checkpoints by completion rate first, then median valid lap time.
- Keep the fastest valid lap separately for replay.
- Compare the imitation checkpoint with subsequent RL checkpoints under identical conditions.
- Check for shortcuts, premature termination, reward exploitation, and dependence on training assistance.

**Pass when:** the release controller completes at least nine of ten evaluation runs, and a later checkpoint improves completion rate or median valid lap time without reducing reliability.

If learning stalls, return to checkpoint 3 or 4. Presentation work must not substitute for demonstrating that the fly controller actually drives.

### 6. Build the presentation and replay experience

**Deliver:** a polished viewer suitable for recording and local use.

- Use a restrained motorsport presentation with a clearly readable circuit and car.
- Follow the user's [display layout reference](docs/references/display-layout.png): place the
  live racing simulation in the larger left pane and information in a dedicated right sidebar.
  Follow the user's later [dashboard sketch](docs/references/dashboard-sketch.png) at the existing
  GUI scale: keybinds under the racing scene, distance under the map, ordered telemetry at upper
  right, and all-neuron activity at lower right. Use the portfolio's white/gray/blue/pink light
  theme and Segoe UI. Keep the planned 2D overhead racing view.
- Display speed, lap progress, current and best lap times, sensor rays, and actual network activations.
- The activity panel is present in manual mode with zero values. Its snapshot API is ready;
  connecting a trained driving/training runner remains part of later checkpoints.
- Compact the driving telemetry to prioritize continuous neuron and propagation traces. An optional
  untrained sensor probe observes manual driving without applying its outputs; this is diagnostic
  activity, not training or a learned driver. Remove the racetrack header and road-width label.
- Include manual driving, live policy driving, and recorded replay.
- Add pause, reset, playback-speed controls, and visibility toggles.
- Show training history separately from the driving view.
- Record successful trajectories so a portfolio demonstration does not depend on a fresh live run.

**Pass when:** a viewer can understand the premise quickly, controls work consistently, and replay reproduces the recorded lap and timing.

### 7. Package and demonstrate the release

**Deliver:** the downloadable Python project, pretrained checkpoint, documentation, and portfolio video.

- Provide installation instructions and commands for manual driving, watching, training/resuming, evaluation, and recording.
- Include the compact extracted graph and its provenance so normal playback works offline.
- Document hardware, training budget, assistance, biological simplifications, and evaluation results.
- Produce a short video showing early failures, improvement, and a successful final lap.
- Test installation and pretrained playback in a clean virtual environment.

**Pass when:** another person can install the project, watch the pretrained controller without retraining, drive manually, and start or resume a training run.

## Shared implementation contracts

- Use Gymnasium’s standard `reset` and `step` interface. Observations contain 20 normalized numerical values; actions contain two continuous values. Version 2 checkpoints identify the 17-ray sensor schema and reject earlier 12-input checkpoints.
- Keep physics and rendering separate so training requires no display.
- Expose commands through `python -m flydriver`: `prepare-data`, `play`, `watch`, `train`, `evaluate`, and `record`.
- Store configuration and graph identity with each checkpoint. Reject incompatible graph, observation, or action configurations when loading.
- Keep evaluation free of teacher intervention and temporary training assistance.
- Record only updated-Shanghai driving metrics, with explicit track identity. Keep teacher
  results distinct from neural results, and report failed-attempt lap times as unavailable.
- Keep the best independently evaluated fly across training sessions. Default playback,
  evaluation and continued training resolve that checkpoint automatically; later regressions
  cannot replace it. Preserve cumulative epoch numbering and compare on ten fixed full-lap starts.
- Treat full laps as the final evaluation task even when training begins from intermediate track sections.

## Assumptions and boundaries

- Local Windows execution on the i5-12600KF with 32 GB RAM; GPU acceleration and overnight training are optional future improvements.
- Approximately one week of a few hours per day, with longer weekend sessions. Checkpoint completion takes precedence over a promised date.
- Improvement is measured across evaluated checkpoints; individual training sessions may regress.
- Lap times are comparable within this simulation, not against real F1 records.
- The standalone project lives in `f1fruitfly/`, with an installable Python package and its own private GitHub repository.
- Browser deployment, whole-brain simulation, camera vision, opponents, and full Grand Prix distance remain outside this release.
