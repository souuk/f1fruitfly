# Prepare successful bounded racing-teacher demonstrations

The bounded racing-line teacher provides a faster next curriculum after the
conservative stages. This is teacher data preparation, not a neural lap record.
The published fly remains the [258.975-second model](faster-neural-laps.md).

All data uses updated TUM Shanghai, identity
`c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb`.
The retained plan `data/teachers/racing-cap-48mps.npz` has a 48 m/s offline target
bound and SHA-256
`4d72c4c407d02ee75dbf4af70b28a0dd63de728192694504001d7e9a7a0f5425`.
It does not limit the car or learned policy at runtime.

Collect two laps and 128 perturbed sections, seed 20261204. Both teacher laps
complete in **128.430 seconds**, and **119/128** sections survive. Nine sections
fail near their starts. The raw 130 episodes contain **61,612 samples** and remain
committed as `data/demonstrations/racing-48mps-raw.npz`, SHA-256
`baf24622e2c1b970c8d1954985e45654202511321ce7146da06e8d7a383a08a3`.
Collection takes 144.175 seconds in the local Windows environment while another
training trial is active. This is not a throughput comparison.

`filter_teacher_demonstrations.py` retains only successful teacher-driven
episodes, excluding the failed sections' **280 samples**. The prepared curriculum
is **61,332 samples across 121 episodes**, including both full laps and 119
sections. Sensor values and action labels are unchanged; retained episode IDs
are compacted without merging independent trajectories. The source bytes stay
unchanged, and the output records the source hash, retained original IDs and all
rejected outcomes. [Filtering provenance and teacher outcomes](racing-48mps-accepted.json).

The prepared file `data/demonstrations/racing-48mps.npz` has SHA-256
`7071dd58137c129bd2e6d9d69d2673538e4205888c2439ca80104300d9f3294a`.
Rebuild with a new output path:

```powershell
uv run --no-sync python scripts/filter_teacher_demonstrations.py --source data/demonstrations/racing-48mps-raw.npz --output artifacts/racing-48mps-accepted-new.npz
```

The output's file hash can differ when the recorded source path changes; its
observations, actions, episode IDs and teacher provenance remain reproducible.
The filter refuses mixed policy rollouts and neural recovery labels: a neural
failure can still provide useful teacher labels, so it must not be discarded by
this teacher-execution rule. It also refuses fewer than two retained episodes,
missing indexed validity outcomes and existing output files.

Seven filter regression tests pass, covering exact retained arrays and labels, independent
episode IDs, immutable source/output files, source hash, preserved plan identity,
and rejection of neural rollouts and invalid selections. Both committed datasets
pass the standard graph/track/sensor loader; Ruff lint/format and whitespace checks
pass. Training on this prepared dataset still needs independent canonical and
additional-start driving checks before any model can replace the incumbent.

For a rejected retained racing trial, recovery can use the same teacher plan:

```powershell
uv run --no-sync python scripts/recover_curriculum_trial.py --trial artifacts/racing-48mps-trial/report.json --base data/demonstrations/racing-48mps.npz --teacher-plan data/teachers/racing-cap-48mps.npz --output artifacts/racing-48mps-recovery --evaluation-workers 4
```

The runner verifies both the original dataset hash and its teacher-plan hash before
writing output. Collection uses the actual racing line and bounded speed profile,
records the plan hash with its teacher labels, and checks that neither source
actor nor teacher plan changes during collection. Accepted rescues remain offline
training data. Cruise collection retains its original 15 m/s default; choosing
both a cruise target and racing plan is rejected.

Twenty-one targeted curriculum/filter tests pass, including matching-plan routing,
missing or wrong plan rejection before collection, cruise/plan conflict rejection,
retained actor integrity and preserved source datasets. Existing driving gates
still determine whether any recovery actor becomes best.
