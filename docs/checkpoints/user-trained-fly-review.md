# User-trained fly review

The user's current `artifacts/imitation.pt` was copied before evaluation so concurrent
training could not change the measured weights. Snapshot SHA-256:
`262a275ee0fe736670c43172d027c170fd36384938d3508fa82859a43c766aff`.
The saved training report's checkpoint hash matches this snapshot. Installed-package
evaluation uses the normal ten fixed starts, corrected Shanghai geometry, unchanged vehicle
physics and direct neural outputs, without teacher assistance.

| Measurement | Result |
| --- | --- |
| Valid completed laps | 0 / 10 |
| Fastest / median valid lap | Unavailable |
| Mean route distance reached | 761.766 m / 5,451 m (13.975%) |
| Furthest route distance reached | 761.956 m |
| Termination | Off track in all ten attempts |
| Simulation time before termination | 15.158–15.167 s |
| Mean speed over these partial attempts | 183.507 km/h |
| Peak speed | 306.098 km/h |

These speeds describe unsuccessful partial attempts, not completed-lap pace. There is no
valid corrected-track lap time to report for this saved candidate. The earlier validated
bundled fly uses the schematic road, so its lap time is not a corrected-track comparison.

The latest report records a 200-epoch fine-tuning run, initialized from checkpoint
`3d7cfb1514fbd819937fb37c6c958e9e6cd5dd1cdf460ce1e7de5bf9d10e73e2`.
Epoch 200 is selected. Its five development checks also contain no completed laps; their
mean distances are 446.48, 623.59, 583.47, 637.52 and 761.72 m. The earlier recovery candidate
reached 750.47 m on the same three development starts. Repeated training has improved this
measure only slightly, despite reduced imitation loss.

The user reports at least 1,000 total epochs across repeated invocations. Each invocation
overwrites the same candidate/report and starts a fresh optimizer and selection history;
the files do not provide an archive of all prior sessions. This review therefore establishes
the current saved model's behavior and the latest run's checks, not the fastest result of
every historical checkpoint. It does not infer lap time from partial distance or peak speed.

No model, default playback selection, or training process was changed. The frozen evaluation
and matching latest training report are committed alongside this review. The evaluated
checkpoint remains under ignored `artifacts/user-training-review-20261022/`.
