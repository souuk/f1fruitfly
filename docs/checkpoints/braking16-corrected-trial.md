# Reject the coordinated stronger-braking recovery trial

The protected neural driver remains epoch **8,339**, with **150.017430 seconds**
canonical median and **30/30** completed publication-gate laps. This improves the
independently reproduced **179.268688-second** baseline by **16.32%**. The
100.476-second racing teacher and sub-90-second neural target remain outstanding.

The rejected 0.30-mixture, 0.01-ridge pedal candidate provided failure states for
four recovery attempts. The stronger-braking centerline teacher rescued **36/36**
episodes and supplied **14,585** corrections. Merging those with 66,302 accepted
examples produced **80,887** samples. A bounded 100-epoch coordinated fit from
the protected actor used learning rate 0.0001, seed 113 and ten-epoch evaluations.
All eleven evaluated candidates failed all ten canonical starts: **0/110** laps.
No additional-start promotion gate was warranted. The completed ledger reached
**8,439**, with the incumbent bytes unchanged. Collection and training/checks
together took **605.126 seconds**; training/checks alone took **484.394 seconds**.
Lower supervised error did not establish reliable closed-loop driving. This run
does not show that further unrestricted fitting would recover pace or completion.

All candidates, corrected data, initial actor, teacher configuration, reports and
exact experiment source remain in `data/checkpoints/braking16-corrected-trial/`.
[Complete result](braking16-corrected-trial.json). The configured CPU budget is
six threads on eight available logical CPUs, with one thread per driving worker.
The active environment remains editable. Shanghai geometry, vehicle physics,
twenty sensor observations, real fly graph and ordered valid-lap rules are unchanged.
The accepted hash remains
`51eae7225cfdeeab1bac67fa025965ca6273c87009d80352c97a34d6487a4dcb`.

The next useful pace experiment is to collect two full, section-complete laps
from the already probed zero-offset racing teacher at grip fraction 0.6, whose
single teacher-only lap was 138.285 seconds. Check its complete coverage and use
small pedal-only target mixtures with the protected steering function before
unfreezing the encoder. Apply the ten-plus-twenty-start gate to any improvement.
That teacher probe is separate from the neural result and the racing benchmark.

At the user's request, branch cleanup removed **26 remote and 25 local** merged
refs, preserving major full-lap pace milestones and the unmerged
`feat/parallel-driving-checks` CI-fix branch. All removed tips are ancestors of
master. The [inventory](branch-pruning-2026-10-23.json) records exact hashes;
`prune: true` identifies removed refs. The active wrap-up branch was excluded.
No experiment evidence or reachable commit history was discarded.
