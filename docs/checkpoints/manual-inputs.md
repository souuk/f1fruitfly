# Progressive keyboard controls and trail-braking

Historical checkpoint documentation. Current commands and measurements use only the
updated Shanghai circuit; see [current status](current-shanghai-only.md). Removed
executable artifacts and old-road result files remain available in prior Git branches.

The user requested racing-game-style brake/turn controls while retaining the F1 reference profile.
Manual driving now shapes keyboard intent before sending normal actions to the same physical car.
It does not add tire grip, increase steering force, or bypass the combined-force limit.

## Behavior

- Steering builds progressively, centers faster on release, and crosses center quickly when
  countersteering. Short key taps provide smaller steering inputs.
- A held brake key builds progressively to full pressure in a straight line. As steering builds,
  the requested pressure tapers toward 55% at full steering, leaving more tire grip for turning.
- Releasing the brake smoothly reduces its pressure to zero before a held throttle can resume.
  Throttle builds quickly; lifting the throttle coasts immediately.
- Reset, pause, and focus loss clear the filter state. Existing keyboard bindings still apply.
- Filters sample at the fixed 30 Hz action rate, independent of rendering frequency.
- `play --raw-inputs` restores immediate keyboard commands without assistance. Direct environment
  and learned-controller actions do not pass through these manual filters.
- The existing throttle/brake meter shows the actual command after assistance.

The 55% corner-braking target and input rates are manual-control settings, not published F1
specifications. Turning while holding the brake trades some braking force for turning grip.
Approach tight corners at an appropriate speed; the assistance does not follow a racing line or
remove the need to slow down. Straight-line full braking remains available with steering centered.

## Evidence

A scripted comparison starts both cars at 216 km/h, holds the brake for 0.3 s while straight,
then holds brake + left for 0.6 s. Raw keyboard commands turn the car **6.076°**; assisted commands
turn it **13.539°**. Both use the same `Car.advance` implementation. The assisted car retains more
speed (140.652 versus 118.882 km/h) because it brakes less while turning. This is a deterministic
input-response check, not human playtesting or a lap-time performance comparison.

Every standalone calibration measurement exactly matches the preceding profile: 0–100 km/h
2.583 s, 0–200 km/h 4.550 s, 0–300 km/h 8.758 s, terminal speed 350.829 km/h, braking distances,
5.5 g braking ceiling, and the speed-dependent lateral budget. The published dimensions/mass,
estimated power/drag/tire parameters, and direct action semantics have not changed.
See [the vehicle reference](../vehicle-reference.md) for sources and limitations.

The test suite checks progressive input, corner-braking release/restoration, throttle handoff,
fast countersteering, reset/pause/focus clearing, bounded deterministic action streams, the
physical brake-and-turn comparison, raw-mode CLI dispatch, all existing calibration checks,
and a complete physical Shanghai lap. The rebuilt wheel launches in both input modes.

Results: [manual-input-results.json](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/manual-input-results.json).
