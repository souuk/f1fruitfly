# Handling and portfolio theme update

Historical checkpoint documentation. Current commands and measurements use only the
updated Shanghai circuit; see [current status](current-shanghai-only.md). Removed
executable artifacts and old-road result files remain available in prior Git branches.

The user reported weak maneuverability, especially at high speed, and requested white backgrounds,
a gray track, a blue or blossom-pink accent, and typography matching the portfolio.

## Handling

The previous 11 m/s² fixed lateral-acceleration budget limited high-speed cornering severely.
Most steering input saturated this limit, while holding the key continued to add outward slip.
The large physical steering angle also took time to unwind after release.

- Use an arcade grip budget of `14 + 0.006 * speed²` m/s², with speed in m/s. The quadratic term
  approximates a downforce contribution for approachable handling; it is not calibrated F1 physics.
- Map normalized steering input to the usable steering angle at the current speed. Full input
  reaches the grip limit; partial input remains useful across the range.
- Raise steering slew from 1.8 to 2.4 rad/s and yaw response from 8 to 12 per second. Releasing or
  reversing steering no longer waits for a large, already saturated wheel angle to unwind.
- Keep a small, damped outward slip proportional to actual cornering load. Holding excess steering
  no longer creates an additional slip penalty. Keep acceleration, braking, drag, and maximum speed.
- Keep actions `[steering, signed_throttle_brake]` in `[-1, 1]` and the same 12 observations.
  Geometric controllers should divide their requested wheel angle by `steering_limit(speed)`.
  Any future driving policy must train against these updated action semantics.

Direct fixed-step comparisons against commit `c443569` hold speed constant with drag-balanced
throttle and measure `speed / yaw_rate` after one second of full steering:

| Speed | Previous radius | Updated radius |
|---|---:|---:|
| 108 km/h | 81.8 m | 46.4 m |
| 162 km/h | 184.2 m | 77.4 m |
| 216 km/h | 327.4 m | 101.1 m |
| 270 km/h | 511.5 m | 117.8 m |

At 216 km/h, yaw falls to about 5.2% of its full-turn value 250 ms after release; previously it
remained at the grip limit over that interval. These are deterministic model measurements, not
human playtesting. Braking still reduces turning radius; tight corners still require lower speed.

## Presentation

Use the portfolio's actual light-theme values from `souuk.net/src/styles.css`: white surfaces,
`#202020` text, `#686868` supporting text, `#d7d7d7` rules, and `#006fa6` blue data marks.
Use a gray road with distinct edges, a blossom-pink car, dark wheels/cockpit/front wing, white
rear wing, and blue sensors. Preserve the simulation-left / information-right composition.

The website requests Segoe UI Variable with Segoe UI fallback. On Windows, Pygame now loads
Segoe UI regular and semibold explicitly, matching that fallback and the website's 600-weight
headings. This avoids `SysFont("Segoe UI")` resolving to Segoe UI Light. Other platforms use
available DejaVu Sans, Liberation Sans, or Arial; no proprietary font files are bundled.

![Updated manual-driving display](handling-theme.png)

## Validation

- **87 local tests pass**, including all source-data/controller regressions and six added handling
  cases covering high-speed turn radii, analog steering, release/countersteering, and braking.
- The physical Shanghai fixture completes all 32 gates in **275.451 simulation seconds** through
  ordinary environment actions. It uses privileged track geometry, not a learned policy.
- Ruff checks and formatting pass. A rebuilt wheel installed into the separate smoke environment
  runs headless driving and the controller diagnostic without raw biological data.
- Desktop 1440 × 900, compact 1024 × 720, and off-track recovery captures were inspected.

Machine-readable measurements and test evidence: [handling-results.json](https://github.com/souuk/f1fruitfly/blob/f25df69/docs/checkpoints/handling-results.json).
Checkpoint 3 training remains future work.
