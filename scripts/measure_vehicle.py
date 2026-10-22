"""Reproduce straight-line calibration checks without a track or graphical display.

Run with: uv run --no-sync python scripts/measure_vehicle.py
"""

import argparse
import json
from pathlib import Path

import numpy as np

from flydriver.vehicle import (
    DT,
    GRAVITY,
    PHYSICS_HZ,
    REFERENCE_CAR,
    Car,
    available_grip,
)


def measure() -> dict:
    car = Car(0, 0, 0)
    acceleration_times = {}
    for tick in range(60 * PHYSICS_HZ):
        car.advance(np.array([0, 1]))
        for kph in (100, 200, 300):
            if str(kph) not in acceleration_times and car.speed * 3.6 >= kph:
                acceleration_times[str(kph)] = (tick + 1) * DT
    terminal = car.speed * 3.6
    car = Car(0, 0, 0, speed=300 / 3.6)
    peak_deceleration = 0
    brake_to_100 = None
    for tick in range(10 * PHYSICS_HZ):
        car.advance(np.array([0, -1]))
        peak_deceleration = max(peak_deceleration, -car.acceleration / GRAVITY)
        if brake_to_100 is None and car.speed * 3.6 <= 100:
            brake_to_100 = {"seconds": (tick + 1) * DT, "distance_m": car.x}
        if car.speed == 0:
            break
    assert brake_to_100 is not None and car.speed == 0
    return {
        "reference_car": REFERENCE_CAR,
        "interpretation": "2D estimated dynamics calibrated to generic public F1 envelopes; "
        "not measured AMR24 telemetry or evidence of a trained driver.",
        "physics_hz": PHYSICS_HZ,
        "zero_to_kmh_seconds": acceleration_times,
        "terminal_speed_after_60_seconds_kmh": terminal,
        "braking_300_to_100": brake_to_100,
        "braking_300_to_0": {"seconds": (tick + 1) * DT, "distance_m": car.x},
        "peak_braking_g": peak_deceleration,
        "available_lateral_g_at_260_kmh": available_grip(260 / 3.6) / GRAVITY,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/vehicle-calibration.json"))
    args = parser.parse_args()
    result = measure()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
