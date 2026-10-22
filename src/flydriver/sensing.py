"""One versioned sensor layout shared by the environment and neural encoder."""

import numpy as np

RAY_ANGLES = np.linspace(-np.pi / 2, np.pi / 2, 17)
RAY_RANGE = 180.0
OBSERVATION_NAMES = tuple(f"ray_{degrees:+g}_degrees" for degrees in np.degrees(RAY_ANGLES)) + (
    "speed",
    "lateral_speed",
    "yaw_rate",
)
OBSERVATION_SIZE = len(OBSERVATION_NAMES)
OBSERVATION_SCHEMA = "forward-road-rays-17-v2"
