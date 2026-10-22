import numpy as np
import pytest

from flydriver.teacher import TeacherConfig, TeacherDriver
from flydriver.track import Track


def test_fast_profile_reaches_cruise_and_brakes_before_tight_corners():
    teacher = TeacherDriver(Track.shanghai(), TeacherConfig(max_speed=250 / 3.6))
    speed = teacher.speed_profile
    assert np.isfinite(speed).all()
    assert speed.min() >= teacher.config.min_speed
    assert speed.max() == pytest.approx(250 / 3.6)
    assert speed.min() < 15
    spacing = teacher.track.length / len(speed)
    allowed = np.roll(speed, -1) ** 2 + 2 * teacher.config.braking_deceleration * spacing
    assert (speed**2 <= allowed + 1e-8).all()
    assert teacher.target_speed(-1, 40) == pytest.approx(
        teacher.target_speed(teacher.track.length - 1, 40)
    )


@pytest.mark.parametrize(
    "options",
    [
        {"max_speed": 0},
        {"max_speed": float("nan")},
        {"max_speed": 500 / 3.6},
        {"braking_deceleration": 0},
        {"grip_fraction": 1},
    ],
)
def test_invalid_fast_teacher_settings_are_rejected(options):
    with pytest.raises(ValueError):
        TeacherConfig(**options)
