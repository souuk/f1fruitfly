import numpy as np
import pygame
import pytest

from flydriver.environment import DrivingEnv
from flydriver.viewer import Controls, RaceView, format_time, run_manual


def key(kind, code):
    return pygame.event.Event(kind, key=code)


def test_keyboard_actions_and_braking_priority():
    controls = Controls(raw_inputs=True)
    controls.handle(key(pygame.KEYDOWN, pygame.K_w))
    controls.handle(key(pygame.KEYDOWN, pygame.K_a))
    np.testing.assert_array_equal(controls.action(), [1, 1])
    controls.handle(key(pygame.KEYDOWN, pygame.K_SPACE))
    np.testing.assert_array_equal(controls.action(), [1, -1])
    controls.handle(key(pygame.KEYUP, pygame.K_a))
    controls.handle(key(pygame.KEYUP, pygame.K_SPACE))
    controls.handle(key(pygame.KEYDOWN, pygame.K_d))
    np.testing.assert_array_equal(controls.action(), [-1, 1])


def test_focus_loss_pause_reset_and_visibility():
    controls = Controls()
    controls.handle(key(pygame.KEYDOWN, pygame.K_w))
    controls.handle(pygame.event.Event(pygame.WINDOWFOCUSLOST))
    assert controls.paused
    np.testing.assert_array_equal(controls.action(), [0, 0])
    controls.handle(key(pygame.KEYDOWN, pygame.K_p))
    assert not controls.paused
    controls.handle(key(pygame.KEYDOWN, pygame.K_v))
    assert not controls.sensors
    controls.handle(key(pygame.KEYDOWN, pygame.K_r))
    assert controls.reset
    np.testing.assert_array_equal(controls.action(), [0, 0])


def test_event_driven_controls_actually_drive_and_brake_the_environment():
    env = DrivingEnv()
    env.reset()
    controls = Controls()
    controls.handle(key(pygame.KEYDOWN, pygame.K_UP))
    for _ in range(60):
        env.step(controls.action())
    assert env.car.speed > 10
    controls.handle(key(pygame.KEYDOWN, pygame.K_DOWN))
    for _ in range(60):
        env.step(controls.action())
    assert env.car.speed == 0


def test_rendering_does_not_advance_physics_and_rgb_contract():
    env = DrivingEnv(render_mode="rgb_array")
    env.reset()
    before = env.car.position.copy()
    first, second = env.render(), env.render()
    assert first.shape == (900, 1440, 3)
    assert first.dtype == np.uint8
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(env.car.position, before)
    assert env.ticks == 0
    env.close()


@pytest.mark.parametrize("size", [(1440, 900), (1024, 720)])
def test_headless_keyboard_app_has_bounded_exit_and_png(tmp_path, size):
    path = tmp_path / "view.png"
    run_manual(width=size[0], height=size[1], headless=True, frames=3, screenshot=path)
    assert path.read_bytes().startswith(b"\x89PNG")
    assert pygame.image.load(path).get_size() == size


def test_headless_requires_explicit_bound_and_window_has_minimum_size():
    with pytest.raises(ValueError, match="requires --frames"):
        run_manual(headless=True)
    with pytest.raises(ValueError, match="at least"):
        RaceView(800, 600, headless=True)


def test_lap_time_format():
    assert format_time(None) == "--:--.---"
    assert format_time(65.125) == "01:05.125"
    assert format_time(59.9999) == "01:00.000"


def test_teacher_watch_applies_teacher_and_marks_fly_inactive(monkeypatch):
    from flydriver.racing import DEFAULT_RACING_PLAN

    snapshots = []
    original_draw = RaceView.draw

    def draw(view, env, **kwargs):
        result = original_draw(view, env, **kwargs)
        snapshots.append(
            (
                env.car.speed,
                kwargs["teacher"],
                kwargs["neural"],
                view.neural_mode,
                view.neural_activity.copy(),
                view.neural_readout,
            )
        )
        return result

    monkeypatch.setattr(RaceView, "draw", draw)
    run_manual(headless=True, frames=5, teacher_plan=DEFAULT_RACING_PLAN)
    assert snapshots[-1][0] > 0
    for _, teacher, neural, mode, activity, readout in snapshots:
        assert teacher and neural is None and mode == "teacher"
        assert not activity.any() and readout is None


def test_teacher_watch_cannot_apply_a_fly_simultaneously(tmp_path):
    with pytest.raises(ValueError, match="Choose teacher playback"):
        run_manual(headless=True, frames=1, teacher_plan=tmp_path / "teacher.npz", probe=True)


def test_live_probe_supplies_real_traces_without_applying_its_outputs(monkeypatch):
    from flydriver.vehicle import Car

    actions, snapshots = [], []
    original_advance = Car.advance
    original_draw = RaceView.draw

    def advance(car, action):
        actions.append(action.copy())
        return original_advance(car, action)

    def draw(view, env, **kwargs):
        snapshots.append(kwargs.get("neural"))
        return original_draw(view, env, **kwargs)

    monkeypatch.setattr(Car, "advance", advance)
    monkeypatch.setattr(RaceView, "draw", draw)
    run_manual(headless=True, frames=5, probe=True)
    assert actions and snapshots
    assert not np.asarray(actions).any()
    assert all(sample.mode == "probe" for sample in snapshots)
    assert snapshots[-1].round_activity.shape == (3, 256)
    assert np.any(snapshots[-1].readout != 0)
