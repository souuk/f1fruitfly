"""Keyboard input assistance, separate from the car and the policy action interface."""

from flydriver.vehicle import ACTION_HZ

STEER_PRESS_RATE = 4.0
STEER_RELEASE_RATE = 6.0
STEER_REVERSE_RATE = 8.0
BRAKE_PRESS_RATE = 8.0
BRAKE_RELEASE_RATE = 6.0
THROTTLE_PRESS_RATE = 10.0
CORNER_BRAKE_LIMIT = 0.55


def approach(value: float, target: float, rate: float) -> float:
    delta = rate / ACTION_HZ
    return value + max(-delta, min(target - value, delta))


class KeyboardAssist:
    """Sample once per 30 Hz manual action, never once per rendered frame.

    Steering eases in and centers quickly. Braking builds to full strength in a
    straight line, then trails toward 55% at full steering. Releasing the brake
    eases it to zero before throttle can return. All output remains ordinary
    physical steering/throttle/brake commands; grip and vehicle stats stay in Car.
    """

    def __init__(self):
        self.clear()

    def clear(self):
        self.steering = self.brake = self.throttle = 0.0

    def sample(self, steering: float, throttle: bool, brake: bool) -> tuple[float, float]:
        if steering == 0:
            rate = STEER_RELEASE_RATE
        elif steering * self.steering < 0:
            rate = STEER_REVERSE_RATE
        else:
            rate = STEER_PRESS_RATE
        self.steering = approach(self.steering, steering, rate)
        brake_target = (1 - (1 - CORNER_BRAKE_LIMIT) * abs(self.steering)) if brake else 0.0
        rate = BRAKE_PRESS_RATE if brake_target > self.brake else BRAKE_RELEASE_RATE
        self.brake = approach(self.brake, brake_target, rate)
        if brake or self.brake > 0 or not throttle:
            self.throttle = 0.0
        else:
            self.throttle = approach(self.throttle, 1.0, THROTTLE_PRESS_RATE)
        return self.steering, -self.brake if self.brake > 0 else self.throttle
