"""Offline racing-line and lap-time search; never used by neural policy inference."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from flydriver.sensing import RAY_RANGE
from flydriver.track import Track, cross
from flydriver.vehicle import (
    GRAVITY,
    MASS,
    MAX_SPEED,
    WHEELBASE,
    Car,
    available_grip,
    drive_force,
    road_load,
    steering_limit,
    terminal_speed,
)

DEFAULT_RACING_PLAN = Path(__file__).parent / "assets" / "racing-teacher.npz"


def geometry_id(track: Track) -> str:
    return hashlib.sha256(track.identity_bytes()).hexdigest()


@dataclass(frozen=True)
class RacingConfig:
    grip_fraction: float = 0.85
    brake_fraction: float = 0.8
    lookahead_seconds: float = 0.4
    line_blend: float = 1.0
    visibility_distance: float = 0.0
    speed_cap_mps: float = 0.0

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())).all() or not (
            0.25 <= self.grip_fraction <= 0.98
            and 0.2 <= self.brake_fraction <= 0.95
            and 0.25 <= self.lookahead_seconds <= 1.0
            and 0 <= self.line_blend <= 1
            and 0 <= self.visibility_distance <= 120
            and (self.speed_cap_mps == 0 or 7 <= self.speed_cap_mps <= MAX_SPEED)
            and (
                not self.visibility_distance
                or self.visibility_distance + 30 + self.lookahead_seconds * terminal_speed()
                <= RAY_RANGE
            )
        ):
            raise ValueError("Invalid racing teacher configuration")


def visible_line_offsets(track: Track, offsets: np.ndarray, horizon: float) -> np.ndarray:
    """Avoid position changes for corners beyond the student's forward sensor horizon."""
    before = track.sample(track.distance[:-1] - 6)[1]
    after = track.sample(track.distance[:-1] + 6)[1]
    curvature = abs((after - before + np.pi) % (2 * np.pi) - np.pi) / 12
    future = np.maximum.reduce(
        [
            np.interp(
                track.distance[:-1] + distance, track.distance[:-1], curvature, period=track.length
            )
            for distance in np.arange(0, horizon + 1, 10)
        ]
    )
    mask = np.clip((future - 0.001) / 0.002, 0, 1)
    for _ in range(2):
        mask = sum(
            np.roll(mask, shift) * weight
            for shift, weight in ((-2, 1 / 16), (-1, 4 / 16), (0, 6 / 16), (1, 4 / 16), (2, 1 / 16))
        )
    return offsets * mask


def upstream_line_offsets(track: Track) -> np.ndarray:
    """Project the attributed TUM minimum-curvature reference into road coordinates."""
    source = np.loadtxt(Path(__file__).parent / "assets" / "shanghai-tum.csv", delimiter=",")
    race = np.loadtxt(Path(__file__).parent / "assets" / "shanghai-tum-raceline.csv", delimiter=",")
    scale = 5451 / np.linalg.norm(np.roll(source[:, :2], -1, axis=0) - source[:, :2], axis=1).sum()
    expected = (source[:, :2] - source[:, :2].mean(axis=0)) * scale
    if track.center.shape != expected.shape or not np.allclose(track.center, expected, atol=1e-7):
        raise ValueError("TUM reference line requires its matching Shanghai geometry")
    race = (race - source[:, :2].mean(axis=0)) * scale
    tangent = track.tangent + np.roll(track.tangent, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    delta = np.roll(race, -1, axis=0) - race
    relative = race[None, :, :] - track.center[:, None, :]
    denominator = cross(normal[:, None, :], delta[None, :, :])
    safe = np.where(abs(denominator) > 1e-10, denominator, 1)
    offsets = cross(relative, delta[None, :, :]) / safe
    fraction = cross(relative, normal[:, None, :]) / safe
    valid = (abs(denominator) > 1e-10) & (fraction >= 0) & (fraction <= 1)
    distance = np.where(valid, abs(offsets), np.inf)
    selected = np.argmin(distance, axis=1)
    if not np.isfinite(distance[np.arange(len(track.center)), selected]).all():
        raise ValueError("Reference line does not intersect every road normal")
    return np.clip(
        offsets[np.arange(len(track.center)), selected],
        -track.half_widths[:, 0] + 2,
        track.half_widths[:, 1] - 2,
    )


def optimize_line(track: Track, *, iterations: int = 500) -> tuple[np.ndarray, dict]:
    """Optimize a periodic in-road path with a differentiable lap-time proxy.

    The proxy proposes lines; only actual valid driving laps can accept a teacher.
    Length and curvature both contribute, so the shortest geometric path need not win.
    """
    if iterations < 1:
        raise ValueError("Line optimization needs positive iterations")
    torch.set_num_threads(1)
    n = len(track.center)
    routes = track.distance[:-1]
    tangent = track.tangent + np.roll(track.tangent, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    centers = torch.tensor(track.center, dtype=torch.float64)
    normal = torch.tensor(normals, dtype=torch.float64)
    seed_offsets = upstream_line_offsets(track) if track.variable_widths else np.zeros(n)
    widths = track.half_widths
    limits = np.where(seed_offsets >= 0, widths[:, 1] - 2, widths[:, 0] - 2)
    parameters = torch.tensor(
        np.arctanh(np.clip(seed_offsets / limits, -0.999, 0.999)),
        dtype=torch.float64,
        requires_grad=True,
    )
    optimizer = torch.optim.Adam([parameters], lr=0.06)
    widths = track.width_at(routes)
    lower = torch.tensor(-widths[:, 0] + 2, dtype=torch.float64)
    upper = torch.tensor(widths[:, 1] - 2, dtype=torch.float64)
    initial = None
    best, best_loss = np.zeros(n), float("inf")
    for _ in range(iterations):
        offsets = parameters.tanh() * torch.where(parameters >= 0, upper, -lower)
        offsets = torch.maximum(lower, torch.minimum(upper, offsets))
        path = centers + normal * offsets[:, None]
        delta = torch.roll(path, -1, 0) - path
        ds = delta.norm(dim=1).clamp_min(0.1)
        previous = torch.roll(delta, 1, 0)
        cross = previous[:, 0] * delta[:, 1] - previous[:, 1] * delta[:, 0]
        curvature = (
            2 * cross / (previous.norm(dim=1) * ds * (previous + delta).norm(dim=1)).clamp_min(0.01)
        )
        # Minimum curvature is a proposal objective. Actual lap time, including
        # acceleration/braking and boundary checks, decides every accepted teacher.
        loss = (
            5000 * (ds * curvature.square()).sum()
            + ds.sum() / terminal_speed()
            + 150 * (curvature - torch.roll(curvature, 1)).square().sum()
        )
        if initial is None:
            initial = float(loss.detach())
        if float(loss.detach()) < best_loss:
            best_loss = float(loss.detach())
            best = offsets.detach().numpy().copy()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    dense = np.interp(track.distance[:-1], routes, best, period=track.length)
    dense = np.clip(dense, -track.half_widths[:, 0] + 2, track.half_widths[:, 1] - 2)
    return dense, {
        "iterations": iterations,
        "proxy": "length_plus_integrated_squared_curvature",
        "initial_proxy_cost": initial,
        "best_proxy_cost": best_loss,
        "initializer": "TUM minimum-curvature reference" if track.variable_widths else "centerline",
        "maximum_offset_m": float(abs(dense).max()),
    }


class RacingTeacher:
    """Follow an optimized path with grip/braking/power-limited speed planning."""

    def __init__(
        self,
        track: Track,
        offsets: np.ndarray,
        config: RacingConfig | None = None,
        speed_gains: np.ndarray | None = None,
    ):
        self.track = track
        self.config = config or RacingConfig()
        self.offsets = np.asarray(offsets, dtype=np.float64).copy()
        n = len(track.center)
        self.speed_gains = np.ones(32) if speed_gains is None else np.asarray(speed_gains).copy()
        if (
            self.offsets.shape != (n,)
            or not np.isfinite(self.offsets).all()
            or (self.offsets < -track.half_widths[:, 0] + 1.5).any()
            or (self.offsets > track.half_widths[:, 1] - 1.5).any()
            or self.speed_gains.shape != (32,)
            or not np.isfinite(self.speed_gains).all()
            or (self.speed_gains < 0.6).any()
            or (self.speed_gains > 1.25).any()
        ):
            raise ValueError("Invalid racing line or local speed gains")
        self.profile_distance = track.distance[:-1]
        tangent = track.tangent + np.roll(track.tangent, 1, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        self.points = track.center + normal * self.offsets[:, None] * self.config.line_blend
        delta = np.roll(self.points, -1, axis=0) - self.points
        self.ds = np.linalg.norm(delta, axis=1)
        previous = np.roll(delta, 1, axis=0)
        cross = previous[:, 0] * delta[:, 1] - previous[:, 1] * delta[:, 0]
        raw = (
            2
            * cross
            / np.maximum(
                np.linalg.norm(previous, axis=1)
                * self.ds
                * np.linalg.norm(previous + delta, axis=1),
                1e-8,
            )
        )
        # Curvature averaged over 12 m, as in the earlier teacher.
        self.curvature = sum(np.roll(raw, shift) for shift in range(-2, 3)) / 5
        if self.config.visibility_distance:
            driven = visible_line_offsets(track, self.offsets, self.config.visibility_distance)
            # Reuse the exact same geometry/profile implementation after fixing
            # the observable line. Store original offsets and config for replay.
            visible = RacingTeacher(
                track, driven, replace(self.config, visibility_distance=0), self.speed_gains
            )
            self.points, self.ds, self.curvature = visible.points, visible.ds, visible.curvature
            self.speed_profile = visible.speed_profile
        else:
            self.speed_profile = self._speed_profile()

    def _speed_profile(self):
        speeds = np.linspace(3, terminal_speed(), 1024)
        load = speeds**2 / np.array([available_grip(float(speed)) for speed in speeds])
        gains = np.interp(
            self.profile_distance,
            np.arange(32) * self.track.length / 32,
            self.speed_gains,
            period=self.track.length,
        )
        fraction = np.minimum(self.config.grip_fraction * gains, 0.98)
        limits = np.interp(fraction / np.maximum(abs(self.curvature), 1e-8), load, speeds)
        if self.config.speed_cap_mps:
            # Bound the offline target before propagating braking and acceleration.
            # This never clamps the simulated car or a learned controller's actions.
            limits = np.minimum(limits, self.config.speed_cap_mps)
        for _ in range(3):
            for i in range(len(limits) - 1, -1, -1):
                v = limits[(i + 1) % len(limits)]
                grip = available_grip(float(v))
                lateral = min(v * v * abs(self.curvature[(i + 1) % len(limits)]) / grip, 0.98)
                braking = self.config.brake_fraction * grip * math.sqrt(1 - lateral**2)
                limits[i] = min(limits[i], math.sqrt(v * v + 2 * braking * self.ds[i]))
            for i in range(len(limits)):
                previous = (i - 1) % len(limits)
                v = float(limits[previous])
                grip = available_grip(v)
                lateral = min(v * v * abs(self.curvature[previous]) / grip, 0.98)
                force = min(drive_force(v), MASS * grip * math.sqrt(1 - lateral**2))
                acceleration = max(0.0, (force - road_load(v)) / MASS)
                limits[i] = min(limits[i], math.sqrt(v * v + 2 * acceleration * self.ds[previous]))
        return limits

    def target_speed(self, route: float, speed: float) -> float:
        return float(
            np.interp(
                (route + max(3, speed * 0.15)) % self.track.length,
                self.profile_distance,
                self.speed_profile,
                period=self.track.length,
            )
        )

    def action(self, car: Car) -> np.ndarray:
        route = float(self.track.project(car.position)[0])
        lookahead = max(8.0, self.config.lookahead_seconds * car.speed)
        target = np.array(
            [
                np.interp(
                    (route + lookahead) % self.track.length,
                    self.profile_distance,
                    self.points[:, axis],
                    period=self.track.length,
                )
                for axis in (0, 1)
            ]
        )
        delta = target - car.position
        distance = max(float(np.linalg.norm(delta)), 1.0)
        angle = math.atan2(delta[1], delta[0]) - car.heading
        steering = math.atan2(2 * WHEELBASE * math.sin(angle), distance) / steering_limit(car.speed)
        desired = self.target_speed(route, car.speed)
        ahead = self.target_speed(route + 3, car.speed)
        acceleration = (desired - car.speed) * 1.5 + car.speed * (ahead - desired) / 3
        force = MASS * acceleration + road_load(car.speed)
        # The teacher must reserve tire force for the steering it is actually
        # requesting, including recovery from line error. This becomes a neural
        # training label, never an extra filter on learned-policy actions.
        pursuit_curvature = abs(2 * math.sin(angle) / distance)
        grip = available_grip(car.speed)
        lateral_use = min(car.speed**2 * pursuit_curvature / grip, 0.98)
        longitudinal_force = MASS * grip * math.sqrt(1 - lateral_use**2)
        force = float(np.clip(force, -longitudinal_force, longitudinal_force))
        if force >= 0:
            pedal = force / drive_force(car.speed)
        else:
            brake = min(
                0.95 * MASS * available_grip(car.speed), 5.5 * GRAVITY * MASS - road_load(car.speed)
            )
            pedal = force / max(brake, 1)
        return np.clip([steering, pedal], -1, 1).astype(np.float32)

    def save(self, path: Path, metadata: dict | None = None):
        if path.suffix.lower() != ".npz":
            raise ValueError("Racing teacher output must be an .npz plan")
        path.parent.mkdir(parents=True, exist_ok=True)
        config = asdict(self.config)
        if not self.config.speed_cap_mps:
            del config["speed_cap_mps"]  # Preserve the original uncapped plan schemas.
        payload = {
            "version": 3
            if self.config.speed_cap_mps
            else 2
            if self.config.visibility_distance
            else 1,
            "track_id": geometry_id(self.track),
            "config": config,
            "speed_cap_kmh": self.config.speed_cap_mps * 3.6 if self.config.speed_cap_mps else None,
            **(metadata or {}),
        }
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                offsets=self.offsets,
                speed_gains=self.speed_gains,
                metadata=json.dumps(payload, allow_nan=False),
            )
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, track: Track):
        try:
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(str(data["metadata"].item()))
                if metadata["version"] not in (1, 2, 3) or metadata["track_id"] != geometry_id(
                    track
                ):
                    raise ValueError("Racing teacher requires matching track metadata")
                config = RacingConfig(**metadata["config"])
                if bool(config.speed_cap_mps) != (metadata["version"] == 3) or (
                    config.speed_cap_mps
                    and metadata.get("speed_cap_kmh") != config.speed_cap_mps * 3.6
                ):
                    raise ValueError("Racing teacher cap requires matching version and metadata")
                return cls(track, data["offsets"], config, data["speed_gains"])
        except (KeyError, TypeError) as error:
            raise ValueError("Invalid racing teacher plan") from error


def optimize_teacher(
    output: Path,
    *,
    trials: int = 32,
    seed: int = 7,
    resume: Path | None = None,
    line_iterations: int = 500,
    visibility_distance: float | None = None,
) -> dict:
    """Repeated measured experiments. Accept only faster valid full laps.

    Resume the best plan to keep experimenting. trials=0 runs until interrupted;
    every accepted improvement and every trial report is saved immediately.
    """
    from flydriver.environment import DrivingEnv
    from flydriver.learning import rollout, write_report

    if trials < 0 or line_iterations < 1:
        raise ValueError("Trials must be nonnegative and line iterations positive")
    if output.suffix.lower() != ".npz":
        raise ValueError("Racing teacher output must be an .npz plan")
    rng = np.random.default_rng(seed)
    track = Track.shanghai()
    if resume is None:
        offsets, line_report = optimize_line(track, iterations=line_iterations)
        best = RacingTeacher(track, offsets)
    else:
        best = RacingTeacher.load(resume, track)
        line_report = {
            "resumed_from": str(resume),
            "sha256": hashlib.sha256(resume.read_bytes()).hexdigest(),
        }
    if visibility_distance is not None:
        maximum_lookahead = (
            1.0
            if not visibility_distance
            else min(1.0, (RAY_RANGE - 30 - visibility_distance) / terminal_speed())
        )
        best = RacingTeacher(
            track,
            best.offsets,
            replace(
                best.config,
                visibility_distance=visibility_distance,
                lookahead_seconds=min(best.config.lookahead_seconds, maximum_lookahead),
            ),
            best.speed_gains,
        )
    history, best_time = [], float("inf")
    report = {
        "track_id": geometry_id(track),
        "objective": "minimum_valid_lap_time",
        "seed": seed,
        "speed_cap_kmh": best.config.speed_cap_mps * 3.6 if best.config.speed_cap_mps else None,
        "line": line_report,
        "trials": history,
    }
    index = 0
    failed_candidate = None
    try:
        while trials == 0 or index < trials:
            if index == 0:
                candidate = best
            elif failed_candidate is not None and index % 3 == 2:
                failed, route, attempts = failed_candidate
                gains = failed.speed_gains.copy()
                gate = int((route % track.length) / track.length * 32)
                # Keep the faster settings elsewhere, but back off around the
                # corner that actually failed. Braking propagates upstream.
                for local in (gate - 1, gate, gate + 1):
                    gains[local % 32] = max(0.6, gains[local % 32] * 0.94)
                candidate = RacingTeacher(track, failed.offsets, failed.config, gains)
                failed_candidate = (candidate, route, attempts + 1) if attempts < 2 else None
            elif index < 5 and resume is None:
                grip, brake, lookahead = (
                    (0.90, 0.86, 0.36),
                    (0.95, 0.92, 0.32),
                    (0.98, 0.95, 0.30),
                    (0.98, 0.80, 0.40),
                )[index - 1]
                candidate = RacingTeacher(
                    track,
                    best.offsets,
                    replace(
                        best.config,
                        grip_fraction=grip,
                        brake_fraction=brake,
                        lookahead_seconds=lookahead,
                    ),
                )
            else:
                config = best.config
                gains = best.speed_gains.copy()
                offsets = best.offsets.copy()
                parameter = index % 5
                if parameter == 0:
                    config = replace(
                        config,
                        grip_fraction=float(
                            np.clip(config.grip_fraction + rng.choice([-1, 1]) * 0.035, 0.3, 0.98)
                        ),
                    )
                elif parameter == 1:
                    config = replace(
                        config,
                        brake_fraction=float(
                            np.clip(config.brake_fraction + rng.choice([-1, 1]) * 0.06, 0.25, 0.95)
                        ),
                    )
                elif parameter == 2:
                    maximum_lookahead = (
                        0.9
                        if not config.visibility_distance
                        else min(
                            0.9, (RAY_RANGE - 30 - config.visibility_distance) / terminal_speed()
                        )
                    )
                    config = replace(
                        config,
                        lookahead_seconds=float(
                            np.clip(
                                config.lookahead_seconds + rng.choice([-1, 1]) * 0.04,
                                0.3,
                                maximum_lookahead,
                            )
                        ),
                    )
                elif parameter == 3:
                    # Change a local entry/apex/exit line rather than remaining
                    # confined to one globally scaled centerline offset.
                    location = rng.uniform(0, track.length)
                    delta = (
                        track.distance[:-1] - location + track.length / 2
                    ) % track.length - track.length / 2
                    offsets += rng.choice([-1, 1]) * np.exp(-0.5 * (delta / 60) ** 2)
                    offsets = np.clip(
                        offsets, -track.half_widths[:, 0] + 2, track.half_widths[:, 1] - 2
                    )
                else:
                    # A local corner-speed probe affects ~170 m, smoothly periodic.
                    gate = int(rng.integers(32))
                    gains[gate] = np.clip(gains[gate] + rng.choice([-1, 1]) * 0.05, 0.6, 1.25)
                candidate = RacingTeacher(track, offsets, config, gains)
            env = DrivingEnv(track=track, max_seconds=240)
            try:
                result = rollout(
                    env, lambda obs, driver=candidate, world=env: driver.action(world.car), {}
                )
            finally:
                env.close()
            accepted = bool(result["lap_complete"] and result["lap_time_seconds"] < best_time)
            trial = {
                "trial": index,
                "config": asdict(candidate.config),
                "speed_gains": candidate.speed_gains.tolist(),
                "line_sha256": hashlib.sha256(candidate.offsets.tobytes()).hexdigest(),
                "accepted": accepted,
                **result,
            }
            history.append(trial)
            if accepted:
                best, best_time = candidate, result["lap_time_seconds"]
                best.save(output, {"accepted_lap_time_seconds": best_time, "seed": seed})
                failed_candidate = None
            elif result["termination_reason"] == "off_track" and failed_candidate is None:
                failed_candidate = (candidate, result["route_distance_reached_m"], 0)
            report["best_lap_time_seconds"] = best_time if np.isfinite(best_time) else None
            write_report(output.with_suffix(".json"), report)
            print(
                f"Teacher trial {index + 1}: {result['termination_reason']}, "
                f"lap={result['lap_time_seconds']}, accepted={accepted}",
                file=sys.stderr,
                flush=True,
            )
            index += 1
    except KeyboardInterrupt:
        report["interrupted"] = True
        write_report(output.with_suffix(".json"), report)
    if not np.isfinite(best_time):
        raise RuntimeError("No valid racing teacher found; previous/default model is unchanged")
    return report
