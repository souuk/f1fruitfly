"""Pygame manual-driving window: action on the left, actual telemetry on the right."""

from __future__ import annotations

import math
import os
from collections import deque
from pathlib import Path

import numpy as np
import pygame
from shapely import clip_by_rect

from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.manual_inputs import KeyboardAssist
from flydriver.telemetry import NeuralTelemetry
from flydriver.track import CHECKPOINT_COUNT, RAY_ANGLES
from flydriver.vehicle import (
    ACTION_HZ,
    CAR_LENGTH,
    CAR_WIDTH,
    GRAVITY,
    MAX_SPEED,
    REFERENCE_CAR,
    WHEELBASE,
    steering_limit,
)

GROUND = (255, 255, 255)
PANEL = (255, 255, 255)
ROAD = (202, 205, 208)
ROAD_EDGE = (119, 125, 130)
INK = (32, 32, 32)
MUTED = (104, 104, 104)
RULE = (215, 215, 215)
BLUE = (0, 111, 166)
BLOSSOM = (218, 103, 150)
SENSOR_LINE = (90, 143, 173)
WARNING = (145, 95, 16)
RED = (184, 55, 69)
MIN_SIZE = (1000, 700)


def load_font(size: int, *, bold: bool = False) -> pygame.font.Font:
    # The portfolio uses Segoe UI Variable with Segoe UI as its Windows fallback.
    # Choose explicit regular/semibold faces: SysFont("Segoe UI") can pick Light.
    font_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    face = font_dir / ("seguisb.ttf" if bold else "segoeui.ttf")
    if face.is_file():
        return pygame.font.Font(str(face), size)
    return pygame.font.SysFont("DejaVu Sans,Liberation Sans,Arial", size, bold=bold)


def format_time(seconds: float | None) -> str:
    if seconds is None:
        return "--:--.---"
    milliseconds = max(0, round(seconds * 1000))
    minutes, rest = divmod(milliseconds, 60_000)
    return f"{minutes:02d}:{rest // 1000:02d}.{rest % 1000:03d}"


class Controls:
    def __init__(self, *, raw_inputs=False):
        self.raw_inputs = raw_inputs
        self.assist = KeyboardAssist()
        self.held: set[int] = set()
        self.paused = False
        self.sensors = True
        self.quit = False
        self.reset = False

    def handle(self, event) -> None:
        if event.type == pygame.QUIT:
            self.quit = True
        elif event.type == pygame.WINDOWFOCUSLOST:
            self.held.clear()
            self.assist.clear()
            self.paused = True
        elif event.type == pygame.KEYUP:
            self.held.discard(event.key)
        elif event.type == pygame.KEYDOWN:
            self.held.add(event.key)
            if getattr(event, "repeat", False):
                return
            if event.key == pygame.K_ESCAPE:
                self.quit = True
            elif event.key == pygame.K_p:
                self.paused = not self.paused
                self.assist.clear()
            elif event.key == pygame.K_v:
                self.sensors = not self.sensors
            elif event.key == pygame.K_r:
                self.reset = True
                self.held.clear()
                self.assist.clear()

    def action(self) -> np.ndarray:
        left = bool(self.held & {pygame.K_a, pygame.K_LEFT})
        right = bool(self.held & {pygame.K_d, pygame.K_RIGHT})
        brake = bool(self.held & {pygame.K_s, pygame.K_DOWN, pygame.K_SPACE})
        throttle = bool(self.held & {pygame.K_w, pygame.K_UP})
        steering = int(left) - int(right)
        if self.raw_inputs:
            return np.array([steering, -1 if brake else int(throttle)], dtype=np.float32)
        return np.array(self.assist.sample(steering, throttle, brake), dtype=np.float32)


class RaceView:
    def __init__(self, width: int = 1440, height: int = 900, *, headless: bool = False):
        if width < MIN_SIZE[0] or height < MIN_SIZE[1]:
            raise ValueError(f"Window must be at least {MIN_SIZE[0]} x {MIN_SIZE[1]}")
        self.headless = headless
        pygame.font.init()
        if not headless:
            pygame.display.init()
            pygame.display.set_caption("F1 Fruit Fly — Shanghai manual drive")
        self.fonts: dict = {}
        self.history = deque(maxlen=360)
        graph = load_graph()
        self.graph_id = graph.graph_id
        self.neuron_ids = graph.neuron_ids.copy()
        self.neural_activity = np.zeros(graph.node_count, dtype=np.float32)
        self.neural_history = deque(maxlen=120)
        self.neural_mode = "manual"
        self.neural_updates = 0
        self.neural_reward = self.neural_loss = 0.0
        self.last_neural_key = None
        self.last_tick = -1
        self.resize(width, height)

    def resize(self, width: int, height: int) -> None:
        self.width, self.height = max(width, MIN_SIZE[0]), max(height, MIN_SIZE[1])
        self.scale = self.height / 900
        self.sidebar = max(360, round(self.width / 3))
        self.stage = self.width - self.sidebar
        self.surface = (
            pygame.Surface((self.width, self.height))
            if self.headless
            else pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)
        )

    def text(self, message, x, y, size=18, color=INK, *, bold=False):
        key = max(12, round(size * self.scale)), bold
        if key not in self.fonts:
            self.fonts[key] = load_font(key[0], bold=bold)
        self.surface.blit(self.fonts[key].render(str(message), True, color), (round(x), round(y)))

    def _scene(self, env, rect, *, overview=False, sensors=True):
        track, car = env.track, env.car
        old_clip = self.surface.get_clip()
        self.surface.set_clip(rect)
        pygame.draw.rect(self.surface, GROUND, rect)
        if overview:
            extent = np.ptp(track.center, axis=0) + track.width * 2
            zoom = min((rect.width - 80) / extent[0], (rect.height - 32) / extent[1])
            origin = (track.center.min(axis=0) + track.center.max(axis=0)) / 2
        else:
            span = 145 + car.speed * 1.5
            zoom = min(rect.width / span, rect.height / (span * 0.60))
            origin = car.position + np.array([math.cos(car.heading), math.sin(car.heading)]) * 28

        def screen(points):
            return (np.asarray(points) - origin) * [zoom, -zoom] + np.array(rect.center)

        # Pygame scan-converts the full polygon even when most of it is outside its clip.
        # Clip fill geometry in world space first; retain original edges for road markings.
        half_extent = np.array([rect.width, rect.height]) / (2 * zoom)
        lower, upper = origin - half_extent, origin + half_extent
        visible = track.road if overview else clip_by_rect(track.road, *lower, *upper)
        polygons = [visible] if visible.geom_type == "Polygon" else getattr(visible, "geoms", [])
        for polygon in polygons:
            if polygon.geom_type != "Polygon":
                continue
            for index, ring in enumerate((polygon.exterior, *polygon.interiors)):
                pygame.draw.polygon(
                    self.surface, ROAD if index == 0 else GROUND, screen(np.asarray(ring.coords))
                )
        for ring in track.rings:
            pygame.draw.lines(
                self.surface, ROAD_EDGE, True, screen(ring), max(1, round(0.6 * zoom))
            )
        # Distance-spaced center markings and course arrows convey the driving direction.
        if not overview:
            distances = np.arange(0, track.length, 18.0)
            points, headings = track.sample(distances)
            for p, h in zip(points, headings, strict=True):
                projected = screen(p)
                if rect.collidepoint(projected):
                    endpoint = p + np.array([math.cos(h), math.sin(h)]) * 5
                    pygame.draw.line(self.surface, PANEL, projected, screen(endpoint), 1)
        start, heading = track.sample(0.0)
        forward = np.array([math.cos(heading), math.sin(heading)])
        left = np.array([-forward[1], forward[0]])
        for index in range(10):
            p = start + left * (index / 10 - 0.5) * track.width
            points = [
                p,
                p + left * track.width / 10,
                p + left * track.width / 10 + forward * 2,
                p + forward * 2,
            ]
            pygame.draw.polygon(self.surface, INK if index % 2 else PANEL, screen(points))
        if overview:
            for index, distance in enumerate((track.length / 3, 2 * track.length / 3), 1):
                point = screen(track.sample(distance)[0])
                pygame.draw.circle(self.surface, RULE, point, max(7, round(9 * self.scale)))
                self.text(f"S{index}", point[0] + 12, point[1] - 9, 13, MUTED)
            point = screen(car.position)
            pygame.draw.circle(self.surface, INK, point, 7)
            pygame.draw.circle(self.surface, BLOSSOM, point, 5)
            point = screen(start)
            self.text("START / FINISH", point[0] + 10, point[1] + 6, 12, MUTED)
        else:
            if sensors:
                for angle, distance in zip(RAY_ANGLES, env.rays, strict=True):
                    end = (
                        car.position
                        + np.array([math.cos(car.heading + angle), math.sin(car.heading + angle)])
                        * distance
                    )
                    pygame.draw.line(
                        self.surface, SENSOR_LINE, screen(car.position), screen(end), 1
                    )
                    pygame.draw.circle(self.surface, BLUE, screen(end), 3)
            # Authored top-down car geometry, scaled in the same meters as collision checks.
            forward = np.array([math.cos(car.heading), math.sin(car.heading)])
            left = np.array([-forward[1], forward[0]])

            def body(points, color):
                world = (
                    car.position
                    + np.asarray(points)[:, :1] * forward
                    + np.asarray(points)[:, 1:] * left
                )
                pygame.draw.polygon(self.surface, color, screen(world))

            for axle in (-WHEELBASE / 2, WHEELBASE / 2):
                for side in (-CAR_WIDTH / 2 + 0.2, CAR_WIDTH / 2 - 0.2):
                    body(
                        [
                            (axle - 0.36, side - 0.2),
                            (axle + 0.36, side - 0.2),
                            (axle + 0.36, side + 0.2),
                            (axle - 0.36, side + 0.2),
                        ],
                        INK,
                    )
            body(
                [
                    (-CAR_LENGTH / 2 + 0.1, -0.5),
                    (0.8, -0.5),
                    (CAR_LENGTH / 2 - 0.1, -0.2),
                    (CAR_LENGTH / 2 - 0.1, 0.2),
                    (0.8, 0.5),
                    (-CAR_LENGTH / 2 + 0.1, 0.5),
                ],
                BLOSSOM,
            )
            body([(2.35, -1), (2.6, -1), (2.6, 1), (2.35, 1)], INK)
            body([(-2.65, -0.9), (-2.4, -0.9), (-2.4, 0.9), (-2.65, 0.9)], PANEL)
            pygame.draw.circle(self.surface, INK, screen(car.position), max(2, round(zoom * 0.3)))
        self.surface.set_clip(old_clip)

    def _update_neurons(self, env, neural):
        if neural is not None and (
            neural.graph_id != self.graph_id or neural.activity.shape != self.neural_activity.shape
        ):
            raise ValueError("Neural telemetry must match the viewer's graph and neuron order")
        mode = neural.mode if neural is not None else "manual"
        if mode != self.neural_mode or env.ticks < self.last_tick:
            self.neural_history.clear()
            self.last_neural_key = None
        self.neural_mode = mode
        self.neural_activity = (
            neural.activity
            if neural is not None
            else np.zeros(len(self.neuron_ids), dtype=np.float32)
        )
        self.neural_updates = neural.updates if neural is not None else 0
        self.neural_reward = neural.reward if neural is not None else 0.0
        self.neural_loss = neural.loss if neural is not None else 0.0
        key = env.ticks, mode, self.neural_updates
        if key != self.last_neural_key:
            self.neural_history.append(self.neural_activity.copy())
            self.last_neural_key = key

    def _neurons(self, x, right):
        scale, width = self.scale, right - x
        self.text("Fly neural activity", x, 679 * scale, 19)
        count = len(self.neuron_ids)
        subtitle = f"{self.neural_mode.upper()}  /  {count} neurons"
        if self.neural_mode == "manual":
            subtitle += "  /  inactive"
        grid_size = min(144 * scale, width * 0.42)
        columns = math.ceil(math.sqrt(count))
        cell = grid_size / columns
        top = 731 * scale
        mouse = pygame.mouse.get_pos() if not self.headless else (-1, -1)
        for index, value in enumerate(self.neural_activity):
            rect = pygame.Rect(
                x + index % columns * cell, top + index // columns * cell, cell, cell
            )
            neutral = np.array([238, 238, 238])
            accent = np.array(BLUE if value >= 0 else BLOSSOM)
            color = np.rint(neutral + (accent - neutral) * abs(float(value))).astype(int)
            pygame.draw.rect(self.surface, tuple(color), rect.inflate(-1, -1))
            if rect.collidepoint(mouse):
                subtitle = f"Neuron {self.neuron_ids[index]}  /  {value:+.3f}"
        self.text(subtitle, x, 709 * scale, 13, MUTED)
        chart_x = x + columns * cell + 20 * scale
        chart = pygame.Rect(chart_x, top, right - chart_x, 75 * scale)
        for y in (chart.top, chart.centery, chart.bottom):
            pygame.draw.line(self.surface, RULE, (chart.left, y), (chart.right, y))
        history = np.asarray(self.neural_history)
        if len(history) > 1:
            horizontal = np.linspace(chart.left, chart.right, len(history))
            if self.neural_mode == "manual":
                pygame.draw.line(self.surface, BLUE, chart.midleft, chart.midright, 2)
            else:
                # Every neuron has a trace; the grid retains individual values at high density.
                for index in range(count):
                    points = np.column_stack(
                        (horizontal, chart.centery - history[:, index] * chart.height / 2)
                    )
                    color = BLUE if self.neural_activity[index] >= 0 else BLOSSOM
                    pygame.draw.lines(self.surface, color, False, points, 1)
        self.text("+1", chart.right - 20 * scale, chart.top, 12, MUTED)
        self.text("−1", chart.right - 20 * scale, chart.bottom - 16 * scale, 12, MUTED)
        mean = float(np.mean(self.neural_activity))
        peak = float(np.max(np.abs(self.neural_activity)))
        self.text(f"Mean  {mean:+.3f}", chart_x, 822 * scale, 13, MUTED)
        self.text(f"Peak   {peak:.3f}", chart_x, 846 * scale, 13, MUTED)
        footer = (
            f"Updates {self.neural_updates}   "
            f"Reward {self.neural_reward:+.3f}   Loss {self.neural_loss:.3f}"
        )
        self.text(footer, x, 880 * scale, 12, MUTED)

    def draw(
        self,
        env: DrivingEnv,
        *,
        paused=False,
        sensors=True,
        best_time=None,
        neural: NeuralTelemetry | None = None,
    ):
        self._update_neurons(env, neural)
        if env.ticks < self.last_tick:
            self.history.clear()
        if env.ticks != self.last_tick:
            self.history.append(
                (env.car.speed * 3.6, env.car.steering / steering_limit(env.car.speed))
            )
            self.last_tick = env.ticks
        self.surface.fill(PANEL)
        scale = self.scale
        stage = self.stage
        self.text("Racetrack scene", 28, 22 * scale, 32, bold=True)
        subtitle = f"{REFERENCE_CAR} reference  /  {self.neural_mode} driving"
        subtitle_color = MUTED
        if env.done:
            subtitle = (
                "Valid lap — R to restart"
                if env.tracker.complete
                else f"{env.tracker.reason.replace('_', ' ').capitalize()} — R to reset"
            )
            subtitle_color = BLUE if env.tracker.complete else RED
        self.text(subtitle, 30, 65 * scale, 15, subtitle_color)
        split = round(self.height * 0.69)
        self._scene(
            env,
            pygame.Rect(0, round(100 * scale), stage, split - round(156 * scale)),
            sensors=sensors,
        )
        self.text("Follow camera", 24, 114 * scale, 16, INK)
        self.text("WASD / arrows  drive     SPACE  brake", 24, split - 48 * scale, 13)
        self.text(
            "R  reset    V  sensors    P  pause    ESC  quit", 24, split - 24 * scale, 13, MUTED
        )
        pygame.draw.line(self.surface, RULE, (0, split), (stage, split))
        self._scene(
            env,
            pygame.Rect(
                0, split + round(34 * scale), stage, self.height - split - round(90 * scale)
            ),
            overview=True,
            sensors=False,
        )
        self.text("Circuit map", 24, split + 9 * scale, 16)
        remaining = env.track.length * (1 - env.tracker.progress)
        self.text(
            f"{env.track.length / 1000:.3f} km total   /   {remaining / 1000:.3f} km remaining",
            24,
            self.height - 48 * scale,
            14,
        )
        self.text(
            f"{env.tracker.progress * 100:.1f}% complete   /   "
            f"{env.tracker.passed} / {CHECKPOINT_COUNT} checkpoints   /   "
            f"{env.track.width:g} m road",
            24,
            self.height - 25 * scale,
            13,
            MUTED,
        )
        pygame.draw.line(self.surface, RULE, (stage, 0), (stage, self.height))

        x, right = stage + 28, self.width - 28
        width = right - x
        self.text("F1 Fruitfly Shanghai", x, 26 * scale, 25, bold=True)
        if paused:
            status, color = "PAUSED  /  P to resume", WARNING
        elif env.done:
            status = (
                "LAP COMPLETE  /  R to restart"
                if env.tracker.complete
                else "ATTEMPT ENDED  /  R to reset"
            )
            color = BLUE if env.tracker.complete else RED
        else:
            status = "LAP RUNNING" if env.tracker.started else "READY  /  cross the start line"
            color = BLUE
        self.text(status, x, 64 * scale, 13, color)
        self.text("Speed", x, 94 * scale, 13, MUTED)
        self.text(f"{env.car.speed * 3.6:03.0f}", x - 3, 106 * scale, 74, bold=True)
        self.text("km/h", x + 155 * scale, 158 * scale, 18, MUTED)
        self.text("CURRENT LAP", x, 207 * scale, 13, MUTED)
        self.text(format_time(env.tracker.elapsed(env.simulation_time)), x, 229 * scale, 27)
        self.text("BEST LAP", x + width * 0.56, 207 * scale, 13, MUTED)
        self.text(format_time(best_time), x + width * 0.56, 229 * scale, 27)
        self.text("Steering", x, 285 * scale, 16)
        self.text(
            f"{math.degrees(env.car.steering):+.1f}°", right - 65 * scale, 285 * scale, 15, BLUE
        )
        self.text("Acceleration", x, 339 * scale, 16)
        self.text(
            f"{env.car.acceleration / GRAVITY:+.2f} g", right - 70 * scale, 339 * scale, 15, BLUE
        )
        for y, value, color in (
            (315, np.clip(env.car.steering / steering_limit(env.car.speed), -1, 1), BLUE),
            (369, env.action[1], BLUE if env.action[1] >= 0 else RED),
        ):
            center = x + width / 2
            pygame.draw.line(self.surface, RULE, (x, y * scale), (right, y * scale), 5)
            pygame.draw.line(
                self.surface, color, (center, y * scale), (center + value * width / 2, y * scale), 5
            )
            pygame.draw.line(
                self.surface, MUTED, (center, (y - 5) * scale), (center, (y + 5) * scale)
            )
        self.text("Throttle / brake command", x, 380 * scale, 12, MUTED)
        self.text("Speed graph", x, 412 * scale, 18)
        chart = pygame.Rect(x, 446 * scale, width, 65 * scale)
        pygame.draw.line(self.surface, RULE, chart.bottomleft, chart.bottomright)
        if len(self.history) > 1:
            speeds = np.array(self.history)[:, 0]
            points = np.column_stack(
                (
                    np.linspace(chart.left, chart.right, len(speeds)),
                    chart.bottom - np.clip(speeds / (MAX_SPEED * 3.6), 0, 1) * chart.height,
                )
            )
            pygame.draw.lines(self.surface, BLUE, False, points, 2)
        self.text("0", chart.left, chart.bottom + 4, 12, MUTED)
        self.text(
            f"{MAX_SPEED * 3.6:.0f} km/h",
            chart.right - 69 * scale,
            chart.top - 18 * scale,
            12,
            MUTED,
        )
        self.text("Road clearance", x, 543 * scale, 18)
        bar_width = width / 9
        for index, distance in enumerate(env.rays):
            height = max(2, min(distance / 180, 1) * 50 * scale)
            pygame.draw.rect(
                self.surface,
                BLUE if distance > 10 else WARNING,
                (x + index * bar_width + 3, 626 * scale - height, bar_width - 7, height),
            )
        for label, at in (("R 90°", x), ("FRONT", x + width * 0.43), ("L 90°", right - 42 * scale)):
            self.text(label, at, 635 * scale, 12, MUTED)
        pygame.draw.line(self.surface, RULE, (x, 664 * scale), (right, 664 * scale))
        self._neurons(x, right)

    def pixels(self) -> np.ndarray:
        return np.transpose(pygame.surfarray.array3d(self.surface), (1, 0, 2)).copy()

    def present(self):
        if not self.headless:
            pygame.display.flip()

    def close(self):
        if not self.headless:
            pygame.display.quit()


def run_manual(
    *,
    width=1440,
    height=900,
    headless=False,
    frames=None,
    screenshot: Path | None = None,
    raw_inputs=False,
):
    if frames is not None and frames < 1:
        raise ValueError("Frame limit must be positive")
    if headless and frames is None:
        raise ValueError("Headless play requires --frames to bound the run")
    env = DrivingEnv()
    env.reset()
    view = RaceView(width, height, headless=headless)
    controls = Controls(raw_inputs=raw_inputs)
    clock = pygame.time.Clock()
    accumulator, rendered, best = 0.0, 0, None
    try:
        while not controls.quit and (frames is None or rendered < frames):
            elapsed = 1 / 60 if headless else min(clock.tick(60) / 1000, 0.1)
            if not headless:
                for event in pygame.event.get():
                    controls.handle(event)
                    if event.type == pygame.VIDEORESIZE:
                        view.resize(event.w, event.h)
            if controls.reset:
                env.reset()
                controls.reset, controls.paused = False, False
                accumulator = 0
            if not controls.paused and not env.done:
                accumulator += elapsed
                while accumulator >= 1 / ACTION_HZ and not env.done:
                    env.step(controls.action())
                    accumulator -= 1 / ACTION_HZ
                if env.tracker.complete:
                    best = (
                        min(best, env.tracker.lap_time)
                        if best is not None
                        else env.tracker.lap_time
                    )
            else:
                accumulator = 0
            view.draw(env, paused=controls.paused, sensors=controls.sensors, best_time=best)
            view.present()
            rendered += 1
        if screenshot is not None:
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(view.surface, screenshot)
    finally:
        view.close()
        env.close()
