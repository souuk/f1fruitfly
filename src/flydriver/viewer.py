"""Pygame manual-driving window: action on the left, actual telemetry on the right."""

from __future__ import annotations

import math
import os
from collections import deque
from pathlib import Path

import numpy as np
import pygame
from shapely import clip_by_rect

from flydriver.brain_view import BrainView
from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.manual_inputs import KeyboardAssist
from flydriver.palette import (
    BLOSSOM,
    BLUE,
    GROUND,
    INK,
    MUTED,
    PANEL,
    RED,
    ROAD,
    ROAD_EDGE,
    RULE,
    SENSOR_LINE,
    TRACE_COLORS,
    TRACE_TEXT_COLORS,
    WARNING,
)
from flydriver.telemetry import NeuralTelemetry
from flydriver.track import CHECKPOINT_COUNT, RAY_ANGLES, Track
from flydriver.vehicle import (
    ACTION_HZ,
    CAR_LENGTH,
    CAR_WIDTH,
    GRAVITY,
    MAX_SPEED,
    WHEELBASE,
    steering_limit,
)

MIN_SIZE = (1000, 700)


def signal_text(value):
    return f"{float(value):.3g}"


def circuit_rotation(track):
    """F1's Shanghai map has the long T13 -> T14 straight horizontal, heading left.

    This is a camera transform only. Source geometry, sensors, checkpoints and saved
    track identities continue using their original coordinate system.
    """
    begin, end = track.sample(np.array([4000, 4600]) / 5451 * track.length)[0]
    direction = end - begin
    angle = math.pi - math.atan2(direction[1], direction[0])
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, -sine], [sine, cosine]])


def signal_limits(values, *, symmetric=False):
    finite = np.asarray(values)[np.isfinite(values)]
    if not finite.size or not np.any(finite):
        return (-1.0, 1.0) if symmetric else (0.0, 1.0)
    low, high = float(finite.min()), float(finite.max())
    if symmetric:
        bound = max(abs(low), abs(high)) * 1.1
        return -bound, bound
    pad = max((high - low) * 0.1, abs(high) * 0.01, 1e-6)
    return low - pad, high + pad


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
        self.graph_edges = len(graph.pre)
        self.neuron_ids = graph.neuron_ids.copy()
        self.brain = BrainView(graph)
        self.neural_activity = np.zeros(graph.node_count, dtype=np.float32)
        self.neural_delta = np.zeros(graph.node_count, dtype=np.float32)
        self.neural_contributions = self.neural_sensory = self.neural_messages = None
        self.neural_baseline = None
        self.neural_grid = pygame.Rect(0, 0, 0, 0)
        self.neural_history = deque(maxlen=360)
        self.round_history = deque(maxlen=360)
        self.neural_rounds = None
        self.neural_readout = None
        self.trace_indices = None
        self.neural_mode = "manual"
        self.neural_updates = 0
        self.neural_reward = self.neural_loss = 0.0
        self.last_neural_key = None
        self.last_tick = -1
        self.scene_track = None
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

    def fitted_text(self, message, x, y, width, size=12, color=INK):
        """Fit labels to their pane, retaining a readable 12 px minimum."""
        key = max(12, round(size * self.scale)), False
        if key not in self.fonts:
            self.fonts[key] = load_font(key[0])
        font = self.fonts[key]
        text = str(message)
        if font.size(text)[0] > width:
            while text and font.size(text + "…")[0] > width:
                text = text[:-1]
            text += "…"
        self.surface.blit(font.render(text, True, color), (round(x), round(y)))

    def handle(self, event):
        self.brain.handle(event)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.neural_grid.collidepoint(event.pos):
                columns = math.ceil(math.sqrt(len(self.neuron_ids)))
                cell = self.neural_grid.width / columns
                index = int((event.pos[1] - self.neural_grid.top) / cell) * columns + int(
                    (event.pos[0] - self.neural_grid.left) / cell
                )
                if index < len(self.neuron_ids):
                    self.brain.selected = index

    def _scene(self, env, rect, *, overview=False, sensors=True):
        track, car = env.track, env.car
        if self.scene_track is not track:
            self.scene_track = track
            self.scene_rotation = circuit_rotation(track)
        rotation = self.scene_rotation
        old_clip = self.surface.get_clip()
        self.surface.set_clip(rect)
        pygame.draw.rect(self.surface, GROUND, rect)
        if overview:
            rotated_center = track.center @ rotation.T
            extent = np.ptp(rotated_center, axis=0) + track.width * 2
            zoom = min((rect.width - 36) / extent[0], (rect.height - 24) / extent[1])
            origin = (rotated_center.min(axis=0) + rotated_center.max(axis=0)) / 2 @ rotation
        else:
            span = 145 + car.speed * 1.5
            zoom = min(rect.width / span, rect.height / (span * 0.60))
            origin = car.position + np.array([math.cos(car.heading), math.sin(car.heading)]) * 28

        def screen(points):
            return (np.asarray(points) - origin) @ rotation.T * [zoom, -zoom] + rect.center

        # Pygame scan-converts the full polygon even when most of it is outside its clip.
        # Clip fill geometry in world space first; retain original edges for road markings.
        half_extent = np.abs(rotation).T @ (np.array([rect.width, rect.height]) / (2 * zoom))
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
            projected = screen(points)
            # Match Rect.collidepoint's integer conversion, including negative coordinates.
            pixels = np.trunc(projected)
            visible = (
                (pixels[:, 0] >= rect.left)
                & (pixels[:, 0] < rect.right)
                & (pixels[:, 1] >= rect.top)
                & (pixels[:, 1] < rect.bottom)
            )
            for p, h, start_pixel in zip(
                points[visible], headings[visible], projected[visible], strict=True
            ):
                endpoint = p + np.array([math.cos(h), math.sin(h)]) * 5
                pygame.draw.line(self.surface, PANEL, start_pixel, screen(endpoint), 1)
        start, heading = track.sample(0.0)
        forward = np.array([math.cos(heading), math.sin(heading)])
        left = np.array([-forward[1], forward[0]])
        right_width, left_width = track.width_at(0)
        start_width = right_width + left_width
        for index in range(10):
            p = start + left * (index / 10 * start_width - right_width)
            points = [
                p,
                p + left * start_width / 10,
                p + left * start_width / 10 + forward * 2,
                p + forward * 2,
            ]
            pygame.draw.polygon(self.surface, INK if index % 2 else PANEL, screen(points))
        if overview:
            for index, distance in enumerate((track.length / 3, 2 * track.length / 3), 1):
                point = screen(track.sample(distance)[0])
                pygame.draw.circle(self.surface, RULE, point, max(7, round(9 * self.scale)))
                self.text(f"S{index}", point[0] + 8, point[1] - 9, 12, MUTED)
            point = screen(car.position)
            pygame.draw.circle(self.surface, INK, point, 7)
            pygame.draw.circle(self.surface, BLOSSOM, point, 5)
            point = screen(start)
            self.text("S / F", point[0] + 8, point[1] + 6, 12, MUTED)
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

    def _update_neurons(self, env, neural, *, teacher=False):
        if neural is not None and (
            neural.graph_id != self.graph_id
            or neural.activity.shape != self.neural_activity.shape
            or (neural.edge_messages is not None and len(neural.edge_messages) != self.graph_edges)
        ):
            raise ValueError("Neural telemetry must match the viewer's graph and neuron order")
        mode = "teacher" if teacher else (neural.mode if neural is not None else "manual")
        reset = mode != self.neural_mode or (
            self.last_neural_key is not None and env.ticks < self.last_neural_key[0]
        )
        if reset:
            self.neural_history.clear()
            self.round_history.clear()
            self.trace_indices = None
            self.last_neural_key = None
        self.neural_mode = mode
        previous = self.neural_activity
        self.neural_activity = (
            neural.activity
            if neural is not None
            else np.zeros(len(self.neuron_ids), dtype=np.float32)
        )
        self.neural_updates = neural.updates if neural is not None else 0
        self.neural_reward = neural.reward if neural is not None else 0.0
        self.neural_loss = neural.loss if neural is not None else 0.0
        self.neural_rounds = (
            neural.round_activity if neural is not None else np.zeros((3, len(self.neuron_ids)))
        )
        self.neural_readout = neural.readout if neural is not None else np.zeros(2)
        self.neural_contributions = neural.readout_contributions if neural is not None else None
        self.neural_baseline = neural.readout_baseline if neural is not None else None
        self.neural_sensory = neural.sensory_drive if neural is not None else None
        self.neural_messages = neural.edge_messages if neural is not None else None
        if teacher:
            self.neural_rounds = self.neural_readout = None
        key = env.ticks, mode, self.neural_updates
        if key != self.last_neural_key:
            self.neural_delta = (
                np.zeros_like(previous) if reset else self.neural_activity - previous
            )
            self.neural_history.append(self.neural_activity.copy())
            self.round_history.append(
                np.sqrt(np.mean(self.neural_rounds**2, axis=1))
                if self.neural_rounds is not None
                else np.full(3, np.nan)
            )
            self.last_neural_key = key
        if (
            self.trace_indices is None
            and len(self.neural_history) >= 15
            and mode not in ("manual", "teacher")
        ):
            variance = np.var(np.asarray(self.neural_history), axis=0)
            self.trace_indices = np.sort(np.argsort(variance, kind="stable")[-6:])

    def _signal_chart(self, rect, series, colors, *, limits=None):
        values = np.asarray(series)
        if values.ndim == 1:
            values = values[:, None]
        low, high = limits or signal_limits(values)
        old_clip = self.surface.get_clip()
        self.surface.set_clip(rect)
        for y in (rect.top, rect.centery, rect.bottom - 1):
            pygame.draw.line(self.surface, RULE, (rect.left, y), (rect.right, y))
        if len(values) > 1:
            horizontal = np.linspace(rect.left, rect.right - 1, len(values))
            for channel in range(values.shape[1]):
                valid = np.isfinite(values[:, channel])
                if not valid.all():
                    # Optional traces start at the first genuinely supplied sample.
                    first = np.flatnonzero(valid)
                    if not len(first) or not valid[first[0] :].all():
                        continue
                    start = first[0]
                else:
                    start = 0
                if len(values) - start < 2:
                    continue
                vertical = (
                    rect.bottom
                    - 1
                    - (values[start:, channel] - low) / (high - low) * (rect.height - 1)
                )
                points = np.column_stack((horizontal[start:], vertical))
                pygame.draw.lines(self.surface, colors[channel % len(colors)], False, points, 1)
        self.surface.set_clip(old_clip)
        return low, high

    def _neurons(self, x, right):
        scale, width = self.scale, right - x
        count = len(self.neuron_ids)
        self.text("Fly neural activity", x, 365 * scale, 21, bold=True)
        modes = {
            "manual": "MANUAL / inactive",
            "probe": "PROBE / untrained / outputs not applied",
            "policy": "POLICY",
            "teacher": "TEACHER DRIVING / fly inactive",
            "training": "TRAINING",
        }
        self.text(modes[self.neural_mode], x, 397 * scale, 12, MUTED)
        self.text(
            f"{count} neurons   {self.graph_edges:,} links   {len(RAY_ANGLES) + 3} inputs",
            x,
            418 * scale,
            12,
            MUTED,
        )
        self.text("6 neuron traces / auto scale", x, 444 * scale, 15)
        history = np.asarray(self.neural_history)
        indices = self.trace_indices
        if indices is None:
            indices = np.sort(np.argsort(np.abs(self.neural_activity), kind="stable")[-6:])
        series = history[:, indices]
        chart = pygame.Rect(x + 62 * scale, 471 * scale, width - 62 * scale, 96 * scale)
        limits = (-1.0, 1.0) if self.neural_mode in ("manual", "teacher") else signal_limits(series)
        low, high = self._signal_chart(chart, series, TRACE_COLORS, limits=limits)
        self.text(signal_text(high), x, chart.top - 3 * scale, 12, MUTED)
        self.text(signal_text(low), x, chart.bottom - 14 * scale, 12, MUTED)
        for slot, index in enumerate(indices):
            label = f"N{index + 1:03d} {signal_text(self.neural_activity[index])}"
            self.text(
                label,
                x + slot % 3 * width / 3,
                (574 + slot // 3 * 20) * scale,
                12,
                TRACE_TEXT_COLORS[slot],
            )
        self.text("Propagation RMS / 3 rounds", x, 623 * scale, 14)
        rounds = np.asarray(self.round_history)
        rect = pygame.Rect(x + 62 * scale, 648 * scale, width - 62 * scale, 43 * scale)
        finite = rounds[np.isfinite(rounds)]
        upper = max(float(finite.max()) * 1.1, 1e-6) if finite.size and finite.max() > 0 else 1.0
        self._signal_chart(rect, rounds, TRACE_COLORS, limits=(0, upper))
        self.text(signal_text(upper), x, rect.top - 3 * scale, 12, MUTED)
        self.text("0", x, rect.bottom - 14 * scale, 12, MUTED)
        if self.neural_rounds is None:
            self.text("Not supplied", rect.left + 8, rect.top + 12 * scale, 12, MUTED)
        else:
            for index in range(3):
                self.text(
                    f"R{index + 1}",
                    right - (72 - index * 24) * scale,
                    624 * scale,
                    12,
                    TRACE_TEXT_COLORS[index],
                )
        _, bound = signal_limits(self.neural_activity, symmetric=True)
        grid_size = min(144 * scale, width * 0.34)
        columns = math.ceil(math.sqrt(count))
        cell = grid_size / columns
        top = 733 * scale
        self.neural_grid = pygame.Rect(x, top, grid_size, grid_size)
        subtitle = f"All {count} / map scale ±{signal_text(bound)}"
        mouse = pygame.mouse.get_pos() if not self.headless else (-1, -1)
        neutral = np.array([238, 238, 238])
        accents = np.where((self.neural_activity >= 0)[:, None], BLUE, BLOSSOM)
        amplitudes = np.minimum(np.abs(self.neural_activity.astype(float)) / bound, 1)
        colors = np.rint(neutral + (accents - neutral) * amplitudes[:, None]).astype(int)
        for index, (value, color) in enumerate(zip(self.neural_activity, colors, strict=True)):
            rect = pygame.Rect(
                x + index % columns * cell, top + index // columns * cell, cell, cell
            )
            pygame.draw.rect(self.surface, tuple(color), rect.inflate(-1, -1))
            if rect.collidepoint(mouse):
                subtitle = f"N{index + 1:03d} / {self.neuron_ids[index]} / {signal_text(value)}"
        self.text(subtitle, x, 708 * scale, 12, MUTED)
        stat_x = x + columns * cell + 18 * scale
        rms = float(np.sqrt(np.mean(self.neural_activity**2)))
        peak = float(np.max(np.abs(self.neural_activity)))
        rows = [
            f"Mean  {signal_text(np.mean(self.neural_activity))}",
            f"RMS   {signal_text(rms)}",
            f"Peak   {signal_text(peak)}",
        ]
        if self.neural_readout is None:
            rows += ["Readout not supplied", ""]
        else:
            rows += [
                f"Steer  {signal_text(self.neural_readout[0])}",
                f"Pedal  {signal_text(self.neural_readout[1])}",
            ]
        rows += [
            f"Updates {self.neural_updates}",
            f"Reward {signal_text(self.neural_reward)}",
            f"Loss     {signal_text(self.neural_loss)}",
        ]
        for index, row in enumerate(rows):
            self.fitted_text(
                row, stat_x, (728 + index * 21.5) * scale, x + width * 0.72 - stat_x - 6, 12, MUTED
            )
        diagnostic_x = x + width * 0.72
        diagnostics = [
            "Active |a| > .05",
            f"{np.count_nonzero(np.abs(self.neural_activity) > 0.05)} / {count}",
            "Δ RMS / step",
            signal_text(np.sqrt(np.mean(self.neural_delta**2))),
            "At |a| > .95",
            f"{np.count_nonzero(np.abs(self.neural_activity) > 0.95)} / {count}",
            "Bias S / P",
            "not supplied"
            if self.neural_baseline is None
            else (f"{self.neural_baseline[0]:+.2f} / {self.neural_baseline[1]:+.2f}"),
        ]
        for index, row in enumerate(diagnostics):
            self.fitted_text(
                row,
                diagnostic_x,
                (728 + index * 21.5) * scale,
                right - diagnostic_x,
                12,
                INK if index % 2 else MUTED,
            )

    def draw(
        self,
        env: DrivingEnv,
        *,
        paused=False,
        sensors=True,
        best_time=None,
        neural: NeuralTelemetry | None = None,
        teacher=False,
    ):
        if teacher and neural is not None:
            raise ValueError("Teacher playback requires inactive fly telemetry")
        self._update_neurons(env, neural, teacher=teacher)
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
        split = round(self.height * 0.69)
        self._scene(env, pygame.Rect(0, 0, stage, split - round(56 * scale)), sensors=sensors)
        if teacher:
            driving_label = "Racing teacher / optimized line / geometry-based driving"
        elif neural is not None and neural.mode == "policy":
            driving_label = "Learned fly controller / sensor-only driving"
        else:
            driving_label = "WASD / arrows  drive     SPACE  brake"
        self.text(driving_label, 24, split - 48 * scale, 13)
        self.text(
            "R  reset    V  sensors    P  pause    ESC  quit", 24, split - 24 * scale, 13, MUTED
        )
        pygame.draw.line(self.surface, RULE, (0, split), (stage, split))
        map_width = round(stage * 0.39)
        self._scene(
            env,
            pygame.Rect(
                0, split + round(34 * scale), map_width, self.height - split - round(90 * scale)
            ),
            overview=True,
            sensors=False,
        )
        self.text("Circuit map", 24, split + 9 * scale, 16)
        remaining = env.track.length * (1 - env.tracker.progress)
        self.fitted_text(
            f"{env.track.length / 1000:.3f} km / {remaining / 1000:.3f} km left",
            24,
            self.height - 48 * scale,
            map_width - 36,
            14,
        )
        self.fitted_text(
            f"{env.tracker.progress * 100:.1f}% complete   /   "
            f"{env.tracker.passed} / {CHECKPOINT_COUNT} checkpoints",
            24,
            self.height - 25 * scale,
            map_width - 36,
            13,
            MUTED,
        )
        pygame.draw.line(self.surface, RULE, (map_width, split), (map_width, self.height))
        self.brain.draw(self, pygame.Rect(map_width, split, stage - map_width, self.height - split))
        pygame.draw.line(self.surface, RULE, (stage, 0), (stage, self.height))

        x, right = stage + 24, self.width - 24
        width = right - x
        self.text("F1 Fruitfly Shanghai", x, 18 * scale, 22, bold=True)
        if paused:
            status, color = "PAUSED / P to resume", WARNING
        elif env.done:
            reason = (
                "Lap complete" if env.tracker.complete else env.tracker.reason.replace("_", " ")
            )
            status, color = f"{reason.upper()} / R to reset", BLUE if env.tracker.complete else RED
        else:
            status = "LAP RUNNING" if env.tracker.started else "READY / cross the start line"
            color = BLUE
        self.text(status, x, 51 * scale, 12, color)
        self.text(f"{env.car.speed * 3.6:03.0f}", x - 2, 76 * scale, 42, bold=True)
        self.text("km/h", x + 92 * scale, 106 * scale, 14, MUTED)
        lap_x = x + width * 0.48
        self.text("CURRENT LAP", lap_x, 77 * scale, 12, MUTED)
        self.text(format_time(env.tracker.elapsed(env.simulation_time)), lap_x, 94 * scale, 20)
        self.text("BEST LAP", lap_x, 123 * scale, 12, MUTED)
        self.text(format_time(best_time), lap_x, 140 * scale, 20)
        self.text("Steering", x, 174 * scale, 14)
        self.text(
            f"{math.degrees(env.car.steering):+.1f}°", right - 60 * scale, 174 * scale, 13, BLUE
        )
        self.text("Acceleration", x, 214 * scale, 14)
        self.text(
            f"{env.car.acceleration / GRAVITY:+.2f} g", right - 65 * scale, 214 * scale, 13, BLUE
        )
        for y, value, color in (
            (200, np.clip(env.car.steering / steering_limit(env.car.speed), -1, 1), BLUE),
            (240, env.action[1], BLUE if env.action[1] >= 0 else RED),
        ):
            center = x + width / 2
            pygame.draw.line(self.surface, RULE, (x, y * scale), (right, y * scale), 4)
            pygame.draw.line(
                self.surface, color, (center, y * scale), (center + value * width / 2, y * scale), 4
            )
            pygame.draw.line(
                self.surface, MUTED, (center, (y - 4) * scale), (center, (y + 4) * scale)
            )
        self.text("Throttle / brake command", x, 249 * scale, 12, MUTED)
        sensor_x = x + width * 0.61
        self.text("Speed", x, 278 * scale, 13)
        self.text("Road clearance", sensor_x, 278 * scale, 13)
        speed_rect = pygame.Rect(x, 302 * scale, width * 0.54, 35 * scale)
        self._signal_chart(
            speed_rect, np.asarray(self.history)[:, :1], (BLUE,), limits=(0, MAX_SPEED * 3.6)
        )
        self.text("0–370 km/h", x, 339 * scale, 12, MUTED)
        bars_width = right - sensor_x
        for index, distance in enumerate(env.rays):
            height = max(1, min(distance / 180, 1) * 35 * scale)
            bar_width = bars_width / len(env.rays)
            pygame.draw.rect(
                self.surface,
                BLUE if distance > 10 else WARNING,
                (sensor_x + index * bar_width, 337 * scale - height, max(1, bar_width - 2), height),
            )
        self.text(f"{len(env.rays)} rays / 180 m", sensor_x, 339 * scale, 12, MUTED)
        pygame.draw.line(self.surface, RULE, (x, 358 * scale), (right, 358 * scale))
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
    probe=False,
    checkpoint: Path | None = None,
    teacher_plan: Path | None = None,
):
    if frames is not None and frames < 1:
        raise ValueError("Frame limit must be positive")
    if headless and frames is None:
        raise ValueError("Headless play requires --frames to bound the run")
    if teacher_plan is not None and (checkpoint is not None or probe):
        raise ValueError("Choose teacher playback or a fly controller/probe")
    policy = None
    teacher = None
    driving_track = Track.shanghai()
    if teacher_plan is not None:
        from flydriver.racing import RacingTeacher

        teacher = RacingTeacher.load(teacher_plan, driving_track)
    if checkpoint is not None:
        from flydriver.learning import load_policy_and_track

        policy, driving_track = load_policy_and_track(checkpoint, load_graph(), driving_track)
    env = DrivingEnv(track=driving_track)
    observation, _ = env.reset()
    neural_probe = None
    if checkpoint is not None:
        import torch

        from flydriver.probe import NeuralProbe

        torch.set_num_threads(1)
        neural_probe = NeuralProbe(policy)
    elif probe:
        from flydriver.probe import NeuralProbe

        neural_probe = NeuralProbe()
    sample = neural_probe.observe(observation) if neural_probe is not None else None
    view = RaceView(width, height, headless=headless)
    if checkpoint is not None and not headless:
        pygame.display.set_caption("F1 Fruit Fly — Shanghai learned driver")
    elif teacher is not None and not headless:
        pygame.display.set_caption("F1 Fruit Fly — Shanghai racing teacher")
    controls = Controls(raw_inputs=raw_inputs)
    clock = pygame.time.Clock()
    accumulator, rendered, best = 0.0, 0, None
    try:
        while not controls.quit and (frames is None or rendered < frames):
            elapsed = 1 / 60 if headless else min(clock.tick(60) / 1000, 0.1)
            if not headless:
                for event in pygame.event.get():
                    controls.handle(event)
                    view.handle(event)
                    if event.type == pygame.VIDEORESIZE:
                        view.resize(event.w, event.h)
            if controls.reset:
                observation, _ = env.reset()
                sample = neural_probe.observe(observation) if neural_probe is not None else None
                controls.reset, controls.paused = False, False
                accumulator = 0
            if not controls.paused and not env.done:
                accumulator += elapsed
                while accumulator >= 1 / ACTION_HZ and not env.done:
                    if teacher is not None:
                        action = teacher.action(env.car)
                    else:
                        action = sample.readout if checkpoint is not None else controls.action()
                    observation, *_ = env.step(action)
                    if neural_probe is not None:
                        sample = neural_probe.observe(observation)
                        # Keep every decision even when a slow frame contains several actions.
                        # Repeated draw calls consume this sample without adding another one.
                        view._update_neurons(env, sample)
                    accumulator -= 1 / ACTION_HZ
                if env.tracker.complete:
                    best = (
                        min(best, env.tracker.lap_time)
                        if best is not None
                        else env.tracker.lap_time
                    )
            else:
                accumulator = 0
            view.draw(
                env,
                paused=controls.paused,
                sensors=controls.sensors,
                best_time=best,
                neural=sample,
                teacher=teacher is not None,
            )
            view.present()
            rendered += 1
        if screenshot is not None:
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(view.surface, screenshot)
    finally:
        view.close()
        env.close()
