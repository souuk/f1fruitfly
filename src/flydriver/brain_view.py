"""Interactive software 3D view of actual FlyWire locations and supplied activity."""

from __future__ import annotations

import math

import numpy as np
import pygame

from flydriver.brain import load_atlas, project_brain
from flydriver.palette import BLOSSOM, BLUE, INK, MUTED, TRACE_TEXT_COLORS
from flydriver.sensing import OBSERVATION_NAMES


class BrainView:
    def __init__(self, graph):
        self.atlas = load_atlas(graph)
        adjacency = graph.adjacency()
        self.post, self.pre = np.nonzero(adjacency)
        self.in_degree = np.bincount(self.post, minlength=graph.node_count)
        self.out_degree = np.bincount(self.pre, minlength=graph.node_count)
        self.rect = self.plot = pygame.Rect(0, 0, 0, 0)
        self.points = np.empty((0, 2))
        self.depth = np.empty(0)
        self.selected = None
        self.dragging = False
        self.drag_distance = 0
        self.reset_camera()

    def reset_camera(self):
        self.yaw, self.pitch, self.zoom = -0.12, 0.95, 1.15

    def pick(self, position):
        if not self.plot.collidepoint(position) or not len(self.points):
            return None
        distances = np.linalg.norm(self.points - position, axis=1)
        candidates = np.flatnonzero(distances < 9)
        if not len(candidates):
            return None
        return int(candidates[np.argmin(distances[candidates])])

    def handle(self, event):
        if event.type == pygame.KEYDOWN and event.key == pygame.K_b:
            self.reset_camera()
            self.selected = None
        elif event.type == pygame.WINDOWFOCUSLOST:
            self.dragging = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.dragging = self.plot.collidepoint(event.pos)
            self.drag_distance = 0
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.dragging and self.drag_distance < 5:
                self.selected = self.pick(event.pos)
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.drag_distance += abs(event.rel[0]) + abs(event.rel[1])
            self.yaw += event.rel[0] * 0.008
            self.pitch = float(np.clip(self.pitch + event.rel[1] * 0.008, -1.5, 1.5))
        elif event.type == pygame.MOUSEWHEEL and self.plot.collidepoint(pygame.mouse.get_pos()):
            self.zoom = float(np.clip(self.zoom * 1.15**event.y, 0.65, 5.0))

    def draw(self, view, rect):
        self.rect = rect
        scale = view.scale
        inset = round(18 * scale)
        title_y = rect.top + 9 * scale
        view.text("Fly brain / live 3D", rect.left + inset, title_y, 16)
        view.text(
            "FlyWire 783 / 251 somata + 5 anchors",
            rect.left + inset,
            title_y + 24 * scale,
            12,
            MUTED,
        )
        plot_right = rect.left + round(rect.width * 0.61)
        self.plot = pygame.Rect(
            rect.left + 4,
            rect.top + round(56 * scale),
            plot_right - rect.left - 12,
            rect.height - round(100 * scale),
        )
        positions = self.atlas.positions
        context = self.atlas.context
        center = (context.min(axis=0) + context.max(axis=0)) / 2
        rotated = project_brain(positions, center, self.yaw, self.pitch)
        background = project_brain(context, center, self.yaw, self.pitch)
        # Fit a rotation-invariant bounding sphere: orbiting never changes the zoom.
        radius = float(np.linalg.norm(context - center, axis=1).max())
        factor = min(self.plot.width, self.plot.height * 1.7) / (2 * radius) * self.zoom

        def project(points):
            perspective = 1 / (1 + points[:, 2] / (radius * 4))
            return points[:, :2] * perspective[:, None] * [factor, -factor] + self.plot.center

        self.points = project(rotated)
        self.depth = rotated[:, 2]
        old_clip = view.surface.get_clip()
        view.surface.set_clip(self.plot)
        for point in project(background):
            if self.plot.collidepoint(point):
                pygame.draw.circle(view.surface, (222, 226, 229), point, 1)

        messages = view.neural_messages
        inspected = self.selected
        mouse = pygame.mouse.get_pos() if not view.headless else (-1, -1)
        hovered = self.pick(mouse)
        if hovered is not None and not self.dragging:
            inspected = hovered
        if inspected is None:
            contributions = view.neural_contributions
            importance = (
                np.abs(contributions).sum(axis=1)
                if contributions is not None
                else np.abs(view.neural_activity)
            )
            inspected = int(np.argmax(importance))

        if messages is not None and np.any(messages):
            strongest = np.argsort(np.abs(messages), kind="stable")[-56:]
            incident = np.flatnonzero((self.pre == inspected) | (self.post == inspected))
            incident = incident[np.argsort(np.abs(messages[incident]), kind="stable")[-20:]]
            edges = np.unique(np.r_[strongest, incident])
            bound = max(float(np.max(np.abs(messages))), 1e-8)
            for edge in edges:
                if abs(messages[edge]) < 1e-8:
                    continue
                begin, end = self.points[self.pre[edge]], self.points[self.post[edge]]
                accent = np.asarray(BLUE if messages[edge] >= 0 else BLOSSOM)
                strength = 0.2 + 0.55 * math.sqrt(abs(messages[edge]) / bound)
                color = tuple(np.rint(255 + (accent - 255) * strength).astype(int))
                pygame.draw.aaline(view.surface, color, begin, end)
                # A directional chevron shows the true pre -> post connection.
                direction = end - begin
                length = float(np.linalg.norm(direction))
                if length > 16:
                    unit = direction / length
                    tip = begin + direction * 0.7
                    normal = np.array([-unit[1], unit[0]])
                    pygame.draw.lines(
                        view.surface,
                        color,
                        False,
                        [tip - unit * 4 + normal * 2, tip, tip - unit * 4 - normal * 2],
                    )

        bound = max(float(np.max(np.abs(view.neural_activity))) * 1.1, 0.01)
        for index in np.argsort(-self.depth, kind="stable"):
            point = self.points[index]
            if not self.plot.collidepoint(point):
                continue
            value = float(view.neural_activity[index])
            amplitude = min(abs(value) / bound, 1)
            accent = np.asarray(BLUE if value >= 0 else BLOSSOM)
            color = tuple(np.rint(200 + (accent - 200) * amplitude).astype(int))
            radius_px = max(2, round((2 + 2 * amplitude) * scale))
            change = abs(float(view.neural_delta[index]))
            if change > 0.002:
                ring = radius_px + 1 + round(min(change / 0.1, 1) * 4 * scale)
                pygame.draw.circle(view.surface, color, point, ring, 1)
            pygame.draw.circle(view.surface, color, point, radius_px)
            pygame.draw.circle(
                view.surface, (248, 249, 250), point - [radius_px * 0.25, radius_px * 0.3], 1
            )
            if index == inspected:
                pygame.draw.circle(view.surface, INK, point, radius_px + 3, 1)

        # A physical scale remains correct through perspective at the central depth plane.
        length = 100 * factor
        left, bottom = self.plot.left + 10, self.plot.bottom - 12
        pygame.draw.line(view.surface, MUTED, (left, bottom), (left + length, bottom))
        view.text("100 µm", left, bottom - 18 * scale, 12, MUTED)
        view.surface.set_clip(old_clip)

        inspector = pygame.Rect(
            plot_right, self.plot.top, rect.right - plot_right - inset, self.plot.height
        )
        self._inspect(view, inspector, inspected, hovered is not None)
        view.text(
            "Blue + / pink − activity; rings = change; gray = reference somata",
            rect.left + inset,
            rect.bottom - 39 * scale,
            12,
            MUTED,
        )
        view.text(
            "Drag orbit / wheel zoom / click inspect / B reset brain view",
            rect.left + inset,
            rect.bottom - 21 * scale,
            12,
            MUTED,
        )

    def _inspect(self, view, rect, index, hovered):
        cell = self.atlas.neurons[index]
        step = max(14, round(18 * view.scale))
        owner = "pinned" if self.selected is not None else "hover" if hovered else "auto"
        rows = [
            (f"N{index + 1:03d} / {cell['cell_type']}", INK),
            (cell["id"], MUTED),
            (f"{cell['side']} / {cell['coordinate_kind']} / {owner}", MUTED),
            (f"{cell['neurotransmitter']} (pred.)", MUTED),
            (f"Activity {view.neural_activity[index]:+.3f}", INK),
        ]
        if view.neural_contributions is None:
            rows += [("Readout terms not supplied", MUTED), ("", MUTED)]
        else:
            for name, value, positive, negative in zip(
                ("Steer", "Pedal"),
                view.neural_contributions[index],
                ("left", "throttle"),
                ("right", "brake"),
                strict=True,
            ):
                direction = positive if value > 0 else negative if value < 0 else "neutral"
                rows.append(
                    (
                        f"{name} {value:+.3f} / {direction}",
                        TRACE_TEXT_COLORS[0 if value >= 0 else 1],
                    )
                )
        if view.neural_sensory is None:
            rows.append(("Sensor drive not supplied", MUTED))
        else:
            drive = view.neural_sensory[index]
            sensor = int(np.argmax(np.abs(drive)))
            name = OBSERVATION_NAMES[sensor].replace("_degrees", "°").replace("_", " ")
            rows.append((f"Drive {name}: {drive[sensor]:+.2f}", MUTED))
        rows.append(
            (f"{self.in_degree[index]} in / {self.out_degree[index]} out / logit terms", MUTED)
        )
        old_clip = view.surface.get_clip()
        view.surface.set_clip(rect)
        for line, (text, color) in enumerate(rows):
            view.fitted_text(text, rect.left, rect.top + line * step, rect.width, 12, color)
        view.surface.set_clip(old_clip)
