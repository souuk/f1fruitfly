"""Closed road geometry, exact segment raycasts, and distance-based route queries."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from flydriver.sensing import RAY_ANGLES as RAY_ANGLES
from flydriver.sensing import RAY_RANGE as RAY_RANGE

CHECKPOINT_COUNT = 32
SHANGHAI_TRACK_ID = "c8deb1ebe56970eeb7db6e9c8a3e53c71d93cf979c81c8f1a2f9a9a54b98bacb"


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def require_shanghai(track: Track | None = None) -> Track:
    """Driving measurements and training use only the attributed Shanghai geometry."""
    track = track if track is not None else Track.shanghai()
    if hashlib.sha256(track.identity_bytes()).hexdigest() != SHANGHAI_TRACK_ID:
        raise ValueError("Driving metrics require the updated Shanghai track")
    return track


class Track:
    def __init__(
        self,
        center: np.ndarray,
        width: float = 26.0,
        name: str = "Shanghai",
        *,
        half_widths: np.ndarray | None = None,
    ):
        center = np.asarray(center, dtype=np.float64)
        if center.ndim != 2 or center.shape[1] != 2 or len(center) < 4:
            raise ValueError("A closed track needs at least four two-dimensional points")
        if not np.isfinite(center).all() or not np.isfinite(width) or width <= 4.8:
            raise ValueError(
                "Track coordinates must be finite and road width must exceed car length"
            )
        self.name, self.width, self.center = name, float(width), center
        self.variable_widths = half_widths is not None
        self.half_widths = (
            np.full((len(center), 2), width / 2)
            if half_widths is None
            else np.asarray(half_widths, dtype=np.float64).copy()
        )
        if (
            self.half_widths.shape != (len(center), 2)
            or not np.isfinite(self.half_widths).all()
            or (self.half_widths <= 2.4).any()
        ):
            raise ValueError("Track needs finite right/left half widths greater than 2.4 m")
        if self.variable_widths:
            self.width = float(self.half_widths.sum(axis=1).max())
        self.delta = np.roll(center, -1, axis=0) - center
        self.segment_length = np.linalg.norm(self.delta, axis=1)
        if (self.segment_length < 1e-6).any():
            raise ValueError("Track contains duplicate consecutive points")
        self.distance = np.concatenate(([0.0], np.cumsum(self.segment_length)))
        self.length = float(self.distance[-1])
        self.tangent = self.delta / self.segment_length[:, None]
        vertex_tangent = self.tangent + np.roll(self.tangent, 1, axis=0)
        vertex_tangent /= np.linalg.norm(vertex_tangent, axis=1)[:, None]
        normals = np.column_stack((-vertex_tangent[:, 1], vertex_tangent[:, 0]))
        self.left = center + normals * self.half_widths[:, 1, None]
        self.right = center - normals * self.half_widths[:, 0, None]
        # Synthetic constant-width test roads use a buffered corridor.
        if self.variable_widths:
            left, right = Polygon(self.left), Polygon(self.right)
            outer, inner = (
                (self.left, self.right) if left.area > right.area else (self.right, self.left)
            )
            self.road = Polygon(outer, [inner])
        else:
            self.road = LineString(np.vstack((center, center[0]))).buffer(width / 2, quad_segs=16)
        if self.road.geom_type != "Polygon" or not self.road.is_valid:
            raise ValueError("Track does not produce a valid connected road polygon")
        shapely.prepare(self.road)
        self.rings = [
            np.asarray(ring.coords)[:-1] for ring in (self.road.exterior, *self.road.interiors)
        ]
        self.boundary_start = np.concatenate(self.rings)
        self.boundary_delta = np.concatenate(
            [np.roll(ring, -1, axis=0) - ring for ring in self.rings]
        )
        boundary_end = self.boundary_start + self.boundary_delta
        self.boundary_min = np.minimum(self.boundary_start, boundary_end)
        self.boundary_max = np.maximum(self.boundary_start, boundary_end)
        self.gate_positions, self.gate_headings = self.sample(
            np.arange(CHECKPOINT_COUNT) * self.length / CHECKPOINT_COUNT
        )
        self.gate_tangents = np.column_stack(
            (np.cos(self.gate_headings), np.sin(self.gate_headings))
        )

    @classmethod
    def shanghai(cls) -> Track:
        asset = Path(__file__).parent / "assets" / "shanghai-tum.csv"
        source = np.loadtxt(asset, delimiter=",")
        center = source[:, :2]
        points = center - center.mean(axis=0)
        # Source length is 5445.25 m. Calibrate to the official 5451 m;
        # retain source width measurements in meters.
        points *= 5451 / np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum()
        return cls(points, name="Shanghai", half_widths=source[:, 2:])

    def width_at(self, distance: float | np.ndarray) -> np.ndarray:
        """Right/left half widths in meters at a periodic centerline distance."""
        return np.stack(
            [
                np.interp(
                    np.asarray(distance) % self.length,
                    self.distance[:-1],
                    self.half_widths[:, side],
                    period=self.length,
                )
                for side in (0, 1)
            ],
            axis=-1,
        )

    def identity_bytes(self) -> bytes:
        return (
            self.center.tobytes()
            + np.float64(self.width).tobytes()
            + (self.half_widths.tobytes() if self.variable_widths else b"")
        )

    def sample(self, distance: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(distance) % self.length
        index = np.searchsorted(self.distance, values, side="right") - 1
        fraction = (values - self.distance[index]) / self.segment_length[index]
        point = self.center[index] + fraction[..., None] * self.delta[index]
        return point, np.arctan2(self.tangent[index, 1], self.tangent[index, 0])

    def project(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nearest distance along route, signed offset, and Euclidean road distance."""
        positions = np.asarray(positions)
        relative = positions[..., None, :] - self.center
        fraction = np.clip(np.sum(relative * self.delta, axis=-1) / self.segment_length**2, 0, 1)
        residual = relative - fraction[..., None] * self.delta
        squared = np.sum(residual**2, axis=-1)
        index = np.argmin(squared, axis=-1)
        chosen_fraction = np.take_along_axis(fraction, index[..., None], axis=-1)[..., 0]
        chosen_residual = np.take_along_axis(residual, index[..., None, None], axis=-2)[..., 0, :]
        route = self.distance[index] + chosen_fraction * self.segment_length[index]
        offset = cross(self.tangent[index], chosen_residual)
        error = np.sqrt(np.take_along_axis(squared, index[..., None], axis=-1)[..., 0])
        return route, offset, error

    def raycast(self, position: np.ndarray, heading: float) -> np.ndarray:
        # Only segments whose bounding boxes intersect sensor range can be hit.
        # Bounding boxes also retain long edges with both endpoints outside range.
        nearby = np.all(self.boundary_max >= position - RAY_RANGE, axis=1) & np.all(
            self.boundary_min <= position + RAY_RANGE, axis=1
        )
        if not nearby.any():
            return np.full(len(RAY_ANGLES), RAY_RANGE)
        boundary_delta = self.boundary_delta[nearby]
        angles = heading + RAY_ANGLES
        direction = np.column_stack((np.cos(angles), np.sin(angles)))
        relative = self.boundary_start[nearby] - position
        denominator = cross(direction[:, None, :], boundary_delta)
        safe = np.where(abs(denominator) > 1e-12, denominator, 1.0)
        distance = cross(relative, boundary_delta)[None, :] / safe
        fraction = cross(relative[None, :, :], direction[:, None, :]) / safe
        valid = (abs(denominator) > 1e-12) & (distance >= 0) & (fraction >= 0) & (fraction <= 1)
        return np.minimum(np.where(valid, distance, np.inf).min(axis=1), RAY_RANGE)

    def contains_car(self, corners: np.ndarray) -> bool:
        return bool(self.road.covers(Polygon(corners)))
