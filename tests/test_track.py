import numpy as np
import pytest
from shapely.geometry import LineString, Point

from flydriver.track import CHECKPOINT_COUNT, RAY_ANGLES, RAY_RANGE, Track
from flydriver.vehicle import Car


@pytest.fixture
def square_track():
    return Track(np.array([[0, 0], [200, 0], [200, 200], [0, 200]]), width=20)


def test_shanghai_is_closed_smooth_and_nominal_length():
    track = Track.shanghai()
    assert track.length == pytest.approx(5451)
    assert track.road.is_valid
    assert len(track.center) > 1000
    np.testing.assert_allclose(track.sample(0)[0], track.sample(track.length)[0], atol=1e-8)
    assert track.gate_positions.shape == (CHECKPOINT_COUNT, 2)
    p, heading = track.sample(-8)
    assert track.contains_car(Car(*p, heading).corners())


def test_projection_and_wrap(square_track):
    distance, offset, error = square_track.project(np.array([[50, 2], [150, -3]]))
    np.testing.assert_allclose(distance, [50, 150])
    np.testing.assert_allclose(offset, [2, -3])
    np.testing.assert_allclose(error, [2, 3])
    np.testing.assert_allclose(square_track.sample(-8)[0], square_track.sample(792)[0])


def test_shanghai_preserves_attributed_widths_and_separates_legacy_geometry():
    from pathlib import Path

    from flydriver.learning import track_id

    track = Track.shanghai()
    source = np.loadtxt(
        Path(__file__).parents[1] / "src/flydriver/assets/shanghai-tum.csv", delimiter=","
    )
    np.testing.assert_array_equal(track.half_widths, source[:, 2:])
    assert track.variable_widths
    assert track.half_widths.sum(axis=1).min() == pytest.approx(10.033)
    assert track.width == pytest.approx(17.816)
    legacy = Track.shanghai(legacy=True)
    assert not legacy.variable_widths
    assert legacy.width == 26
    assert track_id(legacy) == "8fc9f5b784db337fb02348b70b3e71dab293758db7e6018b0514471719780b1b"
    assert track_id(track) != track_id(legacy)


def test_track_identity_includes_all_local_widths():
    from flydriver.learning import track_id

    track = Track.shanghai()
    widths = track.half_widths.copy()
    widths[0, 0] += 0.01
    other = Track(track.center.copy(), half_widths=widths)
    assert other.width == track.width
    assert track_id(other) != track_id(track)


def test_rays_hit_road_edges_in_meters(square_track):
    rays = square_track.raycast(np.array([50, 0]), 0)
    assert rays[0] == pytest.approx(10)
    assert rays[-1] == pytest.approx(10)
    assert rays[8] == pytest.approx(160)
    assert rays[4] == pytest.approx(10 * np.sqrt(2))
    assert ((rays >= 0) & (rays <= RAY_RANGE)).all()


def test_denser_rays_preserve_old_directions_and_measure_intermediate_edges(square_track):
    assert len(RAY_ANGLES) == 17
    np.testing.assert_allclose(RAY_ANGLES[::2], np.linspace(-np.pi / 2, np.pi / 2, 9))
    rays = square_track.raycast(np.array([50, 0]), 0)
    expected = 10 / abs(np.sin(RAY_ANGLES[1]))
    assert rays[1] == pytest.approx(expected)
    assert rays[1] != pytest.approx((rays[0] + rays[2]) / 2)


def test_whole_car_can_be_off_track_while_center_is_on_road(square_track):
    car = Car(50, 9.8, 0)
    assert square_track.road.covers(Point(car.position))
    assert not square_track.contains_car(car.corners())


def test_accelerated_rays_match_independent_polygon_intersections():
    track = Track.shanghai()
    rng = np.random.default_rng(17)
    positions, headings = track.sample(np.linspace(0, track.length, 96, endpoint=False))
    positions += rng.uniform(-20, 20, positions.shape)
    headings += rng.uniform(-np.pi, np.pi, headings.shape)
    for position, heading in zip(positions, headings, strict=True):
        expected = []
        for angle in heading + RAY_ANGLES:
            endpoint = position + RAY_RANGE * np.array([np.cos(angle), np.sin(angle)])
            hits = LineString([position, endpoint]).intersection(track.road.boundary)
            expected.append(RAY_RANGE if hits.is_empty else hits.distance(Point(position)))
        np.testing.assert_allclose(track.raycast(position, heading), expected, atol=1e-8)


def test_sensor_filter_keeps_long_edges_and_handles_no_nearby_boundary():
    track = Track(np.array([[0, 0], [10000, 0], [10000, 10000], [0, 10000]]), width=20)
    # Neither endpoint of either horizontal road edge is within sensor range.
    rays = track.raycast(np.array([5000, 0]), 0)
    assert rays[0] == pytest.approx(10)
    assert rays[-1] == pytest.approx(10)
    assert rays[8] == RAY_RANGE
    np.testing.assert_array_equal(track.raycast(np.array([5000, 5000]), 0), RAY_RANGE)


@pytest.mark.parametrize(
    "points,width", [([[0, 0]] * 4, 20), ([[0, 0], [1, 0], [1, 1], [0, 1]], 0)]
)
def test_invalid_track_geometry_is_rejected(points, width):
    with pytest.raises(ValueError):
        Track(np.array(points), width)
