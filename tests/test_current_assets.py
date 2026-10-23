"""Guard against packaging retired geometry, policies, datasets, or driving records."""

import json
from pathlib import Path

import numpy as np

from flydriver.controller import FlyController
from flydriver.encoder_refinement import load_corrections
from flydriver.graph import load_graph
from flydriver.learning import load_demonstrations, write_report
from flydriver.racing import RacingTeacher
from flydriver.track import SHANGHAI_TRACK_ID, Track

ROOT = Path(__file__).parents[1]
ASSETS = ROOT / "src/flydriver/assets"


def test_all_shipped_policies_and_curricula_use_updated_shanghai():
    graph = load_graph()
    for path in [*ASSETS.glob("*.pt"), *(ROOT / "data/checkpoints").glob("*.pt")]:
        assert FlyController.load(path, graph).training_metadata["track_id"] == SHANGHAI_TRACK_ID, (
            path
        )
    for path in (ROOT / "data/demonstrations").glob("*.npz"):
        with np.load(path, allow_pickle=False) as data:
            correction = {"targets", "anchors"}.issubset(data.files)
        loader = load_corrections if correction else load_demonstrations
        assert loader(path, graph)[3]["track_id"] == SHANGHAI_TRACK_ID, path
    for path in [*ASSETS.glob("*teacher.npz"), *(ROOT / "data/teachers").glob("*.npz")]:
        with np.load(path, allow_pickle=False) as data:
            assert json.loads(str(data["metadata"].item()))["track_id"] == SHANGHAI_TRACK_ID, path
        RacingTeacher.load(path, Track.shanghai())
    assert not (ASSETS / "shanghai.json").exists()


def test_all_retained_driving_reports_are_identified_as_updated_shanghai(tmp_path):
    for path in (ROOT / "docs/checkpoints").glob("*.json"):
        result = json.loads(path.read_text(encoding="utf-8"))
        write_report(tmp_path / path.name, result)
