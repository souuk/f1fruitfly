"""Extract an offline, graph-bound 3D reference from pinned FlyWire 783 annotations.

Download the source URL below to data/raw/brain-atlas/annotations.tsv first. The raw
table stays outside the package; the selected cells and sampled context are bundled.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from flydriver.graph import load_graph

REVISION = "a83b2776d60d5764cef36b927f5f9679c16c47a2"
SOURCE_URL = (
    f"https://raw.githubusercontent.com/flyconnectome/flywire_annotations/{REVISION}/"
    "supplemental_files/Supplemental_file1_neuron_annotations.tsv"
)
SOURCE_SHA256 = "b214970b55d2fbe0853bba536fdcb9e28730f4eb7ab06f600491df795da683cd"


def coordinates(row, prefix):
    values = [row[f"{prefix}_{axis}"] for axis in "xyz"]
    if any(value in ("", "NA", "nan") for value in values):
        return None
    # Source coordinates use anisotropic 4 x 4 x 40 nm voxels, not isotropic voxels.
    return np.asarray(values, dtype=float) * [0.004, 0.004, 0.04]


def prepare(source: Path, output: Path):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Annotation table does not match the pinned source SHA-256")
    graph = load_graph()
    with source.open(encoding="utf-8", newline="") as stream:
        rows = {row["root_id"]: row for row in csv.DictReader(stream, delimiter="\t")}
    neurons = []
    for identifier in graph.neuron_ids:
        row = rows[str(identifier)]
        position = coordinates(row, "soma")
        kind = "soma"
        if position is None:
            position, kind = coordinates(row, "pos"), "anchor"
        if position is None:
            raise ValueError(f"No spatial coordinate for neuron {identifier}")
        neurons.append(
            {
                "id": str(identifier),
                "position_um": np.round(position, 3).tolist(),
                "coordinate_kind": kind,
                "cell_type": row["cell_type"] or row["hemibrain_type"] or "untyped",
                "super_class": row["super_class"],
                "side": row["side"] or "unknown",
                "neurotransmitter": row["top_nt"] or "unknown",
            }
        )
    # A fixed sample of real cell bodies supplies anatomical context, never fake activity.
    selected_ids = {cell["id"] for cell in neurons}
    context = []
    for identifier in sorted(rows, key=int):
        if identifier not in selected_ids:
            position = coordinates(rows[identifier], "soma")
            if position is not None:
                context.append(position)
    indices = np.sort(np.random.default_rng(7).choice(len(context), 2200, replace=False))
    payload = {
        "neurons": neurons,
        "context_somata_um": np.round(np.asarray(context)[indices], 3).tolist(),
    }
    artifact = {
        "version": 1,
        "graph_id": graph.graph_id,
        "source": {
            "url": SOURCE_URL,
            "revision": REVISION,
            "sha256": SOURCE_SHA256,
            "citation": "Schlegel et al., Nature (2024), doi:10.1038/s41586-024-07686-5",
            "coordinate_units": "micrometers; converted from 4 x 4 x 40 nm voxels",
            "context": "2200 real somata sampled without replacement; seed 7; sorted root IDs",
        },
        "payload_sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        **payload,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Saved {len(neurons)} neurons and {len(indices)} context somata to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/brain-atlas/annotations.tsv"))
    parser.add_argument(
        "--output", type=Path, default=Path("src/flydriver/assets/flywire783-atlas.json")
    )
    args = parser.parse_args()
    prepare(args.source, args.output)
