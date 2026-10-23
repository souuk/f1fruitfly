"""Retain successful teacher-driven episodes without filtering neural recovery labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from flydriver.graph import load_graph
from flydriver.learning import load_demonstrations, write_report


def filter_teacher(source, output, graph):
    if output.exists() or output.with_suffix(".json").exists():
        raise ValueError("Choose a new output path; original datasets are preserved")
    observations, actions, episodes, metadata = load_demonstrations(source, graph)
    if (
        metadata.get("rollout_checkpoint_sha256", "missing") is not None
        or metadata.get("policy_laps") != 0
        or metadata.get("policy_probability_on_sections") != 0
        or metadata.get("correction_collection") is not None
    ):
        raise ValueError(
            "Only teacher-driven collections can be filtered, not neural recovery labels"
        )
    outcomes = metadata.get("episodes", [])
    if (
        not outcomes
        or int(episodes.max()) >= len(outcomes)
        or any(type(row.get("valid")) is not bool for row in outcomes)
    ):
        raise ValueError("Teacher episodes need indexed validity outcomes")
    kept = [int(index) for index in np.unique(episodes) if outcomes[int(index)]["valid"]]
    if len(kept) < 2:
        raise ValueError("Retain at least two successful independent teacher episodes")
    mask = np.isin(episodes, kept)
    _, new_episodes = np.unique(episodes[mask], return_inverse=True)
    original_laps = metadata["laps"]
    metadata = {
        **metadata,
        "collection_method": "successful_teacher_episodes_only",
        "source_dataset": {
            "path": str(source),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        },
        "source_samples": len(episodes),
        "samples": int(mask.sum()),
        "retained_source_episode_ids": kept,
        "rejected_teacher_episodes": [
            {"source_episode_id": index, **row}
            for index, row in enumerate(outcomes)
            if not row["valid"]
        ],
        "laps": sum(index < original_laps for index in kept),
        "sections": sum(index >= original_laps for index in kept),
        "episodes": [outcomes[index] for index in kept],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.savez_compressed(
            stream,
            observations=observations[mask],
            actions=actions[mask],
            episodes=new_episodes.astype(np.int64),
            metadata=json.dumps(metadata),
        )
    load_demonstrations(output, graph)
    write_report(output.with_suffix(".json"), metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = filter_teacher(args.source, args.output, load_graph())
    print({"samples": metadata["samples"], "episodes": len(metadata["episodes"])})


if __name__ == "__main__":
    main()
