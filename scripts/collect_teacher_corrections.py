"""Add offline teacher labels on current-fly rollouts to the existing Shanghai curriculum."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from flydriver.graph import load_graph
from flydriver.learning import collect_demonstrations, load_demonstrations, write_report
from flydriver.teacher import TeacherConfig


def collect(args):
    graph = load_graph()
    base_obs, base_actions, base_episodes, metadata = load_demonstrations(args.base, graph)
    raw_path = args.corrections or args.output.with_name(args.output.stem + "-corrections.npz")
    if args.output.exists() or (args.corrections is None and raw_path.exists()):
        raise ValueError("Choose a new output path; existing curricula are preserved")
    if args.corrections is None:
        if args.rollout_checkpoint is None:
            raise ValueError("Collecting corrections requires --rollout-checkpoint")
        plan_digest = metadata.get("teacher_plan_sha256")
        if plan_digest is not None:
            plan = args.teacher_plan or Path("src/flydriver/assets/imitation-teacher.npz")
            if hashlib.sha256(plan.read_bytes()).hexdigest() != plan_digest:
                raise ValueError("Corrections require the base dataset's matching teacher plan")
            teacher_options = {"teacher_plan": plan}
        else:
            if args.teacher_plan is not None:
                raise ValueError("A centerline curriculum cannot use a racing teacher plan")
            teacher_options = {"teacher_config": TeacherConfig(**metadata["teacher_config"])}
        collect_demonstrations(
            raw_path,
            graph,
            seed=args.seed,
            laps=1,
            sections=args.sections,
            rollout_checkpoint=args.rollout_checkpoint,
            policy_probability=0.5,
            standing_starts=True,
            policy_laps=args.policy_laps,
            **teacher_options,
        )
    new_obs, new_actions, new_episodes, correction_metadata = load_demonstrations(raw_path, graph)
    if any(
        metadata.get(key) != correction_metadata.get(key)
        for key in ("teacher_config", "teacher_plan_sha256")
    ):
        raise ValueError("Correction datasets require matching teacher configuration and plan")
    _, base_ids = np.unique(base_episodes, return_inverse=True)
    _, new_ids = np.unique(new_episodes, return_inverse=True)
    metadata = {
        **metadata,
        "collection_method": "base_curriculum_plus_teacher_labeled_fly_states",
        "samples": len(base_obs) + len(new_obs),
        "source_datasets": [
            {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in (args.base, raw_path)
        ],
        "correction_collection": correction_metadata,
        "episodes": metadata.get("episodes", []) + correction_metadata["episodes"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.savez_compressed(
            stream,
            observations=np.concatenate((base_obs, new_obs)),
            actions=np.concatenate((base_actions, new_actions)),
            episodes=np.concatenate((base_ids, new_ids + int(base_ids.max()) + 1)),
            metadata=json.dumps(metadata),
        )
    load_demonstrations(args.output, graph)
    write_report(args.output.with_suffix(".json"), metadata)
    print(f"Saved {len(base_obs)} original + {len(new_obs)} correction samples to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", type=Path, default=Path("data/demonstrations/visible-recovery.npz")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rollout-checkpoint", type=Path)
    parser.add_argument("--corrections", type=Path, help="Reuse saved corrections without driving")
    parser.add_argument(
        "--teacher-plan",
        type=Path,
        help="Matching racing teacher; defaults to the bundled imitation plan",
    )
    parser.add_argument("--seed", type=int, default=20261023)
    parser.add_argument("--sections", type=int, default=32)
    parser.add_argument("--policy-laps", type=int, default=16)
    collect(parser.parse_args())
