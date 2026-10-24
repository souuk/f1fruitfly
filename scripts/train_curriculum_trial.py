"""Train an isolated curriculum trial, preserving the incumbent until validation passes."""

from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import torch
from refine_policy_bias import eligible, measured_evaluation

from flydriver.best_policy import BestPolicyStore
from flydriver.graph import load_graph
from flydriver.learning import driving_score, train_imitation, write_report
from flydriver.resources import training_thread_count
from flydriver.track import SHANGHAI_TRACK_ID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--evaluation-interval", type=int, default=50)
    parser.add_argument("--evaluation-workers", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--teacher-mix", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--validation-seed", type=int, default=20261103)
    parser.add_argument("--cpu-percent", type=float, default=75)
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--loss-space", choices=["actions", "logits"], default="actions")
    parser.add_argument(
        "--validate-only", action="store_true", help="Finish a fitted trial without training again"
    )
    args = parser.parse_args()
    if args.validate_only:
        if (args.output / "report.json").exists():
            raise ValueError("This trial already has a completed report")
        training = json.loads((args.output / "candidate.json").read_text(encoding="utf-8"))
    elif args.dataset is None:
        parser.error("--dataset is required unless --validate-only is selected")
    elif args.output.exists():
        raise ValueError("Choose a new output directory to preserve completed trials")
    threads = training_thread_count(cpu_percent=args.cpu_percent)
    if type(args.evaluation_workers) is not int or not 1 <= args.evaluation_workers <= threads:
        raise ValueError("Evaluation workers must fit the requested training CPU pool")
    graph = load_graph()
    store = BestPolicyStore(graph)
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=args.validate_only)
    try:
        with store.training_session():
            baseline = deepcopy(store.state)
            initial = args.output / "initial.pt"
            initial_state = args.output / "initial.json"
            if args.validate_only:
                baseline = json.loads(initial_state.read_text(encoding="utf-8"))
                if baseline["checkpoint_sha256"] != store.state["checkpoint_sha256"]:
                    raise ValueError(
                        "The incumbent changed; validate against the current best in a new trial"
                    )
            else:
                initial.write_bytes(store.checkpoint.read_bytes())
                write_report(initial_state, baseline)
            trial_store = BestPolicyStore(
                graph,
                args.output / "best.json",
                bundled_checkpoint=initial,
                bundled_state=initial_state,
            )
            try:
                with trial_store.training_session():
                    if args.validate_only:
                        if (
                            training["best_saved_checkpoint"] != str(trial_store.checkpoint)
                            or training["best_saved_global_epoch"]
                            != trial_store.state["selected_global_epoch"]
                        ):
                            raise ValueError("Training report does not match the saved trial best")
                    else:
                        training = train_imitation(
                            args.dataset,
                            args.output / "candidate.pt",
                            graph,
                            seed=args.seed,
                            epochs=args.epochs,
                            learning_rate=args.learning_rate,
                            initial_checkpoint=args.initialize_from,
                            steering_weight=64,
                            learn_edge_gains=True,
                            readout_hidden=128,
                            driving_selection=True,
                            evaluation_interval=args.evaluation_interval,
                            mirror_augmentation=args.mirror,
                            best_policy_store=trial_store,
                            threads=threads,
                            evaluation_archive=args.output / "candidates",
                            evaluation_workers=args.evaluation_workers,
                            teacher_mix=args.teacher_mix,
                            loss_space=args.loss_space,
                        )
            finally:
                # Preserve completed epochs even if fitting or a later evaluation is interrupted.
                store.record_epoch(
                    max(store.state["epochs_trained"], trial_store.state["epochs_trained"])
                )
            validation = None
            parent_validation = None
            promoted = False
            if driving_score(trial_store.state["evaluation"]) > driving_score(
                baseline["evaluation"]
            ):
                try:
                    parent_validation = measured_evaluation(
                        (str(initial), True, args.validation_seed, args.evaluation_workers)
                    )
                    validation = measured_evaluation(
                        (
                            str(trial_store.checkpoint),
                            True,
                            args.validation_seed,
                            args.evaluation_workers,
                        )
                    )
                    if eligible(
                        trial_store.state["evaluation"],
                        validation,
                        baseline["evaluation"],
                        parent_validation,
                    ):
                        promoted = store.consider(
                            trial_store.checkpoint,
                            trial_store.state["evaluation"],
                            trial_store.state["selected_global_epoch"],
                        )
                finally:
                    torch.set_num_threads(threads)
            report = {
                "track_id": SHANGHAI_TRACK_ID,
                "method": "isolated_curriculum_trial",
                "initial_best": baseline,
                "training": training,
                "trial_best": deepcopy(trial_store.state),
                "parent_validation": parent_validation,
                "validation": validation,
                "promoted": promoted,
                "global_best": deepcopy(store.state),
                "wall_seconds": time.perf_counter() - started,
                "validation_only_restart": args.validate_only,
            }
            write_report(args.output / "report.json", report)
            print(
                {
                    "promoted": promoted,
                    "score": driving_score(trial_store.state["evaluation"]),
                    "wall_seconds": report["wall_seconds"],
                }
            )
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    main()
