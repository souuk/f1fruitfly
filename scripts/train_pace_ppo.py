"""Train unassisted full-lap PPO with a private best and a separate promotion gate."""

from __future__ import annotations

import argparse
import hashlib
import time
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import torch
from refine_policy_bias import eligible, measured_evaluation

from flydriver.best_policy import BestPolicyStore
from flydriver.graph import load_graph
from flydriver.learning import driving_score, write_report
from flydriver.reinforcement import PPOConfig, train_ppo
from flydriver.resources import training_thread_count
from flydriver.track import SHANGHAI_TRACK_ID


class TrialStore(BestPolicyStore):
    def __init__(self, *args, ledger, **kwargs):
        self.ledger = ledger
        super().__init__(*args, **kwargs)

    def record_epoch(self, epoch):
        super().record_epoch(epoch)
        self.ledger.record_epoch(max(epoch, self.ledger.state["epochs_trained"]))

    def consider(self, checkpoint, evaluation, global_epoch):
        archive = self.path.parent / "evaluated" / f"{global_epoch:08d}.pt"
        archive.parent.mkdir(exist_ok=True)
        if archive.exists():
            raise ValueError("Preserve previously evaluated actors")
        archive.write_bytes(checkpoint.read_bytes())
        write_report(archive.with_suffix(".json"), evaluation)
        return super().consider(checkpoint, evaluation, global_epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timesteps", type=int, default=65536)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--anchor-weight", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--validation-seed", type=int, default=20261110)
    args = parser.parse_args()
    threads = training_thread_count()
    if not 1 <= args.workers <= threads or (args.output.exists() and not args.resume):
        raise ValueError("Use a new output or explicit resume, with workers within the CPU budget")
    if args.resume and not (args.output / "session/latest.json").is_file():
        raise ValueError("Resume requires a complete saved session")
    if args.resume and any(
        value is not None for value in (args.learning_rate, args.anchor_weight, args.seed)
    ):
        raise ValueError("Resume restores learning rate, anchoring and seed from the saved session")
    graph = load_graph()
    actual = BestPolicyStore(graph)
    started = time.perf_counter()
    try:
        with actual.training_session():
            initial, manifest = args.output / "initial.pt", args.output / "initial.json"
            if not args.resume:
                args.output.mkdir(parents=True)
                initial.write_bytes(actual.checkpoint.read_bytes())
                write_report(manifest, actual.state)
            (args.output / f"runner-{uuid4().hex[:8]}.txt").write_bytes(Path(__file__).read_bytes())
            private = TrialStore(
                graph,
                args.output / "best.json",
                bundled_checkpoint=initial,
                bundled_state=manifest,
                ledger=actual,
            )
            with private.training_session():
                private.record_epoch(
                    max(private.state["epochs_trained"], actual.state["epochs_trained"])
                )
            baseline, parent = deepcopy(actual.state), actual.checkpoint
            try:
                training = train_ppo(
                    timesteps=args.timesteps,
                    output=args.output / "session",
                    resume=args.output / "session/latest.json" if args.resume else None,
                    config=None
                    if args.resume
                    else PPOConfig(
                        curriculum="recovery",
                        initial_stage=3,
                        assistance_steps=0,
                        clearance_weight=2,
                        anchor_weight=0.1 if args.anchor_weight is None else args.anchor_weight,
                        learning_rate=0.000003
                        if args.learning_rate is None
                        else args.learning_rate,
                        evaluation_updates=8,
                        rollout_steps=512,
                        seed=131 if args.seed is None else args.seed,
                    ),
                    cpu_percent=75,
                    evaluation_workers=args.workers,
                    best_store=private,
                )
            finally:
                actual.record_epoch(
                    max(actual.state["epochs_trained"], private.state["epochs_trained"])
                )
            validation = parent_validation = None
            promoted = False
            if training["status"] == "budget_complete" and driving_score(
                private.state["evaluation"]
            ) > driving_score(baseline["evaluation"]):
                parent_validation = measured_evaluation(
                    (str(parent), True, args.validation_seed, args.workers)
                )
                validation = measured_evaluation(
                    (str(private.checkpoint), True, args.validation_seed, args.workers)
                )
                if eligible(
                    private.state["evaluation"],
                    validation,
                    baseline["evaluation"],
                    parent_validation,
                ):
                    promoted = actual.consider(
                        private.checkpoint,
                        private.state["evaluation"],
                        private.state["selected_global_epoch"],
                    )
            report = {
                "track_id": SHANGHAI_TRACK_ID,
                "method": "unassisted_full_lap_ppo_with_separate_promotion_gate",
                "initial_best": baseline,
                "training": training,
                "private_best": deepcopy(private.state),
                "parent_validation": parent_validation,
                "validation": validation,
                "promoted": promoted,
                "global_best": deepcopy(actual.state),
                "wall_seconds": time.perf_counter() - started,
                "validation_seed": args.validation_seed,
                "evaluation_workers": args.workers,
                "source_driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            }
            write_report(
                args.output
                / "invocations"
                / f"{training['timesteps']:012d}-{uuid4().hex[:8]}.json",
                report,
            )
            write_report(args.output / "report.json", report)
            print({"promoted": promoted, "wall_seconds": report["wall_seconds"]}, flush=True)
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    main()
