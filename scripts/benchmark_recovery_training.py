"""Equal-budget section/recovery trials from frozen best weights, with a global epoch ledger."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from flydriver.best_policy import BestPolicyStore
from flydriver.graph import load_graph
from flydriver.learning import write_report
from flydriver.reinforcement import PPOConfig, train_ppo
from flydriver.track import SHANGHAI_TRACK_ID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timesteps", type=int, default=20480)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19])
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["sections", "recovery", "recovery-clearance"],
        choices=("sections", "recovery", "recovery-clearance", "recovery-anchored"),
    )
    parser.add_argument("--anchor-weight", type=float, default=0.1)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new benchmark directory")
    args.output.mkdir(parents=True)
    graph = load_graph()
    official = BestPolicyStore(graph)
    report = {
        "track_id": SHANGHAI_TRACK_ID,
        "timesteps_per_trial": args.timesteps,
        "seeds": args.seeds,
        "trials": [],
    }
    started = time.perf_counter()
    with official.training_session():
        frozen = deepcopy(official.state)
        initial = args.output / "initial.pt"
        shutil.copyfile(official.checkpoint, initial)
        report["initial_best"] = frozen
        for name in args.variants:
            curriculum = "sections" if name == "sections" else "recovery"
            clearance = 2.0 if name in ("recovery-clearance", "recovery-anchored") else 0.0
            for seed in args.seeds:
                trial = args.output / f"{name}-{seed}"
                trial.mkdir()
                baseline = {**frozen, "epochs_trained": official.state["epochs_trained"]}
                baseline_path = trial / "initial-best.json"
                write_report(baseline_path, baseline)
                store = BestPolicyStore(
                    graph,
                    trial / "best.json",
                    bundled_checkpoint=initial,
                    bundled_state=baseline_path,
                )
                config = PPOConfig(
                    curriculum=curriculum,
                    clearance_weight=clearance,
                    seed=seed,
                    evaluation_updates=10,
                    anchor_weight=args.anchor_weight if name == "recovery-anchored" else 0.0,
                )
                progress = train_ppo(
                    timesteps=args.timesteps, output=trial, config=config, best_store=store
                )
                official.record_epoch(store.state["epochs_trained"])
                promoted = official.consider(
                    store.checkpoint,
                    store.state["evaluation"],
                    store.state["selected_global_epoch"],
                )
                report["trials"].append(
                    {
                        "name": name,
                        "seed": seed,
                        "config": asdict(config),
                        "progress": progress,
                        "best": store.state,
                        "promoted_to_global_best": promoted,
                    }
                )
                report["global_best"] = deepcopy(official.state)
                report["wall_seconds"] = time.perf_counter() - started
                write_report(args.output / "report.json", report)
    print(
        json.dumps(
            {
                "report": str(args.output / "report.json"),
                "best_epoch": official.state["selected_global_epoch"],
                "mean_m": official.state["evaluation"]["mean_route_distance_reached_m"],
            }
        )
    )


if __name__ == "__main__":
    main()
