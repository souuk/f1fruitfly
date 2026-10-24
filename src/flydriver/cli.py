"""Command-line tools available at the current implementation checkpoint."""

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

DEFAULT_POLICY_PATH = Path(__file__).parent / "assets" / "imitation.pt"
DEFAULT_TRAINING_DATA = Path("data/demonstrations/visible-recovery.npz")


def best_checkpoint(graph=None) -> Path:
    from flydriver.best_policy import BestPolicyStore
    from flydriver.graph import load_graph

    best = BestPolicyStore(graph or load_graph())
    print(
        f"Using best fly: global epoch {best.state['selected_global_epoch']} ({best.checkpoint})",
        file=sys.stderr,
    )
    return best.checkpoint


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flydriver", description="A simplified controller based on real fly connectivity."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare-data", help="Extract verified public FlyWire 783 data")
    prepare.add_argument("--neurons", type=int, default=256)
    prepare.add_argument("--output", type=Path)
    prepare.add_argument("--cache-dir", type=Path, default=Path("data/raw"))
    prepare.add_argument("--offline", action="store_true", help="Require already cached sources")
    info = subparsers.add_parser(
        "graph-info", help="Inspect the bundled graph without network access"
    )
    info.add_argument("--graph", type=Path)
    play = subparsers.add_parser("play", help="Drive Shanghai with the keyboard")
    play.add_argument("--width", type=int, default=1440)
    play.add_argument("--height", type=int, default=900)
    play.add_argument("--frames", type=int, help="Exit after a bounded number of rendered frames")
    play.add_argument("--headless", action="store_true", help="Render offscreen; requires --frames")
    play.add_argument("--screenshot", type=Path, help="Save the final rendered frame as a PNG")
    play.add_argument(
        "--raw-inputs",
        action="store_true",
        help="Disable keyboard smoothing and automatic trail-braking assistance",
    )
    play.add_argument(
        "--probe",
        action="store_true",
        help="Show real untrained fly activity while you drive; network outputs are not applied",
    )
    collect = subparsers.add_parser(
        "collect-demos", help="Collect teacher laps and perturbed sections"
    )
    collect.add_argument("--output", type=Path, default=Path("artifacts/demonstrations.npz"))
    collect.add_argument("--graph", type=Path)
    collect.add_argument("--seed", type=int, default=7)
    collect.add_argument("--laps", type=int, default=3)
    collect.add_argument("--sections", type=int, default=64)
    collect.add_argument("--report", type=Path)
    collect.add_argument("--teacher-plan", type=Path, help="Optimized racing teacher plan")
    collect.add_argument(
        "--rollout-checkpoint",
        type=Path,
        help="Label mixed-policy section rollouts with teacher actions",
    )
    collect.add_argument("--policy-probability", type=float, default=0.0)
    collect.add_argument(
        "--policy-laps",
        type=int,
        default=0,
        help="Teacher-label independent policy starts",
    )
    collect.add_argument(
        "--policy-lap-seconds",
        type=float,
        default=200,
        help="Policy collection duration per attempt (default 200; maximum 600)",
    )
    collect.add_argument(
        "--standing-starts",
        action="store_true",
        help="Include standing recovery starts around the circuit",
    )
    collect.add_argument(
        "--target-speed-kmh",
        type=float,
        default=None,
        help="Teacher cruise target; brakes for corners",
    )
    collect.add_argument(
        "--braking-deceleration",
        type=float,
        help="Offline centerline teacher target in m/s^2; requires --target-speed-kmh",
    )
    train = subparsers.add_parser("train", help="Train the sensor-only imitation baseline")
    train.add_argument(
        "--data", type=Path, help="Demonstrations; defaults to the racing curriculum"
    )
    train.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/imitation.pt"),
        help="This run's weights; driving improvements also update the persistent best fly",
    )
    train.add_argument("--graph", type=Path)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--epochs", type=int, default=200)
    train.add_argument("--batch-size", type=int, default=512)
    cpu = train.add_mutually_exclusive_group()
    cpu.add_argument(
        "--cpu-percent",
        type=float,
        default=75,
        help="Training thread budget as a percentage of available logical CPUs (default: 75)",
    )
    cpu.add_argument("--threads", type=int, help="Explicit CPU training thread count")
    train.add_argument("--learning-rate", type=float, default=0.0007)
    train.add_argument(
        "--teacher-mix",
        type=float,
        default=1.0,
        help="Teacher share of training targets, blended with frozen starting fly outputs (0–1; "
        "default 1). Values below 1 require an initializer; validation stays teacher-only.",
    )
    train.add_argument("--steering-weight", type=float, default=64.0)
    train.add_argument(
        "--driving-selection",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Select by unassisted development-lap completion, then time",
    )
    train.add_argument("--evaluation-interval", type=int, default=50)
    train.add_argument(
        "--evaluation-workers",
        type=int,
        default=1,
        help="Single-thread driving workers within the training CPU budget (default: 1)",
    )
    train.add_argument(
        "--evaluation-archive", type=Path, help="Retain every checked actor for offline diagnosis"
    )
    train.add_argument(
        "--mirror-augmentation",
        action="store_true",
        help="Reflect training sensors/actions; keep held-out episodes separate",
    )
    train.add_argument(
        "--readout-hidden", type=int, default=0, help="Optional nonlinear action readout width"
    )
    train.add_argument(
        "--learn-edge-gains",
        action="store_true",
        help="Learn positive gains on existing fly connections; preserve signs and pattern",
    )
    train.add_argument("--report", type=Path)
    train.add_argument(
        "--initialize-from", type=Path, help="Fine-tune a compatible driving checkpoint"
    )
    evaluation = subparsers.add_parser(
        "evaluate", help="Evaluate unassisted laps or fixed sections"
    )
    source = evaluation.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--teacher", action="store_true")
    evaluation.add_argument("--graph", type=Path)
    evaluation.add_argument("--runs", type=int, default=10)
    evaluation.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Neural rollout workers within the default 75% CPU budget (default: 1)",
    )
    evaluation.add_argument("--sections", action="store_true")
    evaluation.add_argument("--max-seconds", type=float, default=600)
    evaluation.add_argument("--report", type=Path)
    evaluation.add_argument("--teacher-plan", type=Path)
    evaluation.add_argument(
        "--target-speed-kmh", type=float, help="Cruise target for --teacher only"
    )
    evaluation.add_argument(
        "--braking-deceleration",
        type=float,
        help="Teacher braking target (m/s^2); requires --teacher and --target-speed-kmh",
    )
    watch = subparsers.add_parser("watch", help="Watch the racing teacher or a trained fly")
    watch_source = watch.add_mutually_exclusive_group()
    watch_source.add_argument(
        "--fly", action="store_true", help="Watch the best saved Shanghai fly"
    )
    watch_source.add_argument("--teacher", action="store_true", help="Watch the teacher (default)")
    watch_source.add_argument("--checkpoint", type=Path, help="Watch a particular trained fly")
    watch.add_argument("--teacher-plan", type=Path, help="Watch a particular racing teacher plan")
    watch.add_argument("--width", type=int, default=1440)
    watch.add_argument("--height", type=int, default=900)
    watch.add_argument("--frames", type=int)
    watch.add_argument("--headless", action="store_true")
    watch.add_argument("--screenshot", type=Path)
    teacher_view = subparsers.add_parser("teacher", help="Watch the optimized racing teacher")
    teacher_view.add_argument("--teacher-plan", type=Path)
    fly_view = subparsers.add_parser(
        "fly", help="Watch a fresh attempt by the best saved Shanghai fly"
    )
    fly_view.add_argument(
        "--checkpoint", type=Path, help="Override the automatic best-checkpoint selection"
    )
    for command in (teacher_view, fly_view):
        command.add_argument("--width", type=int, default=1440)
        command.add_argument("--height", type=int, default=900)
        command.add_argument("--frames", type=int)
        command.add_argument("--headless", action="store_true")
        command.add_argument("--screenshot", type=Path)
    search = subparsers.add_parser(
        "optimize-teacher", help="Experiment with racing lines and corner speeds"
    )
    search.add_argument("--output", type=Path, default=Path("artifacts/racing-teacher.npz"))
    search.add_argument("--resume", type=Path)
    search.add_argument(
        "--trials", type=int, default=32, help="Trial count; 0 continues until Ctrl+C"
    )
    search.add_argument("--line-iterations", type=int, default=500)
    search.add_argument("--seed", type=int, default=7)
    search.add_argument(
        "--visibility-distance",
        type=float,
        help="Constrain early line positioning to visible corners, up to 120 m",
    )
    for name, help_text in (
        ("check-controller", "Run checkpoint-1 acceptance checks on synthetic sensor inputs"),
        ("benchmark", "Measure controller-only CPU inference and update throughput"),
    ):
        diagnostic = subparsers.add_parser(name, help=help_text)
        diagnostic.add_argument("--graph", type=Path)
        diagnostic.add_argument("--seed", type=int, default=7)
        diagnostic.add_argument("--threads", type=int, default=1)
        diagnostic.add_argument("--report", type=Path)
        if name == "benchmark":
            diagnostic.add_argument("--iterations", type=int, default=200)

    ppo = subparsers.add_parser("train-ppo", help="Train/resume the fly with driving rewards")
    ppo.add_argument(
        "--timesteps", type=int, default=100_000, help="Additional environment decisions"
    )
    ppo.add_argument("--output", type=Path, help="Session directory (default artifacts/ppo)")
    ppo.add_argument(
        "--resume", type=Path, help="Resume a session's latest.json and saved settings"
    )
    ppo.add_argument("--cpu-percent", type=float, default=75)
    ppo.add_argument(
        "--evaluation-workers",
        type=int,
        default=1,
        help="Single-thread driving workers; may change on resume within the CPU budget",
    )
    ppo.add_argument(
        "--curriculum",
        choices=("sections", "recovery"),
        default=None,
        help="Select section or experimental recovery practice; resume keeps saved settings",
    )
    for flag, kind in (
        ("environments", int),
        ("rollout-steps", int),
        ("batch-size", int),
        ("update-epochs", int),
        ("learning-rate", float),
        ("evaluation-updates", int),
        ("seed", int),
        ("checkpoint-seconds", float),
        ("assistance-steps", int),
        ("clearance-weight", float),
        ("anchor-weight", float),
        ("initial-stage", int),
    ):
        ppo.add_argument("--" + flag, type=kind, default=None)

    args = parser.parse_args(argv)
    try:
        if args.command == "train-ppo":
            from flydriver.reinforcement import PPOConfig, train_ppo

            fresh = {
                key: getattr(args, key)
                for key in PPOConfig.__dataclass_fields__
                if key != "subprocess" and getattr(args, key) is not None
            }
            if args.resume is not None and fresh:
                raise ValueError("Resume restores PPO settings; omit fresh training options")
            result = train_ppo(
                timesteps=args.timesteps,
                output=args.output,
                resume=args.resume,
                cpu_percent=args.cpu_percent,
                evaluation_workers=args.evaluation_workers,
                config=PPOConfig(**fresh) if args.resume is None else None,
            )
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0
        if args.command in ("play", "watch", "teacher", "fly"):
            from flydriver.viewer import run_manual

            if args.command == "fly":
                options = {"checkpoint": args.checkpoint or best_checkpoint()}
            elif args.command == "teacher":
                from flydriver.racing import DEFAULT_RACING_PLAN

                options = {"teacher_plan": args.teacher_plan or DEFAULT_RACING_PLAN}
            elif args.command == "watch":
                from flydriver.racing import DEFAULT_RACING_PLAN

                if args.fly or args.checkpoint is not None:
                    if args.teacher_plan is not None:
                        raise ValueError("--teacher-plan cannot be combined with a fly checkpoint")
                    options = {"checkpoint": args.checkpoint or best_checkpoint()}
                else:
                    options = {"teacher_plan": args.teacher_plan or DEFAULT_RACING_PLAN}
            else:
                options = {"raw_inputs": args.raw_inputs, "probe": args.probe}
            run_manual(
                width=args.width,
                height=args.height,
                headless=args.headless,
                frames=args.frames,
                screenshot=args.screenshot,
                **options,
            )
            return 0
        if args.command == "prepare-data":
            from flydriver.prepare import prepare_data

            output = args.output or Path(f"data/processed/flywire783-{args.neurons}.npz")
            graph = prepare_data(output, args.cache_dir, count=args.neurons, offline=args.offline)
            result = {**graph.summary(), "output": str(output)}
        elif args.command == "optimize-teacher":
            from flydriver.racing import optimize_teacher

            result = optimize_teacher(
                args.output,
                trials=args.trials,
                seed=args.seed,
                resume=args.resume,
                line_iterations=args.line_iterations,
                visibility_distance=args.visibility_distance,
            )
        else:
            from flydriver.graph import DEFAULT_GRAPH_PATH, load_graph

            graph = load_graph(args.graph or DEFAULT_GRAPH_PATH)
            if args.command in ("collect-demos", "train", "evaluate"):
                from flydriver.learning import (
                    collect_demonstrations,
                    evaluate,
                    train_imitation,
                    write_report,
                )
                from flydriver.track import Track

                driving_track = Track.shanghai()

                if args.command in ("collect-demos", "evaluate"):
                    from flydriver.racing import DEFAULT_RACING_PLAN

                    if args.braking_deceleration is not None and (
                        args.target_speed_kmh is None
                        or args.teacher_plan is not None
                        or (args.command == "evaluate" and not args.teacher)
                    ):
                        raise ValueError(
                            "--braking-deceleration requires a centerline teacher with "
                            "--target-speed-kmh, without --teacher-plan"
                        )
                    if (
                        args.teacher_plan is None
                        and args.target_speed_kmh is None
                        and (args.command == "collect-demos" or args.teacher)
                        and DEFAULT_RACING_PLAN.is_file()
                    ):
                        args.teacher_plan = DEFAULT_RACING_PLAN

                if args.command == "collect-demos":
                    from flydriver.teacher import TeacherConfig

                    result = collect_demonstrations(
                        args.output,
                        graph,
                        seed=args.seed,
                        laps=args.laps,
                        sections=args.sections,
                        teacher_config=TeacherConfig(
                            max_speed=(
                                86.4 if args.target_speed_kmh is None else args.target_speed_kmh
                            )
                            / 3.6,
                            **(
                                {"braking_deceleration": args.braking_deceleration}
                                if args.braking_deceleration is not None
                                else {}
                            ),
                        )
                        if args.teacher_plan is None or args.target_speed_kmh is not None
                        else None,
                        teacher_plan=args.teacher_plan,
                        track=driving_track,
                        rollout_checkpoint=args.rollout_checkpoint,
                        policy_probability=args.policy_probability,
                        standing_starts=args.standing_starts,
                        policy_laps=args.policy_laps,
                        policy_lap_seconds=args.policy_lap_seconds,
                    )
                elif args.command == "train":
                    from flydriver.best_policy import BestPolicyStore
                    from flydriver.resources import available_cpu_count, training_thread_count

                    training_threads = training_thread_count(
                        cpu_percent=args.cpu_percent, threads=args.threads
                    )
                    print(
                        f"CPU training pool: {training_threads}/{available_cpu_count()} "
                        "logical CPUs; "
                        f"driving checks use {args.evaluation_workers} single-thread workers",
                        file=sys.stderr,
                    )
                    store = (
                        BestPolicyStore(graph) if graph.graph_id == load_graph().graph_id else None
                    )
                    with store.training_session() if store else nullcontext(None) as best:
                        initializer = args.initialize_from or (
                            best.checkpoint if args.data is None and best is not None else None
                        )
                        if best is not None:
                            print(
                                f"Global training epochs {best.state['epochs_trained'] + 1}–"
                                f"{best.state['epochs_trained'] + args.epochs}; "
                                f"best saved epoch {best.state['selected_global_epoch']}",
                                file=sys.stderr,
                            )
                        result = train_imitation(
                            args.data or DEFAULT_TRAINING_DATA,
                            args.output,
                            graph,
                            seed=args.seed,
                            epochs=args.epochs,
                            batch_size=args.batch_size,
                            learning_rate=args.learning_rate,
                            initial_checkpoint=initializer,
                            steering_weight=args.steering_weight,
                            learn_edge_gains=args.learn_edge_gains,
                            readout_hidden=args.readout_hidden,
                            track=driving_track,
                            driving_selection=args.driving_selection,
                            evaluation_interval=args.evaluation_interval,
                            evaluation_archive=args.evaluation_archive,
                            evaluation_workers=args.evaluation_workers,
                            mirror_augmentation=args.mirror_augmentation,
                            best_policy_store=best,
                            threads=training_threads,
                            teacher_mix=args.teacher_mix,
                        )
                else:
                    from flydriver.resources import training_thread_count
                    from flydriver.teacher import TeacherConfig

                    if args.workers > training_thread_count():
                        raise ValueError("Evaluation workers must fit the default 75% CPU budget")

                    result = evaluate(
                        graph,
                        args.checkpoint or (None if args.teacher else best_checkpoint(graph)),
                        teacher=args.teacher,
                        runs=args.runs,
                        sections=args.sections,
                        max_seconds=args.max_seconds,
                        teacher_plan=args.teacher_plan,
                        workers=args.workers,
                        track=driving_track,
                        teacher_config=TeacherConfig(
                            max_speed=args.target_speed_kmh / 3.6,
                            **(
                                {"braking_deceleration": args.braking_deceleration}
                                if args.braking_deceleration is not None
                                else {}
                            ),
                        )
                        if args.target_speed_kmh is not None
                        else None,
                    )
                if args.report:
                    write_report(args.report, result)
            elif args.command == "graph-info":
                result = {**graph.summary(), "provenance": graph.provenance}
            else:
                from flydriver.diagnostics import benchmark_controller, check_controller

                options = {"seed": args.seed, "threads": args.threads}
                if args.command == "check-controller":
                    result = {"graph": graph.summary(), **check_controller(graph, **options)}
                else:
                    result = benchmark_controller(graph, iterations=args.iterations, **options)
                if args.report:
                    args.report.parent.mkdir(parents=True, exist_ok=True)
                    args.report.write_text(
                        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                    )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("passed", True) else 1
    except (OSError, ValueError, RuntimeError) as error:
        print(f"flydriver: {error}", file=sys.stderr)
        return 1
