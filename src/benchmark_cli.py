
import argparse
import json
import sys

from src.benchmark_config import (
    load_benchmark_config
)

from src.benchmark import BenchmarkRunner

from src.benchmark_recovery import (
    inspect_benchmark
)


def print_json(data):

    print(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        )
    )


def add_execution_arguments(parser):
    """
    Arguments shared by plan and run commands.
    """

    parser.add_argument(
        "--config",
        default="configs/benchmark.json",
        help="Path to benchmark configuration"
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[
            "random_search",
            "standard_agent",
            "memory_augmented"
        ],
        default=None,
        help="Research methods to execute"
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Independent runs per method"
    )

    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Experiments per research session"
    )


def build_parser():
    """
    Create the command-line interface.
    """

    parser = argparse.ArgumentParser(
        prog="benchmark_cli",
        description=(
            "Memory-Augmented Autoresearch "
            "Benchmark Framework"
        )
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # COMMAND 1: PLAN

    plan_parser = subparsers.add_parser(
        "plan",
        help="Preview the benchmark workload"
    )

    add_execution_arguments(plan_parser)

    # COMMAND 2: RUN

    run_parser = subparsers.add_parser(
        "run",
        help="Launch a new benchmark"
    )

    add_execution_arguments(run_parser)

    run_parser.add_argument(
        "--output-root",
        default="results/benchmark",
        help="Directory for benchmark results"
    )

    run_parser.add_argument(
        "--confirm",
        action="store_true",
        help="Confirm execution of real experiments"
    )

    # COMMAND 3: INSPECT

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect a saved benchmark"
    )

    inspect_parser.add_argument(
        "--benchmark-dir",
        required=True,
        help="Existing benchmark directory"
    )

    # COMMAND 4: RESUME

    resume_parser = subparsers.add_parser(
        "resume",
        help="Resume an existing benchmark"
    )

    resume_parser.add_argument(
        "--benchmark-dir",
        required=True,
        help="Existing benchmark directory"
    )

    resume_parser.add_argument(
        "--config",
        default="configs/benchmark.json",
        help="Path to original benchmark configuration"
    )

    resume_parser.add_argument(
        "--confirm",
        action="store_true",
        help="Confirm benchmark recovery"
    )

    return parser


def resolve_execution_settings(args):
    """
    Resolve CLI overrides against the
    benchmark configuration.
    """

    config = load_benchmark_config(
        args.config
    )

    settings = config["benchmark"]

    methods = (
        config["methods"]
        if args.methods is None
        else args.methods
    )

    runs = (
        settings["runs_per_method"]
        if args.runs is None
        else args.runs
    )

    budget = (
        settings["experiments_per_run"]
        if args.budget is None
        else args.budget
    )

    if not methods:

        raise ValueError(
            "No research methods selected"
        )

    if len(methods) != len(set(methods)):

        raise ValueError(
            "Duplicate research methods"
        )

    for method in methods:

        if method not in config["methods"]:

            raise ValueError(
                f"Unsupported method: {method}"
            )

    if not (
        1 <= runs
        <= settings["runs_per_method"]
    ):

        raise ValueError(
            "Invalid number of runs"
        )

    if not (
        1 <= budget
        <= settings["experiments_per_run"]
    ):

        raise ValueError(
            "Invalid experiment budget"
        )

    return config, methods, runs, budget


def create_plan(args):
    """
    Preview a benchmark without creating
    directories or initializing agents.
    """

    config, methods, runs, budget = (
        resolve_execution_settings(args)
    )

    execution_plan = []

    for run_index in range(1, runs + 1):

        for method in methods:

            execution_plan.append({
                "method": method,
                "run_index": run_index,
                "experiment_budget": budget
            })

    total_sessions = len(execution_plan)

    total_experiments = (
        total_sessions * budget
    )

    llm_methods = [
        method
        for method in methods
        if method != "random_search"
    ]

    nominal_llm_proposals = (
        len(llm_methods)
        * runs
        * budget
    )

    maximum_proposal_attempts = (
        nominal_llm_proposals
        * config["benchmark"][
            "max_proposal_attempts"
        ]
    )

    return {
        "protocol_id":
            config["protocol_id"],

        "research_model":
            config["research_model"],

        "methods": methods,

        "runs_per_method": runs,

        "experiments_per_run": budget,

        "total_sessions": total_sessions,

        "total_experiments":
            total_experiments,

        "training_steps_per_experiment":
            config["training"]["max_steps"],

        "nominal_llm_proposals":
            nominal_llm_proposals,

        "maximum_llm_proposal_attempts":
            maximum_proposal_attempts,

        "execution_plan": execution_plan
    }


def handle_plan(args):

    plan = create_plan(args)

    print("\nBENCHMARK EXECUTION PLAN")

    print_json(plan)

    print(
        "\nPreview only. "
        "No experiments executed."
    )

    return 0


def handle_run(args):

    plan = create_plan(args)

    print("\nREQUESTED BENCHMARK")

    print_json(plan)

    if not args.confirm:

        print(
            "\nExecution not started."
        )

        print(
            "Add --confirm to launch "
            "real experiments."
        )

        return 0

    runner = BenchmarkRunner(
        config_path=args.config,
        output_root=args.output_root,
        methods=args.methods,
        runs_per_method=args.runs,
        experiments_per_run=args.budget
    )

    result = runner.run()

    print("\nFINAL BENCHMARK PROGRESS")

    print_json(result["progress"])

    return (
        0
        if result["progress"]["status"]
        == "completed"
        else 2
    )


def handle_inspect(args):

    state = inspect_benchmark(
        args.benchmark_dir
    )

    summary = {
        "benchmark_directory":
            state["benchmark_directory"],

        "planned_sessions":
            state["planned_sessions"],

        "completed_sessions":
            state["completed_sessions"],

        "pending_sessions":
            state["pending_sessions"],

        "archived_attempts":
            len(state["archived_attempts"]),

        "pending_tasks":
            state["pending_tasks"]
    }

    print("\nBENCHMARK RECOVERY STATUS")

    print_json(summary)

    return 0


def handle_resume(args):

    state = inspect_benchmark(
        args.benchmark_dir
    )

    print("\nRECOVERY PLAN")

    print_json({
        "completed_sessions":
            state["completed_sessions"],

        "pending_sessions":
            state["pending_sessions"],

        "archived_attempts":
            len(state["archived_attempts"]),

        "pending_tasks":
            state["pending_tasks"]
    })

    if state["pending_sessions"] == 0:

        print(
            "\nBenchmark already completed."
        )

        return 0

    # Do not automatically replace sessions
    # that exhausted their proposal budget
    # or stopped because of programming errors.

    blocked_attempts = [
        attempt
        for attempt in state["archived_attempts"]
        if attempt.get("status") not in (
            "running",
            "initialized",
            "interrupted"
        )
    ]

    if blocked_attempts:

        print(
            "\nRecovery blocked: incomplete or "
            "failed sessions require manual review."
        )

        return 2

    if not args.confirm:

        print(
            "\nRecovery not started."
        )

        print(
            "Add --confirm to execute "
            "the remaining sessions."
        )

        return 0

    runner = BenchmarkRunner.resume(
        benchmark_dir=args.benchmark_dir,
        config_path=args.config
    )

    result = runner.run()

    print("\nFINAL RECOVERY PROGRESS")

    print_json(result["progress"])

    return (
        0
        if result["progress"]["status"]
        == "completed"
        else 2
    )


def main(argv=None):

    parser = build_parser()

    args = parser.parse_args(argv)

    handlers = {
        "plan": handle_plan,
        "run": handle_run,
        "inspect": handle_inspect,
        "resume": handle_resume
    }

    try:

        return handlers[args.command](args)

    except (ValueError, FileNotFoundError) as exc:

        print(
            f"ERROR: {exc}",
            file=sys.stderr
        )

        return 1

    except KeyboardInterrupt:

        print("\nExecution interrupted.")

        return 130


if __name__ == "__main__":

    sys.exit(main())
