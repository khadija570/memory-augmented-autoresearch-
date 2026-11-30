
import json

from pathlib import Path
from copy import deepcopy


def load_json(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing recovery file: {path}"
        )

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def task_key(task):
    """
    Unique identity of a planned research session.
    """

    return (
        task["method"],
        task["run_index"]
    )


def is_completed_session(metrics, task):
    """
    Check whether a session completed its
    assigned experimental budget.
    """

    return (
        task_key(metrics) == task_key(task)
        and metrics.get("status") == "completed"
        and metrics.get("budget_completed") is True
        and metrics.get("experiment_budget")
        == task["experiment_budget"]
        and metrics.get("completed_experiments")
        == task["experiment_budget"]
    )


def inspect_benchmark(benchmark_dir):
    """
    Inspect saved benchmark results without
    modifying the original files.
    """

    benchmark_dir = Path(benchmark_dir)

    plan = load_json(
        benchmark_dir / "execution_plan.json"
    )

    config = load_json(
        benchmark_dir / "benchmark_config.json"
    )

    settings = load_json(
        benchmark_dir / "effective_settings.json"
    )

    recorded_results = load_json(
        benchmark_dir / "run_results.json"
    )

    planned_tasks = {
        task_key(task): task
        for task in plan
    }

    if len(planned_tasks) != len(plan):
        raise ValueError(
            "Duplicate tasks in execution plan"
        )

    candidates = {
        key: {}
        for key in planned_tasks
    }

    def register(metrics, source):

        key = task_key(metrics)

        if key not in planned_tasks:
            raise ValueError(
                f"Unexpected session: {key}"
            )

        if (
            metrics.get("protocol_id")
            != config["protocol_id"]
        ):
            raise ValueError(
                f"Protocol mismatch: {key}"
            )

        if (
            metrics.get("baseline_loss")
            != settings["baseline_loss"]
        ):
            raise ValueError(
                f"Baseline mismatch: {key}"
            )

        if (
            metrics.get("experiment_budget")
            != planned_tasks[key]["experiment_budget"]
        ):
            raise ValueError(
                f"Experiment budget mismatch: {key}"
            )

        run_id = metrics.get("run_id")

        if not run_id:
            raise ValueError(
                f"Missing run ID: {key}"
            )

        record = deepcopy(metrics)

        record["recovery_source"] = str(source)

        previous = candidates[key].get(run_id)

        # Prefer completed records over
        # earlier intermediate checkpoints.

        if previous is not None:

            if is_completed_session(
                previous,
                planned_tasks[key]
            ):
                return

        candidates[key][run_id] = record

    # Recover globally registered sessions.

    for method, runs in recorded_results.items():

        for metrics in runs:

            if metrics["method"] != method:
                raise ValueError(
                    "Method mismatch in saved results"
                )

            register(
                metrics,
                benchmark_dir / "run_results.json"
            )

    # Recover session-level checkpoints.
    # A session may have finished just before
    # the global benchmark was interrupted.

    sessions_dir = benchmark_dir / "sessions"

    for path in sessions_dir.glob("*/*/metrics.json"):

        metrics = load_json(path)

        metrics["session_directory"] = str(
            path.parent
        )

        register(metrics, path)

    completed_results = {
        method: []
        for method in settings["methods"]
    }

    archived_attempts = []

    pending_tasks = []

    for task in plan:

        key = task_key(task)

        records = list(
            candidates[key].values()
        )

        completed = [
            record
            for record in records
            if is_completed_session(record, task)
        ]

        # Never select the best result among
        # multiple completed attempts.

        if len(completed) > 1:

            raise ValueError(
                f"Multiple completed sessions "
                f"for task {key}. "
                "Manual review required."
            )

        if completed:

            completed_results[
                task["method"]
            ].append(completed[0])

        else:

            pending_tasks.append(
                deepcopy(task)
            )

        for record in records:

            if not is_completed_session(
                record,
                task
            ):

                archived_attempts.append(record)

    completed_count = sum(
        len(runs)
        for runs in completed_results.values()
    )

    return {
        "benchmark_directory": str(
            benchmark_dir
        ),
        "config": config,
        "settings": settings,
        "execution_plan": plan,
        "completed_results": completed_results,
        "archived_attempts": archived_attempts,
        "pending_tasks": pending_tasks,
        "planned_sessions": len(plan),
        "completed_sessions": completed_count,
        "pending_sessions": len(pending_tasks)
    }
