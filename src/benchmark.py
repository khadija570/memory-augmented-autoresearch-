
import json
import time
import uuid

from copy import deepcopy
from pathlib import Path
from datetime import datetime, timezone

from src.benchmark_config import (
    load_benchmark_config
)

from src.benchmark_session import (
    BenchmarkSession,
    BASELINE_LOSS,
    save_json
)

from src.evaluation_metrics import (
    aggregate_run_metrics
)

from src.benchmark_recovery import (
    inspect_benchmark
)


class BenchmarkRunner:

    def __init__(
        self,
        config_path="configs/benchmark.json",
        output_root="results/benchmark",
        methods=None,
        runs_per_method=None,
        experiments_per_run=None,
        baseline_loss=BASELINE_LOSS
    ):

        self.config_path = config_path

        self.config = load_benchmark_config(
            config_path
        )

        settings = self.config["benchmark"]

        self.methods = list(
            self.config["methods"]
            if methods is None
            else methods
        )

        self.runs_per_method = (
            settings["runs_per_method"]
            if runs_per_method is None
            else runs_per_method
        )

        self.experiments_per_run = (
            settings["experiments_per_run"]
            if experiments_per_run is None
            else experiments_per_run
        )

        self.baseline_loss = baseline_loss

        self.validate_execution_settings()

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S")

        self.benchmark_id = (
            f"{timestamp}_{uuid.uuid4().hex[:8]}"
        )

        self.benchmark_dir = (
            Path(output_root)
            / f"benchmark_{self.benchmark_id}"
        )

        self.benchmark_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        self.results = {
            method: []
            for method in self.methods
        }

        self.session_errors = []

        self.started = None

        self.status = "initialized"

        self.execution_plan = (
            self.build_execution_plan()
        )

        # Recovery attributes

        self.archived_attempts = []

        self.previous_elapsed_seconds = 0.0

        self.save_progress()

    @classmethod
    def resume(
        cls,
        benchmark_dir,
        config_path="configs/benchmark.json"
    ):
        """
        Recover an existing benchmark without
        repeating previously completed sessions.
        """

        state = inspect_benchmark(
            benchmark_dir
        )

        current_config = load_benchmark_config(
            config_path
        )

        if current_config != state["config"]:

            raise ValueError(
                "Current configuration differs "
                "from the saved benchmark protocol"
            )

        # Restore the runner without creating
        # a new benchmark directory.

        runner = cls.__new__(cls)

        runner.config_path = config_path

        runner.config = current_config

        runner.benchmark_dir = Path(
            benchmark_dir
        )

        runner.benchmark_id = (
            runner.benchmark_dir.name
            .removeprefix("benchmark_")
        )

        settings = state["settings"]

        runner.methods = settings["methods"]

        runner.runs_per_method = settings[
            "runs_per_method"
        ]

        runner.experiments_per_run = settings[
            "experiments_per_run"
        ]

        runner.baseline_loss = settings[
            "baseline_loss"
        ]

        runner.execution_plan = state[
            "execution_plan"
        ]

        runner.results = state[
            "completed_results"
        ]

        runner.archived_attempts = state[
            "archived_attempts"
        ]

        with open(
            runner.benchmark_dir
            / "session_errors.json",
            encoding="utf-8"
        ) as f:

            runner.session_errors = json.load(f)

        with open(
            runner.benchmark_dir
            / "progress.json",
            encoding="utf-8"
        ) as f:

            previous_progress = json.load(f)

        runner.previous_elapsed_seconds = (
            previous_progress.get(
                "total_elapsed_seconds", 0.0
            )
        )

        runner.started = None

        runner.status = "initialized"

        runner.validate_execution_settings()

        print("\n" + "=" * 60)

        print("BENCHMARK RECOVERED")

        print("Benchmark ID:", runner.benchmark_id)

        print(
            "Completed sessions:",
            state["completed_sessions"]
        )

        print(
            "Pending sessions:",
            state["pending_sessions"]
        )

        print(
            "Archived attempts:",
            len(runner.archived_attempts)
        )

        print("=" * 60)

        return runner

    def validate_execution_settings(self):

        if not self.methods:

            raise ValueError(
                "No research methods selected"
            )

        if len(self.methods) != len(
            set(self.methods)
        ):

            raise ValueError(
                "Duplicate research methods"
            )

        for method in self.methods:

            if method not in self.config["methods"]:

                raise ValueError(
                    f"Unsupported method: {method}"
                )

        settings = self.config["benchmark"]

        if (
            type(self.runs_per_method) is not int
            or not 1 <= self.runs_per_method
            <= settings["runs_per_method"]
        ):

            raise ValueError(
                "Invalid number of independent runs"
            )

        if (
            type(self.experiments_per_run) is not int
            or not 1 <= self.experiments_per_run
            <= settings["experiments_per_run"]
        ):

            raise ValueError(
                "Invalid experiment budget"
            )

    def build_execution_plan(self):
        """
        Interleave research methods across rounds.
        """

        plan = []

        for run_index in range(
            1,
            self.runs_per_method + 1
        ):

            for method in self.methods:

                plan.append({
                    "method": method,
                    "run_index": run_index,
                    "experiment_budget":
                        self.experiments_per_run
                })

        return plan

    def get_elapsed_seconds(self):
        """
        Include elapsed time from previous
        benchmark executions.
        """

        previous = self.previous_elapsed_seconds

        if self.started is None:

            return previous

        return previous + (
            time.perf_counter()
            - self.started
        )

    def execute_session(self, task):
        """
        Execute one independent research session.
        """

        session = BenchmarkSession(
            method=task["method"],
            run_index=task["run_index"],
            config_path=self.config_path,
            output_root=str(
                self.benchmark_dir / "sessions"
            ),
            baseline_loss=self.baseline_loss,
            experiment_budget=task[
                "experiment_budget"
            ]
        )

        metrics = session.run()

        metrics["session_directory"] = str(
            session.run_dir
        )

        return metrics

    def aggregate_results(self):
        """
        Aggregate results separately for each method.
        """

        comparison = {}

        for method in self.methods:

            runs = self.results[method]

            # Only normally completed sessions
            # enter the primary comparison.

            eligible_runs = [
                run for run in runs
                if (
                    run.get("status") == "completed"
                    and run.get("budget_completed")
                )
            ]

            summary = aggregate_run_metrics(
                eligible_runs,
                completed_only=True
            )

            summary["planned_runs"] = (
                self.runs_per_method
            )

            summary["recorded_runs"] = len(runs)

            summary["completed_runs"] = len(
                eligible_runs
            )

            summary["incomplete_runs"] = (
                len(runs) - len(eligible_runs)
            )

            summary["session_errors"] = sum(
                error["method"] == method
                for error in self.session_errors
            )

            summary["completion_rate_pct"] = (
                100 * len(eligible_runs)
                / self.runs_per_method
            )

            summary["all_recorded_runs"] = (
                aggregate_run_metrics(
                    runs,
                    completed_only=False
                )
            )

            comparison[method] = summary

        return comparison

    def get_progress(self):

        recorded_sessions = sum(
            len(runs)
            for runs in self.results.values()
        )

        completed_sessions = sum(
            run.get("status") == "completed"
            and run.get("budget_completed", False)
            for runs in self.results.values()
            for run in runs
        )

        attempted_experiments = sum(
            run.get("completed_experiments", 0)
            for runs in self.results.values()
            for run in runs
        )

        successful_experiments = sum(
            run.get("successful_experiments", 0)
            for runs in self.results.values()
            for run in runs
        )

        return {
            "benchmark_id": self.benchmark_id,

            "protocol_id":
                self.config["protocol_id"],

            "status": self.status,

            "planned_sessions":
                len(self.execution_plan),

            "recorded_sessions":
                recorded_sessions,

            "completed_sessions":
                completed_sessions,

            "incomplete_sessions":
                recorded_sessions - completed_sessions,

            "session_errors":
                len(self.session_errors),

            "planned_experiments": (
                len(self.execution_plan)
                * self.experiments_per_run
            ),

            "attempted_experiments":
                attempted_experiments,

            "successful_experiments":
                successful_experiments,

            "total_elapsed_seconds":
                self.get_elapsed_seconds()
        }

    def save_progress(self):

        save_json(
            self.benchmark_dir / "execution_plan.json",
            self.execution_plan
        )

        save_json(
            self.benchmark_dir / "benchmark_config.json",
            self.config
        )

        save_json(
            self.benchmark_dir / "effective_settings.json",
            {
                "methods": self.methods,

                "runs_per_method":
                    self.runs_per_method,

                "experiments_per_run":
                    self.experiments_per_run,

                "baseline_loss":
                    self.baseline_loss
            }
        )

        save_json(
            self.benchmark_dir / "run_results.json",
            self.results
        )

        save_json(
            self.benchmark_dir / "session_errors.json",
            self.session_errors
        )

        save_json(
            self.benchmark_dir / "comparison.json",
            self.aggregate_results()
        )

        save_json(
            self.benchmark_dir / "progress.json",
            self.get_progress()
        )

        # Preserve interrupted and incomplete
        # attempts for later auditing.

        save_json(
            self.benchmark_dir
            / "archived_attempts.json",
            self.archived_attempts
        )

    def print_comparison(self):

        comparison = self.aggregate_results()

        print("\n" + "=" * 60)

        print("BENCHMARK COMPARISON")

        print("=" * 60)

        for method, summary in comparison.items():

            metrics = summary["metrics"]

            loss = metrics[
                "best_validation_loss"
            ]

            improvement = metrics[
                "relative_improvement_pct"
            ]

            auc = metrics[
                "normalized_convergence_auc"
            ]

            print("\nMethod:", method)

            print(
                "Completed runs:",
                summary["completed_runs"],
                "/",
                self.runs_per_method
            )

            print(
                "Mean best loss:",
                loss["mean"]
            )

            print(
                "Loss standard deviation:",
                loss["std"]
            )

            print(
                "Mean improvement (%):",
                improvement["mean"]
            )

            print(
                "Mean normalized AUC:",
                auc["mean"]
            )

        print("\nResults:", self.benchmark_dir)

    def run(self):

        if self.status != "initialized":

            raise RuntimeError(
                "Benchmark already started"
            )

        self.started = time.perf_counter()

        self.status = "running"

        print("\n" + "=" * 60)

        print("AUTONOMOUS RESEARCH BENCHMARK")

        print("Benchmark ID:", self.benchmark_id)

        print("Methods:", self.methods)

        print(
            "Planned sessions:",
            len(self.execution_plan)
        )

        print(
            "Experiments per session:",
            self.experiments_per_run
        )

        print("=" * 60)

        try:

            self.save_progress()

            for index, task in enumerate(
                self.execution_plan,
                start=1
            ):

                # Skip sessions already completed
                # before benchmark recovery.

                already_completed = any(
                    record["run_index"]
                    == task["run_index"]
                    and record.get("status")
                    == "completed"
                    and record.get("budget_completed")
                    for record in self.results[
                        task["method"]
                    ]
                )

                if already_completed:

                    print(
                        "Skipping completed session:",
                        task["method"],
                        task["run_index"]
                    )

                    continue

                print("\n" + "-" * 60)

                print(
                    f"Session {index}/"
                    f"{len(self.execution_plan)}"
                )

                print("Method:", task["method"])

                print(
                    "Run index:",
                    task["run_index"]
                )

                try:

                    metrics = self.execute_session(
                        task
                    )

                except Exception as exc:

                    self.session_errors.append({
                        "method": task["method"],

                        "run_index":
                            task["run_index"],

                        "error_type":
                            type(exc).__name__,

                        "reason": str(exc)
                    })

                    self.status = "error"

                    # Stop on unexpected errors.
                    # Do not hide programming bugs.

                    raise

                self.results[
                    task["method"]
                ].append(
                    deepcopy(metrics)
                )

                self.save_progress()

                if metrics.get("status") == "interrupted":

                    self.status = "interrupted"

                    break

            if self.status == "running":

                progress = self.get_progress()

                if (
                    progress["completed_sessions"]
                    == progress["planned_sessions"]
                ):

                    self.status = "completed"

                else:

                    self.status = (
                        "completed_with_incomplete_runs"
                    )

        except KeyboardInterrupt:

            self.status = "interrupted"

        except Exception:

            self.status = "error"

            raise

        finally:

            self.save_progress()

        self.print_comparison()

        return {
            "progress": self.get_progress(),

            "comparison": self.aggregate_results(),

            "results": deepcopy(self.results)
        }
