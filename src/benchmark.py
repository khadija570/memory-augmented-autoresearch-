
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

        self.save_progress()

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

        if self.started is None:

            return 0.0

        return (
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
            "protocol_id": self.config["protocol_id"],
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
                        "run_index": task["run_index"],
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

                    self.status = "completed_with_incomplete_runs"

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
