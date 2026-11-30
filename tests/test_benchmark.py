
import json
import math

from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.benchmark import BenchmarkRunner


def fake_session(task):

    method_losses = {
        "random_search": 1.92,
        "standard_agent": 1.90,
        "memory_augmented": 1.85
    }

    method = task["method"]

    run_index = task["run_index"]

    budget = task["experiment_budget"]

    loss = (
        method_losses[method]
        + 0.01 * (run_index - 1)
    )

    return {
        "method": method,
        "run_index": run_index,
        "status": "completed",
        "budget_completed": True,
        "experiment_budget": budget,
        "completed_experiments": budget,
        "successful_experiments": budget,
        "failed_experiments": 0,
        "best_validation_loss": loss,
        "relative_improvement_pct": (
            (2.002828299999237 - loss)
            / 2.002828299999237
        ) * 100,
        "normalized_convergence_auc": loss + 0.02,
        "experiments_to_best": 1,
        "total_tokens": (
            0 if method == "random_search"
            else 1000
        ),
        "duplicate_proposals": 0,
        "invalid_proposals": 0,
        "operational_failures": 0
    }


def fake_incomplete_session(task):

    result = fake_session(task)

    if (
        task["method"] == "standard_agent"
        and task["run_index"] == 1
    ):

        result["status"] = "incomplete"

        result["budget_completed"] = False

        result["completed_experiments"] = 1

        result["successful_experiments"] = 1

        result["operational_failures"] = 3

    return result


def test_benchmark():

    with TemporaryDirectory() as directory:

        # TEST 1: Full benchmark workload

        runner = BenchmarkRunner(
            output_root=directory
        )

        assert len(
            runner.execution_plan
        ) == 9

        assert runner.get_progress()[
            "planned_experiments"
        ] == 90

        print("PASS: Full benchmark workload")

        # TEST 2: Interleaved execution order

        expected = [
            ("random_search", 1),
            ("standard_agent", 1),
            ("memory_augmented", 1),
            ("random_search", 2),
            ("standard_agent", 2),
            ("memory_augmented", 2),
            ("random_search", 3),
            ("standard_agent", 3),
            ("memory_augmented", 3)
        ]

        actual = [
            (
                task["method"],
                task["run_index"]
            )
            for task in runner.execution_plan
        ]

        assert actual == expected

        print("PASS: Interleaved execution order")

        # TEST 3: Complete benchmark execution

        with patch.object(
            runner,
            "execute_session",
            side_effect=fake_session
        ) as mocked_session:

            result = runner.run()

            assert mocked_session.call_count == 9

        assert runner.status == "completed"

        assert result["progress"][
            "completed_sessions"
        ] == 9

        assert result["progress"][
            "successful_experiments"
        ] == 90

        print("PASS: Complete benchmark execution")

        # TEST 4: Statistical aggregation

        comparison = result["comparison"]

        expected_means = {
            "random_search": 1.93,
            "standard_agent": 1.91,
            "memory_augmented": 1.86
        }

        for method, expected_mean in (
            expected_means.items()
        ):

            summary = comparison[method]

            loss = summary["metrics"][
                "best_validation_loss"
            ]

            assert summary["completed_runs"] == 3

            assert loss["n"] == 3

            assert math.isclose(
                loss["mean"],
                expected_mean
            )

            assert math.isclose(
                loss["std"],
                0.01
            )

        print("PASS: Statistical aggregation")

        # TEST 5: Global result persistence

        expected_files = [
            "execution_plan.json",
            "benchmark_config.json",
            "effective_settings.json",
            "run_results.json",
            "session_errors.json",
            "comparison.json",
            "progress.json"
        ]

        for filename in expected_files:

            assert (
                runner.benchmark_dir / filename
            ).is_file()

        with open(
            runner.benchmark_dir / "progress.json",
            encoding="utf-8"
        ) as f:

            progress = json.load(f)

        assert progress["status"] == "completed"

        print("PASS: Global result persistence")

        # TEST 6: Reduced smoke-test benchmark

        small = BenchmarkRunner(
            output_root=directory,
            runs_per_method=1,
            experiments_per_run=2
        )

        assert len(small.execution_plan) == 3

        assert small.get_progress()[
            "planned_experiments"
        ] == 6

        print("PASS: Reduced benchmark configuration")

        # TEST 7: Method selection

        random_only = BenchmarkRunner(
            output_root=directory,
            methods=["random_search"],
            runs_per_method=1,
            experiments_per_run=2
        )

        assert len(
            random_only.execution_plan
        ) == 1

        print("PASS: Research method selection")

        # TEST 8: Incomplete session handling

        incomplete = BenchmarkRunner(
            output_root=directory,
            runs_per_method=2,
            experiments_per_run=3
        )

        with patch.object(
            incomplete,
            "execute_session",
            side_effect=fake_incomplete_session
        ):

            result = incomplete.run()

        assert incomplete.status == (
            "completed_with_incomplete_runs"
        )

        standard = result["comparison"][
            "standard_agent"
        ]

        assert standard["completed_runs"] == 1

        assert standard["incomplete_runs"] == 1

        assert standard["completion_rate_pct"] == 50.0

        assert standard["metrics"][
            "best_validation_loss"
        ]["n"] == 1

        assert standard["all_recorded_runs"][
            "metrics"
        ]["best_validation_loss"]["n"] == 2

        print("PASS: Incomplete sessions reported")

        # TEST 9: Invalid settings rejected

        try:

            BenchmarkRunner(
                output_root=directory,
                runs_per_method=0
            )

        except ValueError:

            pass

        else:

            raise AssertionError(
                "Invalid run count accepted"
            )

        print("PASS: Invalid settings rejected")

        # TEST 10: Independent benchmarks

        assert (
            runner.benchmark_dir
            != small.benchmark_dir
        )

        print("PASS: Independent benchmark isolation")

        # TEST 11: Unexpected errors preserved

        failed = BenchmarkRunner(
            output_root=directory,
            runs_per_method=1,
            experiments_per_run=1
        )

        with patch.object(
            failed,
            "execute_session",
            side_effect=RuntimeError(
                "Unexpected programming error"
            )
        ):

            try:

                failed.run()

            except RuntimeError:

                pass

            else:

                raise AssertionError(
                    "Unexpected error was hidden"
                )

        assert failed.status == "error"

        assert len(failed.session_errors) == 1

        assert (
            failed.benchmark_dir
            / "session_errors.json"
        ).is_file()

        print("PASS: Unexpected errors preserved")

        # TEST 12: Interrupted session stops benchmark

        interrupted = BenchmarkRunner(
            output_root=directory,
            runs_per_method=1,
            experiments_per_run=2
        )

        def fake_interrupted(task):

            result = fake_session(task)

            result["status"] = "interrupted"

            result["budget_completed"] = False

            result["completed_experiments"] = 0

            result["successful_experiments"] = 0

            return result

        with patch.object(
            interrupted,
            "execute_session",
            side_effect=fake_interrupted
        ) as mocked_session:

            interrupted.run()

            assert mocked_session.call_count == 1

        assert interrupted.status == "interrupted"

        print("PASS: Safe benchmark interruption")

    print("\nALL BENCHMARK ORCHESTRATION TESTS PASSED")


if __name__ == "__main__":

    test_benchmark()
