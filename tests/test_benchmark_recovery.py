
from copy import deepcopy
from tempfile import TemporaryDirectory

from src.benchmark import BenchmarkRunner

from src.benchmark_session import save_json

from src.benchmark_recovery import (
    inspect_benchmark
)


def fake_metrics(
    runner,
    task,
    run_id,
    completed=True
):

    budget = task["experiment_budget"]

    return {
        "run_id": run_id,
        "method": task["method"],
        "run_index": task["run_index"],
        "protocol_id": runner.config["protocol_id"],
        "baseline_loss": runner.baseline_loss,
        "status": (
            "completed"
            if completed
            else "interrupted"
        ),
        "budget_completed": completed,
        "experiment_budget": budget,
        "completed_experiments": (
            budget if completed else 1
        ),
        "successful_experiments": (
            budget if completed else 1
        ),
        "best_validation_loss": 1.95
    }


def test_benchmark_recovery():

    with TemporaryDirectory() as directory:

        runner = BenchmarkRunner(
            output_root=directory,
            runs_per_method=1,
            experiments_per_run=3
        )

        benchmark_dir = runner.benchmark_dir

        # TEST 1: New benchmark

        state = inspect_benchmark(
            benchmark_dir
        )

        assert state["completed_sessions"] == 0

        assert state["pending_sessions"] == 3

        print("PASS: Empty benchmark recovery")

        # TEST 2: Globally saved session

        first_task = runner.execution_plan[0]

        first = fake_metrics(
            runner,
            first_task,
            "random_run_1"
        )

        runner.results["random_search"].append(
            first
        )

        runner.save_progress()

        state = inspect_benchmark(
            benchmark_dir
        )

        assert state["completed_sessions"] == 1

        assert state["pending_sessions"] == 2

        print("PASS: Global results recovered")

        # TEST 3: Session saved locally but
        # not registered in global results

        second_task = runner.execution_plan[1]

        second = fake_metrics(
            runner,
            second_task,
            "standard_run_1"
        )

        second_path = (
            benchmark_dir
            / "sessions"
            / "standard_agent"
            / "run_1"
            / "metrics.json"
        )

        save_json(second_path, second)

        state = inspect_benchmark(
            benchmark_dir
        )

        assert state["completed_sessions"] == 2

        assert state["pending_sessions"] == 1

        print("PASS: Session checkpoint recovered")

        # TEST 4: Interrupted session

        third_task = runner.execution_plan[2]

        interrupted = fake_metrics(
            runner,
            third_task,
            "memory_interrupted",
            completed=False
        )

        interrupted_path = (
            benchmark_dir
            / "sessions"
            / "memory_augmented"
            / "interrupted_run"
            / "metrics.json"
        )

        save_json(
            interrupted_path,
            interrupted
        )

        state = inspect_benchmark(
            benchmark_dir
        )

        assert state["completed_sessions"] == 2

        assert state["pending_sessions"] == 1

        assert len(
            state["archived_attempts"]
        ) == 1

        assert (
            state["pending_tasks"][0]["method"]
            == "memory_augmented"
        )

        print("PASS: Interrupted session archived")

        # TEST 5: Same run saved twice
        # must not be counted twice

        runner.results["standard_agent"].append(
            second
        )

        runner.save_progress()

        state = inspect_benchmark(
            benchmark_dir
        )

        assert state["completed_sessions"] == 2

        print("PASS: Duplicate records deduplicated")

        # TEST 6: Protocol mismatch

        invalid = deepcopy(interrupted)

        invalid["protocol_id"] = "wrong_protocol"

        save_json(
            interrupted_path,
            invalid
        )

        try:

            inspect_benchmark(benchmark_dir)

        except ValueError:

            pass

        else:

            raise AssertionError(
                "Protocol mismatch accepted"
            )

        save_json(
            interrupted_path,
            interrupted
        )

        print("PASS: Protocol mismatch rejected")

        # TEST 7: All sessions completed

        third = fake_metrics(
            runner,
            third_task,
            "memory_completed"
        )

        third_path = (
            benchmark_dir
            / "sessions"
            / "memory_augmented"
            / "completed_run"
            / "metrics.json"
        )

        save_json(third_path, third)

        state = inspect_benchmark(
            benchmark_dir
        )

        assert state["completed_sessions"] == 3

        assert state["pending_sessions"] == 0

        assert len(
            state["archived_attempts"]
        ) == 1

        print("PASS: Complete benchmark recovered")

        # TEST 8: Multiple completed attempts
        # must require manual review

        duplicate = deepcopy(third)

        duplicate["run_id"] = "another_completed_run"

        duplicate_path = (
            benchmark_dir
            / "sessions"
            / "memory_augmented"
            / "duplicate_run"
            / "metrics.json"
        )

        save_json(
            duplicate_path,
            duplicate
        )

        try:

            inspect_benchmark(benchmark_dir)

        except ValueError:

            pass

        else:

            raise AssertionError(
                "Multiple completed attempts accepted"
            )

        print("PASS: Selection bias protection")

    print("\nALL BENCHMARK RECOVERY TESTS PASSED")


if __name__ == "__main__":

    test_benchmark_recovery()
