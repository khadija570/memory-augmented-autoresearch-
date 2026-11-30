
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.benchmark import BenchmarkRunner

from tests.test_benchmark import fake_session


def test_benchmark_resume():

    with TemporaryDirectory() as directory:

        runner = BenchmarkRunner(
            output_root=directory,
            runs_per_method=1,
            experiments_per_run=3
        )

        first_task = runner.execution_plan[0]

        first_result = fake_session(first_task)

        first_result.update({
            "run_id": "completed_random_run",
            "protocol_id":
                runner.config["protocol_id"],
            "baseline_loss":
                runner.baseline_loss
        })

        runner.results["random_search"].append(
            first_result
        )

        runner.save_progress()

        # Recover the existing benchmark.

        resumed = BenchmarkRunner.resume(
            runner.benchmark_dir
        )

        assert (
            resumed.benchmark_dir
            == runner.benchmark_dir
        )

        assert len(
            resumed.results["random_search"]
        ) == 1

        print("PASS: Existing benchmark restored")

        def recovered_fake_session(task):

            result = fake_session(task)

            result.update({
                "run_id": (
                    f"{task['method']}_"
                    f"{task['run_index']}"
                ),
                "protocol_id":
                    resumed.config["protocol_id"],
                "baseline_loss":
                    resumed.baseline_loss
            })

            return result

        with patch.object(
            resumed,
            "execute_session",
            side_effect=recovered_fake_session
        ) as mocked:

            result = resumed.run()

            assert mocked.call_count == 2

            executed_methods = [
                call.args[0]["method"]
                for call in mocked.call_args_list
            ]

            assert executed_methods == [
                "standard_agent",
                "memory_augmented"
            ]

        print("PASS: Completed session skipped")

        assert resumed.status == "completed"

        assert result["progress"][
            "completed_sessions"
        ] == 3

        assert result["progress"][
            "successful_experiments"
        ] == 9

        print("PASS: Benchmark successfully resumed")

        # Recover a fully completed benchmark.

        finished = BenchmarkRunner.resume(
            resumed.benchmark_dir
        )

        with patch.object(
            finished,
            "execute_session"
        ) as mocked:

            finished.run()

            mocked.assert_not_called()

        print("PASS: No completed work repeated")

    print("\nALL BENCHMARK RESUME TESTS PASSED")


if __name__ == "__main__":

    test_benchmark_resume()
