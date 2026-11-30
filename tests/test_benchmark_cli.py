
from unittest.mock import patch

from src.benchmark_cli import (
    build_parser,
    create_plan,
    main
)


def test_benchmark_cli():

    parser = build_parser()

    # TEST 1: Full benchmark plan

    args = parser.parse_args([
        "plan"
    ])

    plan = create_plan(args)

    assert plan["total_sessions"] == 9

    assert plan["total_experiments"] == 90

    assert plan["nominal_llm_proposals"] == 60

    assert (
        plan["maximum_llm_proposal_attempts"]
        == 180
    )

    print("PASS: Full benchmark plan")

    # TEST 2: Reduced benchmark

    args = parser.parse_args([
        "plan",
        "--runs", "1",
        "--budget", "2"
    ])

    plan = create_plan(args)

    assert plan["total_sessions"] == 3

    assert plan["total_experiments"] == 6

    assert plan["nominal_llm_proposals"] == 4

    print("PASS: Reduced benchmark plan")

    # TEST 3: Method selection

    args = parser.parse_args([
        "plan",
        "--methods", "random_search",
        "--runs", "1",
        "--budget", "3"
    ])

    plan = create_plan(args)

    assert plan["total_sessions"] == 1

    assert plan["total_experiments"] == 3

    assert plan["nominal_llm_proposals"] == 0

    print("PASS: Research method selection")

    # TEST 4: Invalid budget

    code = main([
        "plan",
        "--budget", "0"
    ])

    assert code == 1

    print("PASS: Invalid budget rejected")

    # TEST 5: Duplicate methods

    code = main([
        "plan",
        "--methods",
        "random_search",
        "random_search"
    ])

    assert code == 1

    print("PASS: Duplicate methods rejected")

    # TEST 6: Preview must not initialize
    # or execute a benchmark

    with patch(
        "src.benchmark_cli.BenchmarkRunner"
    ) as MockRunner:

        code = main([
            "plan"
        ])

        assert code == 0

        MockRunner.assert_not_called()

    print("PASS: Plan has no execution side effects")

    # TEST 7: Run without confirmation

    with patch(
        "src.benchmark_cli.BenchmarkRunner"
    ) as MockRunner:

        code = main([
            "run",
            "--runs", "1",
            "--budget", "2"
        ])

        assert code == 0

        MockRunner.assert_not_called()

    print("PASS: Execution confirmation required")

    # TEST 8: Confirmed execution

    with patch(
        "src.benchmark_cli.BenchmarkRunner"
    ) as MockRunner:

        mock_runner = MockRunner.return_value

        mock_runner.run.return_value = {
            "progress": {
                "status": "completed",
                "completed_sessions": 3
            }
        }

        code = main([
            "run",
            "--runs", "1",
            "--budget", "2",
            "--confirm"
        ])

        assert code == 0

        MockRunner.assert_called_once()

        mock_runner.run.assert_called_once()

        kwargs = MockRunner.call_args.kwargs

        assert kwargs["runs_per_method"] == 1

        assert kwargs["experiments_per_run"] == 2

    print("PASS: Confirmed benchmark execution")

    # TEST 9: Inspect saved benchmark

    recovery_state = {
        "benchmark_directory": "test_benchmark",
        "planned_sessions": 3,
        "completed_sessions": 2,
        "pending_sessions": 1,
        "archived_attempts": [],
        "pending_tasks": [{
            "method": "memory_augmented",
            "run_index": 1,
            "experiment_budget": 3
        }]
    }

    with patch(
        "src.benchmark_cli.inspect_benchmark",
        return_value=recovery_state
    ):

        code = main([
            "inspect",
            "--benchmark-dir",
            "test_benchmark"
        ])

        assert code == 0

    print("PASS: Benchmark inspection")

    # TEST 10: Recovery without confirmation

    with patch(
        "src.benchmark_cli.inspect_benchmark",
        return_value=recovery_state
    ):

        with patch(
            "src.benchmark_cli.BenchmarkRunner"
        ) as MockRunner:

            code = main([
                "resume",
                "--benchmark-dir",
                "test_benchmark"
            ])

            assert code == 0

            MockRunner.resume.assert_not_called()

    print("PASS: Recovery confirmation required")

    # TEST 11: Confirmed recovery

    with patch(
        "src.benchmark_cli.inspect_benchmark",
        return_value=recovery_state
    ):

        with patch(
            "src.benchmark_cli.BenchmarkRunner"
        ) as MockRunner:

            recovered = MockRunner.resume.return_value

            recovered.run.return_value = {
                "progress": {
                    "status": "completed"
                }
            }

            code = main([
                "resume",
                "--benchmark-dir",
                "test_benchmark",
                "--confirm"
            ])

            assert code == 0

            MockRunner.resume.assert_called_once()

            recovered.run.assert_called_once()

    print("PASS: Confirmed benchmark recovery")

    # TEST 12: Completed benchmark
    # must not be executed again

    completed_state = {
        **recovery_state,
        "completed_sessions": 3,
        "pending_sessions": 0,
        "pending_tasks": []
    }

    with patch(
        "src.benchmark_cli.inspect_benchmark",
        return_value=completed_state
    ):

        with patch(
            "src.benchmark_cli.BenchmarkRunner"
        ) as MockRunner:

            code = main([
                "resume",
                "--benchmark-dir",
                "test_benchmark",
                "--confirm"
            ])

            assert code == 0

            MockRunner.resume.assert_not_called()

    print("PASS: Completed benchmark not repeated")

    # TEST 13: Unsafe recovery blocked

    unsafe_state = {
        **recovery_state,
        "archived_attempts": [{
            "method": "memory_augmented",
            "status": "incomplete",
            "stop_reason":
                "proposal_attempt_budget_exhausted"
        }]
    }

    with patch(
        "src.benchmark_cli.inspect_benchmark",
        return_value=unsafe_state
    ):

        with patch(
            "src.benchmark_cli.BenchmarkRunner"
        ) as MockRunner:

            code = main([
                "resume",
                "--benchmark-dir",
                "test_benchmark",
                "--confirm"
            ])

            assert code == 2

            MockRunner.resume.assert_not_called()

    print("PASS: Unsafe recovery blocked")

    # TEST 14: Incomplete execution status

    with patch(
        "src.benchmark_cli.BenchmarkRunner"
    ) as MockRunner:

        MockRunner.return_value.run.return_value = {
            "progress": {
                "status":
                    "completed_with_incomplete_runs"
            }
        }

        code = main([
            "run",
            "--runs", "1",
            "--budget", "2",
            "--confirm"
        ])

        assert code == 2

    print("PASS: Incomplete execution exit code")

    print("\nALL BENCHMARK CLI TESTS PASSED")


if __name__ == "__main__":

    test_benchmark_cli()
