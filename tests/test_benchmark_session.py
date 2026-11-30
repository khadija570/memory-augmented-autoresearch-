
import json

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock

from src.benchmark_session import (
    BenchmarkSession,
    BASELINE_LOSS
)


def fake_experiment(
    experiment_id,
    proposal,
    **kwargs
):

    losses = {
        1: 1.95,
        2: 1.98,
        3: 1.85
    }

    return {
        "experiment_id": experiment_id,
        "status": "success",
        "parameters": proposal,
        "best_val_loss": losses[experiment_id],
        "best_step": 300,
        "elapsed_seconds": 15.0
    }


def test_benchmark_session():

    with TemporaryDirectory() as directory:

        # TEST 1: Session initialization

        session = BenchmarkSession(
            method="random_search",
            run_index=1,
            output_root=directory,
            experiment_budget=3
        )

        assert len(session.history) == 1

        assert (
            session.history[0]["experiment_id"]
            == 0
        )

        assert session.best_loss == BASELINE_LOSS

        print("PASS: Baseline initialization")

        # TEST 2: Execute a complete session

        with patch(
            "src.benchmark_session.run_experiment",
            side_effect=fake_experiment
        ) as mock_runner:

            metrics = session.run()

            assert mock_runner.call_count == 3

        assert session.status == "completed"

        assert len(session.history) == 4

        print("PASS: Complete autonomous session")

        # TEST 3: Research decisions

        decisions = [
            record["decision"]
            for record in session.history[1:]
        ]

        assert decisions == [
            "KEEP",
            "DISCARD",
            "KEEP"
        ]

        assert session.best_loss == 1.85

        print("PASS: Strict improvement policy")

        # TEST 4: Evaluation metrics

        assert (
            metrics["best_validation_loss"]
            == 1.85
        )

        assert (
            metrics["successful_experiments"]
            == 3
        )

        assert metrics["budget_completed"]

        assert metrics["total_tokens"] == 0

        assert metrics["training_seconds"] == 45.0

        assert metrics["experiments_to_best"] == 3

        print("PASS: Evaluation metrics")

        # TEST 5: Result persistence

        expected_files = [
            "metadata.json",
            "history.json",
            "metrics.json",
            "proposal_failures.json",
            "proposal_summary.json",
            "benchmark_config.json",
            "baseline_config.json"
        ]

        for filename in expected_files:

            assert (
                session.run_dir / filename
            ).is_file()

        with open(
            session.run_dir / "history.json",
            encoding="utf-8"
        ) as f:

            saved_history = json.load(f)

        assert len(saved_history) == 4

        print("PASS: Experimental results persisted")

        # TEST 6: Independent sessions

        second_session = BenchmarkSession(
            method="random_search",
            run_index=1,
            output_root=directory,
            experiment_budget=3
        )

        assert (
            session.run_dir
            != second_session.run_dir
        )

        assert len(second_session.history) == 1

        assert (
            second_session.best_loss
            == BASELINE_LOSS
        )

        print("PASS: Independent session isolation")

        # TEST 7: Exhausted proposal budget

        incomplete = BenchmarkSession(
            method="random_search",
            output_root=directory,
            experiment_budget=3
        )

        with patch.object(
            incomplete,
            "request_proposal",
            return_value=None
        ):

            incomplete_metrics = incomplete.run()

        assert incomplete.status == "incomplete"

        assert not incomplete_metrics[
            "budget_completed"
        ]

        assert incomplete_metrics[
            "completed_experiments"
        ] == 0

        print("PASS: Safe incomplete session handling")

        # TEST 8: Standard agent integration

        with patch(
            "src.benchmark_session.ResearchAgent"
        ) as MockAgent:

            mock_agent = MockAgent.return_value

            mock_agent.get_metrics.return_value = {
                "total_calls": 1,
                "total_tokens": 500
            }

            mock_agent.propose.return_value = {
                "hypothesis": "Remove dropout",
                "reasoning": "Test convergence",
                "parameters": {
                    "learning_rate": 0.001,
                    "dropout": 0.0,
                    "weight_decay": 0.01
                }
            }

            standard = BenchmarkSession(
                method="standard_agent",
                output_root=directory,
                experiment_budget=1
            )

            with patch(
                "src.benchmark_session.run_experiment",
                side_effect=fake_experiment
            ):

                standard_metrics = standard.run()

            assert (
                standard_metrics["total_tokens"]
                == 500
            )

            assert (
                standard_metrics[
                    "successful_experiments"
                ] == 1
            )

        print("PASS: Standard agent integration")

        # TEST 9: Real memory manager integration
        # Only the LLM agent and training are mocked.

        with patch(
            "src.benchmark_session.MemoryAugmentedResearchAgent"
        ) as MockMemoryAgent:

            mock_agent = MockMemoryAgent.return_value

            mock_agent.get_metrics.return_value = {
                "total_calls": 1,
                "total_tokens": 600
            }

            mock_agent.propose.return_value = {
                "hypothesis": "Remove dropout",
                "reasoning": "Test regularization",
                "parameters": {
                    "learning_rate": 0.001,
                    "dropout": 0.0,
                    "weight_decay": 0.01
                }
            }

            memory = BenchmarkSession(
                method="memory_augmented",
                output_root=directory,
                experiment_budget=1
            )

            assert len(
                memory.memory_manager.get_valid_experiments()
            ) == 1

            with patch(
                "src.benchmark_session.run_experiment",
                side_effect=fake_experiment
            ):

                memory_metrics = memory.run()

            assert len(
                memory.memory_manager.get_valid_experiments()
            ) == 2

            assert (
                memory.memory_manager.get_best_loss()
                == 1.95
            )

            assert (
                memory_metrics["total_tokens"]
                == 600
            )

            assert (
                memory.run_dir / "memory_summary.json"
            ).is_file()

        print("PASS: Real memory manager integration")

    print("\nALL BENCHMARK SESSION TESTS PASSED")


if __name__ == "__main__":

    test_benchmark_session()
