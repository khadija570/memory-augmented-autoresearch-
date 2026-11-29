
import math
from copy import deepcopy

from src.evaluation_metrics import (
    is_valid_experiment,
    relative_improvement,
    build_best_loss_trajectory,
    convergence_auc,
    normalized_convergence_auc,
    calculate_run_metrics,
    aggregate_run_metrics
)


def test_evaluation_metrics():

    baseline_loss = 2.0

    history = [
        {
            "experiment_id": 0,
            "status": "success",
            "best_val_loss": 2.0
        },
        {
            "experiment_id": 1,
            "status": "success",
            "best_val_loss": 1.95,
            "elapsed_seconds": 15.0
        },
        {
            "experiment_id": 2,
            "status": "success",
            "best_val_loss": 1.98,
            "elapsed_seconds": 16.0
        },
        {
            "experiment_id": 3,
            "status": "failed",
            "best_val_loss": None,
            "elapsed_seconds": 5.0
        },
        {
            "experiment_id": 4,
            "status": "success",
            "best_val_loss": 1.85,
            "elapsed_seconds": 17.0
        },
        {
            "experiment_id": 5,
            "status": "success",
            "best_val_loss": 1.90,
            "elapsed_seconds": 16.0
        }
    ]

    # TEST 1: Valid experiment detection

    assert is_valid_experiment(history[1])

    assert not is_valid_experiment(history[3])

    assert not is_valid_experiment({
        "status": "success",
        "best_val_loss": float("nan")
    })

    assert not is_valid_experiment({
        "status": "success",
        "best_val_loss": float("inf")
    })

    print("PASS: Valid experiment detection")

    # TEST 2: Relative improvement

    improvement = relative_improvement(
        baseline_loss,
        1.85
    )

    assert math.isclose(improvement, 7.5)

    print("PASS: Relative improvement")

    # TEST 3: Best-loss trajectory

    trajectory = build_best_loss_trajectory(
        history,
        baseline_loss
    )

    expected = [
        2.0,
        1.95,
        1.95,
        1.95,
        1.85,
        1.85
    ]

    assert trajectory == expected

    assert all(
        trajectory[i] <= trajectory[i - 1]
        for i in range(1, len(trajectory))
    )

    print("PASS: Best-loss trajectory")

    # TEST 4: Convergence AUC

    auc = convergence_auc(trajectory)

    assert math.isclose(auc, 9.625)

    normalized = normalized_convergence_auc(
        trajectory
    )

    assert math.isclose(normalized, 1.925)

    print("PASS: Convergence AUC")

    # TEST 5: Proposal failure categories

    failures = [
        {
            "reason": "Duplicate configuration",
            "operational": False
        },
        {
            "reason": "Invalid learning rate",
            "operational": False
        },
        {
            "reason": "503 UNAVAILABLE",
            "operational": True
        }
    ]

    llm_metrics = {
        "total_calls": 8,
        "input_tokens": 1000,
        "output_tokens": 200,
        "thinking_tokens": 300,
        "total_tokens": 1500,
        "llm_inference_seconds": 40.0
    }

    metrics = calculate_run_metrics(
        history=history,
        baseline_loss=baseline_loss,
        experiment_budget=5,
        llm_metrics=llm_metrics,
        proposal_failures=failures,
        total_elapsed_seconds=120.0
    )

    assert metrics["duplicate_proposals"] == 1

    assert metrics["invalid_proposals"] == 1

    assert metrics["operational_failures"] == 2

    print("PASS: Failure classification")

    # TEST 6: Individual run metrics

    assert metrics["best_validation_loss"] == 1.85

    assert metrics["experiments_to_best"] == 4

    assert metrics["best_experiment_id"] == 4

    assert metrics["completed_experiments"] == 5

    assert metrics["successful_experiments"] == 4

    assert metrics["failed_experiments"] == 1

    assert metrics["budget_completed"]

    assert metrics["success_rate_pct"] == 80.0

    assert metrics["training_seconds"] == 69.0

    assert metrics["total_tokens"] == 1500

    print("PASS: Individual run metrics")

    # TEST 7: No improvement over baseline

    no_improvement = calculate_run_metrics(
        history=[
            {
                "experiment_id": 1,
                "status": "success",
                "best_val_loss": 2.1
            }
        ],
        baseline_loss=2.0,
        experiment_budget=1
    )

    assert (
        no_improvement["best_validation_loss"]
        == 2.0
    )

    assert (
        no_improvement["experiments_to_best"]
        == 0
    )

    assert (
        no_improvement["relative_improvement_pct"]
        == 0.0
    )

    print("PASS: No-improvement scenario")

    # TEST 8: Incomplete research session

    incomplete = calculate_run_metrics(
        history=history[:3],
        baseline_loss=2.0,
        experiment_budget=5
    )

    assert not incomplete["budget_completed"]

    assert incomplete["completed_experiments"] == 2

    print("PASS: Incomplete session detection")

    # TEST 9: Missing token measurements

    assert incomplete["total_tokens"] is None

    print("PASS: Missing metrics preserved")

    # TEST 10: Aggregate independent runs

    run_1 = deepcopy(metrics)

    run_2 = deepcopy(metrics)

    run_3 = deepcopy(metrics)

    run_1["best_validation_loss"] = 1.90

    run_2["best_validation_loss"] = 1.85

    run_3["best_validation_loss"] = 1.95

    summary = aggregate_run_metrics([
        run_1,
        run_2,
        run_3,
        incomplete
    ])

    loss_summary = summary["metrics"][
        "best_validation_loss"
    ]

    assert summary["total_runs"] == 4

    assert summary["included_runs"] == 3

    assert summary["excluded_runs"] == 1

    assert math.isclose(
        loss_summary["mean"], 1.90
    )

    assert math.isclose(
        loss_summary["std"], 0.05
    )

    print("PASS: Multi-run aggregation")

    # TEST 11: Partial token counts excluded

    partial = deepcopy(metrics)

    partial["total_tokens_missing_calls"] = 1

    token_summary = aggregate_run_metrics(
        [metrics, partial]
    )["metrics"]["total_tokens"]

    assert token_summary["n"] == 1

    print("PASS: Partial token accounting")

    # TEST 12: Empty research session

    empty = calculate_run_metrics(
        history=[],
        baseline_loss=2.0,
        experiment_budget=5
    )

    assert empty["best_loss_trajectory"] == [2.0]

    assert empty["normalized_convergence_auc"] is None

    assert empty["success_rate_pct"] is None

    assert not empty["budget_completed"]

    print("PASS: Empty session handling")

    print("\nALL EVALUATION METRICS TESTS PASSED")


if __name__ == "__main__":

    test_evaluation_metrics()
