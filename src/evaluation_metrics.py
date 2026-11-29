
import math
import statistics


def is_valid_experiment(experiment):
    """
    Check whether an experiment produced
    a valid validation loss.
    """

    loss = experiment.get("best_val_loss")

    return (
        experiment.get("status") == "success"
        and isinstance(loss, (int, float))
        and not isinstance(loss, bool)
        and math.isfinite(loss)
        and loss >= 0
    )


def relative_improvement(baseline_loss, best_loss):
    """
    Percentage improvement over the baseline.
    """

    if baseline_loss <= 0:
        raise ValueError(
            "Baseline loss must be positive"
        )

    return (
        (baseline_loss - best_loss)
        / baseline_loss
    ) * 100


def build_best_loss_trajectory(
    history,
    baseline_loss
):
    """
    Build the best-so-far loss trajectory.

    Experiment 0 is the baseline.
    Failed experiments consume an iteration
    but do not improve the current best loss.
    """

    best_loss = baseline_loss

    trajectory = [baseline_loss]

    for experiment in history:

        if experiment.get("experiment_id") == 0:
            continue

        if is_valid_experiment(experiment):

            loss = experiment["best_val_loss"]

            best_loss = min(best_loss, loss)

        trajectory.append(best_loss)

    return trajectory


def convergence_auc(trajectory):
    """
    Compute area under the best-loss curve
    using the trapezoidal rule.
    """

    if not trajectory:
        raise ValueError("Empty trajectory")

    if len(trajectory) == 1:
        return 0.0

    return sum(
        (trajectory[i - 1] + trajectory[i]) / 2
        for i in range(1, len(trajectory))
    )


def normalized_convergence_auc(trajectory):
    """
    Normalize AUC by the number of experiments.
    """

    if not trajectory:
        raise ValueError("Empty trajectory")

    n_experiments = len(trajectory) - 1

    if n_experiments == 0:
        return None

    return (
        convergence_auc(trajectory)
        / n_experiments
    )


def calculate_run_metrics(
    history,
    baseline_loss,
    experiment_budget,
    llm_metrics=None,
    proposal_failures=None,
    total_elapsed_seconds=None
):
    """
    Calculate evaluation metrics for one
    independent research session.
    """

    if (
        not math.isfinite(baseline_loss)
        or baseline_loss <= 0
    ):
        raise ValueError("Invalid baseline loss")

    if experiment_budget < 1:
        raise ValueError("Invalid experiment budget")

    llm_metrics = llm_metrics or {}

    proposal_failures = proposal_failures or []

    # Exclude the initial baseline experiment

    experiments = [
        experiment
        for experiment in history
        if experiment.get("experiment_id") != 0
    ]

    if len(experiments) > experiment_budget:
        raise ValueError(
            "Experiment budget exceeded"
        )

    successful = [
        experiment
        for experiment in experiments
        if is_valid_experiment(experiment)
    ]

    trajectory = build_best_loss_trajectory(
        experiments,
        baseline_loss
    )

    best_loss = trajectory[-1]

    # First iteration reaching the final best loss

    experiments_to_best = trajectory.index(
        best_loss
    )

    best_experiment = None

    if experiments_to_best > 0:

        best_experiment = experiments[
            experiments_to_best - 1
        ]

    # Count proposal failures by category

    duplicate_proposals = 0
    invalid_proposals = 0
    operational_proposal_failures = 0

    for failure in proposal_failures:

        reason = str(
            failure.get("reason", "")
        ).lower()

        category = failure.get("category")

        if (
            failure.get("operational", False)
            or category == "operational"
        ):

            operational_proposal_failures += 1

        elif (
            category == "duplicate"
            or "duplicate" in reason
        ):

            duplicate_proposals += 1

        else:

            invalid_proposals += 1

    # Measure experiment execution time

    training_times = []

    for experiment in experiments:

        elapsed = experiment.get(
            "elapsed_seconds"
        )

        if (
            isinstance(elapsed, (int, float))
            and not isinstance(elapsed, bool)
            and math.isfinite(elapsed)
            and elapsed >= 0
        ):

            training_times.append(elapsed)

    training_seconds = (
        sum(training_times)
        if training_times
        else None
    )

    failed_experiments = (
        len(experiments) - len(successful)
    )

    metrics = {
        "baseline_loss": baseline_loss,

        "best_validation_loss": best_loss,

        "relative_improvement_pct":
            relative_improvement(
                baseline_loss,
                best_loss
            ),

        "best_loss_trajectory": trajectory,

        "convergence_auc":
            convergence_auc(trajectory),

        "normalized_convergence_auc":
            normalized_convergence_auc(
                trajectory
            ),

        "experiments_to_best":
            experiments_to_best,

        "best_experiment_id": (
            best_experiment.get("experiment_id")
            if best_experiment is not None
            else 0
        ),

        "best_parameters": (
            best_experiment.get("parameters")
            if best_experiment is not None
            else None
        ),

        "experiment_budget":
            experiment_budget,

        "completed_experiments":
            len(experiments),

        "successful_experiments":
            len(successful),

        "failed_experiments":
            failed_experiments,

        "budget_completed": (
            len(experiments) == experiment_budget
        ),

        "success_rate_pct": (
            100 * len(successful) / len(experiments)
            if experiments
            else None
        ),

        "duplicate_proposals":
            duplicate_proposals,

        "invalid_proposals":
            invalid_proposals,

        "operational_proposal_failures":
            operational_proposal_failures,

        "operational_failures": (
            operational_proposal_failures
            + failed_experiments
        ),

        "training_seconds":
            training_seconds,

        "training_time_missing_experiments": (
            len(experiments) - len(training_times)
        ),

        "total_elapsed_seconds":
            total_elapsed_seconds
    }

    # Include LLM metrics and missing-value counts

    llm_fields = [
        "total_calls",
        "successful_calls",
        "failed_calls",
        "input_tokens",
        "output_tokens",
        "thinking_tokens",
        "total_tokens",
        "llm_inference_seconds",
        "input_tokens_missing_calls",
        "output_tokens_missing_calls",
        "thinking_tokens_missing_calls",
        "total_tokens_missing_calls"
    ]

    for field in llm_fields:

        metrics[field] = llm_metrics.get(field)

    return metrics


def aggregate_run_metrics(
    runs,
    completed_only=True
):
    """
    Aggregate independent runs of one method.

    Report mean, sample standard deviation,
    minimum and maximum.
    """

    selected_runs = [
        run
        for run in runs
        if (
            not completed_only
            or run.get("budget_completed", False)
        )
    ]

    fields = [
        "best_validation_loss",
        "relative_improvement_pct",
        "normalized_convergence_auc",
        "experiments_to_best",
        "input_tokens",
        "output_tokens",
        "thinking_tokens",
        "total_tokens",
        "llm_inference_seconds",
        "training_seconds",
        "total_elapsed_seconds",
        "duplicate_proposals",
        "invalid_proposals",
        "operational_failures",
        "successful_experiments"
    ]

    summary = {
        "total_runs": len(runs),
        "included_runs": len(selected_runs),
        "excluded_runs": (
            len(runs) - len(selected_runs)
        ),
        "completed_only": completed_only,
        "metrics": {}
    }

    for field in fields:

        values = []

        for run in selected_runs:

            value = run.get(field)

            # Do not aggregate partial token counts
            # as if they were complete measurements.

            if run.get(
                f"{field}_missing_calls", 0
            ):
                continue

            if (
                field == "training_seconds"
                and run.get(
                    "training_time_missing_experiments", 0
                )
            ):
                continue

            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):

                values.append(value)

        summary["metrics"][field] = {
            "n": len(values),

            "mean": (
                statistics.mean(values)
                if values else None
            ),

            "std": (
                statistics.stdev(values)
                if len(values) >= 2 else None
            ),

            "min": min(values) if values else None,

            "max": max(values) if values else None
        }

    return summary
