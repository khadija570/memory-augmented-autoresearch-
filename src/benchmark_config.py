
import json
import math

from pathlib import Path
from src.experiment_runner import SEARCH_SPACE

SUPPORTED_METHODS = {
    "random_search",
    "standard_agent",
    "memory_augmented"
}

def load_benchmark_config(
    config_path="configs/benchmark.json"
):
    """
    Load and validate the benchmark protocol.
    """

    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Benchmark configuration not found: {path}"
        )

    with open(path, encoding="utf-8") as f:
        config = json.load(f)

    validate_benchmark_config(config)

    return config

def validate_benchmark_config(config):

    required_fields = [
        "protocol_id",
        "dataset",
        "target_model",
        "research_model",
        "baseline_config_path",
        "methods",
        "training",
        "search_space",
        "benchmark",
        "random_search",
        "evaluation"
    ]

    for field in required_fields:

        if field not in config:
            raise ValueError(
                f"Missing configuration field: {field}"
            )

    # Validate research methods

    methods = config["methods"]

    if not methods:
        raise ValueError("No research methods specified")

    if len(methods) != len(set(methods)):
        raise ValueError("Duplicate research methods")

    for method in methods:

        if method not in SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported method: {method}"
            )

    # Validate baseline configuration

    baseline_path = Path(
        config["baseline_config_path"]
    )

    if not baseline_path.is_file():
        raise FileNotFoundError(
            f"Baseline not found: {baseline_path}"
        )

    with open(baseline_path, encoding="utf-8") as f:
        baseline = json.load(f)

    # Validate search space consistency

    search_space = config["search_space"]

    if set(search_space) != set(SEARCH_SPACE):
        raise ValueError(
            "Search space parameter mismatch"
        )

    for parameter, bounds in SEARCH_SPACE.items():

        minimum = search_space[parameter]["min"]
        maximum = search_space[parameter]["max"]

        if (minimum, maximum) != tuple(bounds):
            raise ValueError(
                f"Search space mismatch: {parameter}"
            )

    # Validate training settings

    training = config["training"]

    for field in [
        "max_steps",
        "eval_interval",
        "eval_batches",
        "timeout_seconds"
    ]:

        value = training[field]

        if type(value) is not int or value < 1:
            raise ValueError(
                f"Invalid training setting: {field}"
            )

    if type(training["seed"]) is not int:
        raise ValueError("Invalid training seed")

    if training["max_steps"] != 300:
        raise ValueError(
            "Shared prompt requires 300 training steps"
        )

    if (
        training["eval_interval"]
        > training["max_steps"]
    ):
        raise ValueError(
            "Evaluation interval exceeds training budget"
        )

    # Check baseline settings when available

    for field in [
        "max_steps",
        "eval_interval",
        "eval_batches",
        "seed"
    ]:

        if field in baseline:

            if baseline[field] != training[field]:
                raise ValueError(
                    f"Baseline training mismatch: {field}"
                )

    # Validate benchmark settings

    benchmark = config["benchmark"]

    for field in [
        "experiments_per_run",
        "runs_per_method",
        "max_proposal_attempts",
        "api_timeout_seconds"
    ]:

        value = benchmark[field]

        if type(value) is not int or value < 1:
            raise ValueError(
                f"Invalid benchmark setting: {field}"
            )

    temperature = benchmark["temperature"]

    if (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise ValueError("Invalid LLM temperature")

    if benchmark["initial_knowledge"] != "baseline_only":
        raise ValueError(
            "Benchmark must start with baseline only"
        )

    if benchmark["duplicate_policy"] != "reject_and_retry":
        raise ValueError("Unsupported duplicate policy")

    if benchmark["decision_policy"] != "strict_improvement":
        raise ValueError("Unsupported decision policy")

    # Validate Random Search seeds

    if "random_search" in methods:

        seeds = benchmark["random_search_seeds"]

        if len(seeds) < benchmark["runs_per_method"]:
            raise ValueError(
                "Insufficient Random Search seeds"
            )

        if any(type(seed) is not int for seed in seeds):
            raise ValueError("Invalid Random Search seed")

        if len(seeds) != len(set(seeds)):
            raise ValueError(
                "Random Search seeds must be distinct"
            )

    probability = config["random_search"]["zero_probability"]

    if (
        not isinstance(probability, (int, float))
        or isinstance(probability, bool)
        or not math.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError("Invalid zero probability")

    return True

def get_benchmark_plan(config):

    methods = config["methods"]

    benchmark = config["benchmark"]

    runs_per_method = benchmark["runs_per_method"]

    experiments_per_run = benchmark["experiments_per_run"]

    total_runs = len(methods) * runs_per_method

    total_experiments = (
        total_runs * experiments_per_run
    )

    return {
        "protocol_id": config["protocol_id"],
        "methods": methods,
        "number_of_methods": len(methods),
        "runs_per_method": runs_per_method,
        "experiments_per_run": experiments_per_run,
        "total_runs": total_runs,
        "total_experiments": total_experiments,
        "training_steps_per_experiment":
            config["training"]["max_steps"],
        "research_model": config["research_model"],
        "api_timeout_seconds":
            benchmark["api_timeout_seconds"]
    }

if __name__ == "__main__":

    config = load_benchmark_config()

    plan = get_benchmark_plan(config)

    print("BENCHMARK CONFIGURATION VALIDATED")

    print(json.dumps(plan, indent=4))