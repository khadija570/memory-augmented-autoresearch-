
from copy import deepcopy

from src.benchmark_config import (
    load_benchmark_config,
    validate_benchmark_config,
    get_benchmark_plan
)

def assert_invalid(config):

    try:
        validate_benchmark_config(config)

    except ValueError:
        return

    raise AssertionError(
        "Invalid configuration accepted"
    )

def test_benchmark_config():

    config = load_benchmark_config()

    assert validate_benchmark_config(config)

    print("PASS: Valid benchmark configuration")

    plan = get_benchmark_plan(config)

    assert plan["total_runs"] == 9

    assert plan["total_experiments"] == 90

    print("PASS: Correct benchmark workload")

    invalid = deepcopy(config)

    invalid["methods"].append("unknown_method")

    assert_invalid(invalid)

    print("PASS: Unsupported method rejected")

    invalid = deepcopy(config)

    invalid["benchmark"]["experiments_per_run"] = 0

    assert_invalid(invalid)

    print("PASS: Invalid experiment budget rejected")

    invalid = deepcopy(config)

    invalid["search_space"]["learning_rate"]["max"] = 10

    assert_invalid(invalid)

    print("PASS: Search space mismatch rejected")

    invalid = deepcopy(config)

    invalid["benchmark"]["initial_knowledge"] = "pilot_runs"

    assert_invalid(invalid)

    print("PASS: Previous knowledge leakage prevented")

    invalid = deepcopy(config)

    invalid["benchmark"]["random_search_seeds"] = [101]

    assert_invalid(invalid)

    print("PASS: Insufficient seeds rejected")

    invalid = deepcopy(config)

    invalid["benchmark"]["temperature"] = -1

    assert_invalid(invalid)

    print("PASS: Invalid temperature rejected")

    invalid = deepcopy(config)

    invalid["training"]["max_steps"] = 500

    assert_invalid(invalid)

    print("PASS: Training protocol mismatch rejected")

    print("\nALL BENCHMARK CONFIG TESTS PASSED")

if __name__ == "__main__":

    test_benchmark_config()