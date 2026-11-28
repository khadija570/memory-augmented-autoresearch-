
from unittest.mock import patch

from src.random_search import RandomSearch

from src.experiment_runner import (
    SEARCH_SPACE,
    validate_proposal
)


def test_random_search():

    # Test 1: Valid parameter ranges

    search = RandomSearch(seed=101)

    for _ in range(1000):

        parameters = search.sample_parameters()

        validate_proposal(parameters)

        for name, bounds in SEARCH_SPACE.items():

            minimum, maximum = bounds

            assert minimum <= parameters[name] <= maximum

    print("PASS: Valid parameter ranges")

    # Test 2: Reproducibility

    search_a = RandomSearch(seed=101)
    search_b = RandomSearch(seed=101)

    sequence_a = [
        search_a.sample_parameters()
        for _ in range(10)
    ]

    sequence_b = [
        search_b.sample_parameters()
        for _ in range(10)
    ]

    assert sequence_a == sequence_b

    print("PASS: Same seed produces same sequence")

    # Test 3: Different seeds

    search_c = RandomSearch(seed=202)

    sequence_c = [
        search_c.sample_parameters()
        for _ in range(10)
    ]

    assert sequence_a != sequence_c

    print("PASS: Different seeds produce different sequences")

    # Test 4: Zero sampling probability

    search = RandomSearch(seed=303)

    samples = [
        search.sample_parameters()
        for _ in range(10000)
    ]

    dropout_zero_rate = sum(
        p["dropout"] == 0.0
        for p in samples
    ) / len(samples)

    wd_zero_rate = sum(
        p["weight_decay"] == 0.0
        for p in samples
    ) / len(samples)

    expected = search.zero_probability

    assert abs(dropout_zero_rate - expected) < 0.02
    assert abs(wd_zero_rate - expected) < 0.02

    print("PASS: Zero sampling probability")
    print("Dropout zero rate:", dropout_zero_rate)
    print("Weight decay zero rate:", wd_zero_rate)

    # Test 5: Duplicate rejection

    search = RandomSearch(seed=101)

    baseline = {
        "learning_rate": 0.001,
        "dropout": 0.1,
        "weight_decay": 0.01
    }

    new_parameters = {
        "learning_rate": 0.0007,
        "dropout": 0.0,
        "weight_decay": 0.01
    }

    history = [{
        "experiment_id": 0,
        "status": "success",
        "parameters": baseline,
        "best_val_loss": 2.0028283
    }]

    with patch.object(
        search,
        "sample_parameters",
        side_effect=[baseline, new_parameters]
    ):

        proposal = search.propose(history)

    assert proposal["parameters"] == new_parameters
    assert proposal["sampling_attempts"] == 2

    print("PASS: Duplicate configuration rejected")

    # Test 6: Independence from validation loss

    search_a = RandomSearch(seed=101)
    search_b = RandomSearch(seed=101)

    history_a = history

    history_b = [{
        **history[0],
        "best_val_loss": 99.0
    }]

    proposal_a = search_a.propose(history_a)
    proposal_b = search_b.propose(history_b)

    assert (
        proposal_a["parameters"]
        == proposal_b["parameters"]
    )

    print("PASS: Sampling independent of validation loss")

    # Test 7: Bounded retries

    search = RandomSearch(seed=101)

    with patch.object(
        search,
        "sample_parameters",
        return_value=baseline
    ) as mocked_sampler:

        try:
            search.propose(history)

        except ValueError:

            expected_attempts = search.config[
                "benchmark"
            ]["max_proposal_attempts"]

            assert (
                mocked_sampler.call_count
                == expected_attempts
            )

        else:
            raise AssertionError(
                "Duplicate retry limit was not enforced"
            )

    print("PASS: Bounded duplicate retries")

    print("\nALL RANDOM SEARCH TESTS PASSED")


if __name__ == "__main__":

    test_random_search()
