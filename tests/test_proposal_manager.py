
from unittest.mock import Mock
from copy import deepcopy

from src.proposal_manager import (
    ProposalManager
)

from src.benchmark_strategies import (
    generate_candidate
)


def test_proposal_manager():

    baseline_parameters = {
        "learning_rate": 0.001,
        "dropout": 0.1,
        "weight_decay": 0.01
    }

    history = [
        {
            "experiment_id": 0,
            "status": "success",
            "valid": True,
            "parameters": baseline_parameters,
            "best_val_loss": 2.0028283
        }
    ]

    valid_proposal = {
        "hypothesis": "Reduce dropout",
        "reasoning": "Test reduced regularization",
        "parameters": {
            "learning_rate": 0.001,
            "dropout": 0.0,
            "weight_decay": 0.01
        }
    }

    duplicate_proposal = {
        "parameters": deepcopy(
            baseline_parameters
        )
    }

    invalid_proposal = {
        "parameters": {
            "learning_rate": 100.0,
            "dropout": 0.0,
            "weight_decay": 0.01
        }
    }

    # TEST 1: Canonical configuration keys

    manager = ProposalManager()

    reversed_parameters = dict(
        reversed(
            list(baseline_parameters.items())
        )
    )

    assert (
        manager.configuration_key(
            baseline_parameters
        )
        ==
        manager.configuration_key(
            reversed_parameters
        )
    )

    print("PASS: Canonical configuration keys")

    # TEST 2: Valid proposal accepted

    generator = Mock(
        return_value=valid_proposal
    )

    result = manager.request_proposal(
        generate_proposal=generator,
        history=history,
        experiment_id=1
    )

    assert result == valid_proposal

    assert generator.call_count == 1

    print("PASS: Valid proposal accepted")

    # TEST 3: Duplicate and invalid proposals

    manager = ProposalManager(
        max_attempts=3
    )

    generator = Mock(
        side_effect=[
            duplicate_proposal,
            invalid_proposal,
            valid_proposal
        ]
    )

    result = manager.request_proposal(
        generate_proposal=generator,
        history=history,
        experiment_id=1
    )

    assert result == valid_proposal

    assert generator.call_count == 3

    summary = manager.get_summary()

    assert summary["duplicate_proposals"] == 1

    assert summary["invalid_proposals"] == 1

    assert summary["accepted_proposals"] == 1

    print("PASS: Duplicate and invalid rejection")

    # TEST 4: Operational failure recovery

    manager = ProposalManager()

    generator = Mock(
        side_effect=[
            TimeoutError("API timeout"),
            valid_proposal
        ]
    )

    result = manager.request_proposal(
        generate_proposal=generator,
        history=history,
        experiment_id=1
    )

    assert result == valid_proposal

    assert (
        manager.get_summary()[
            "operational_failures"
        ] == 1
    )

    print("PASS: Operational failure recovery")

    # TEST 5: Bounded retries

    manager = ProposalManager(
        max_attempts=3
    )

    generator = Mock(
        return_value=duplicate_proposal
    )

    result = manager.request_proposal(
        generate_proposal=generator,
        history=history,
        experiment_id=1
    )

    assert result is None

    assert generator.call_count == 3

    print("PASS: Bounded retry policy")

    # TEST 6: Failure callback

    manager = ProposalManager()

    callback = Mock()

    generator = Mock(
        side_effect=[
            invalid_proposal,
            valid_proposal
        ]
    )

    manager.request_proposal(
        generate_proposal=generator,
        history=history,
        experiment_id=1,
        on_failure=callback
    )

    assert callback.call_count == 1

    failure = callback.call_args.args[0]

    assert failure["category"] == "invalid"

    print("PASS: Failure callback")

    # TEST 7: Failed training can be retried

    failed_history = history + [
        {
            "experiment_id": 1,
            "status": "failed",
            "parameters": valid_proposal["parameters"]
        }
    ]

    manager = ProposalManager()

    result = manager.request_proposal(
        generate_proposal=lambda: valid_proposal,
        history=failed_history,
        experiment_id=2
    )

    assert result == valid_proposal

    print("PASS: Failed training retry allowed")

    # TEST 8: Random Search generates one sample

    random_agent = Mock()

    random_agent.seed = 101

    random_agent.sample_parameters.return_value = (
        valid_proposal["parameters"]
    )

    result = generate_candidate(
        method="random_search",
        agent=random_agent,
        history=history,
        baseline_config=baseline_parameters
    )

    assert (
        result["parameters"]
        == valid_proposal["parameters"]
    )

    assert (
        random_agent.sample_parameters.call_count
        == 1
    )

    random_agent.propose.assert_not_called()

    print("PASS: Single Random Search sample")

    # TEST 9: Shared LLM proposal interface

    for method in [
        "standard_agent",
        "memory_augmented"
    ]:

        agent = Mock()

        agent.propose.return_value = (
            valid_proposal
        )

        result = generate_candidate(
            method=method,
            agent=agent,
            history=history,
            baseline_config=baseline_parameters
        )

        assert result == valid_proposal

        agent.propose.assert_called_once_with(
            history=history,
            baseline_config=baseline_parameters
        )

    print("PASS: Shared LLM proposal interface")

    # TEST 10: Unexpected errors are not hidden

    manager = ProposalManager()

    generator = Mock(
        side_effect=TypeError("Programming error")
    )

    try:

        manager.request_proposal(
            generate_proposal=generator,
            history=history,
            experiment_id=1
        )

    except TypeError:

        pass

    else:

        raise AssertionError(
            "Programming error was hidden"
        )

    print("PASS: Unexpected errors propagated")

    print("\nALL PROPOSAL MANAGER TESTS PASSED")


if __name__ == "__main__":

    test_proposal_manager()
