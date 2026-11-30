
from copy import deepcopy
from src.json_safety import make_json_safe

from src.experiment_runner import (
    SEARCH_SPACE,
    validate_proposal
)

from src.evaluation_metrics import (
    is_valid_experiment
)

from google.genai.errors import APIError


class DuplicateProposalError(ValueError):
    """A previously evaluated configuration."""
    pass


class ProposalManager:

    def __init__(self, max_attempts=3):

        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("Invalid proposal attempt budget")

        self.max_attempts = max_attempts

        self.failures = []

        self.total_attempts = 0

        self.accepted_proposals = 0

    @staticmethod
    def configuration_key(parameters):

        validated = validate_proposal(parameters)

        return tuple(
            validated[name]
            for name in sorted(SEARCH_SPACE)
        )

    def get_tested_configurations(self, history):

        tested = set()

        for experiment in history:

            if not is_valid_experiment(experiment):
                continue

            if not experiment.get("valid", True):
                continue

            key = self.configuration_key(
                experiment["parameters"]
            )

            tested.add(key)

        return tested

    def validate_candidate(self, proposal, history):

        if not isinstance(proposal, dict):

            raise ValueError(
                "Proposal must be a dictionary"
            )

        if "parameters" not in proposal:

            raise ValueError(
                "Missing proposal parameters"
            )

        parameters = validate_proposal(
            proposal["parameters"]
        )

        tested = self.get_tested_configurations(
            history
        )

        key = self.configuration_key(parameters)

        if key in tested:

            raise DuplicateProposalError(
                "Duplicate configuration"
            )

        validated = deepcopy(proposal)

        validated["parameters"] = parameters

        return validated

    def record_failure(
        self,
        experiment_id,
        attempt,
        category,
        reason,
        parameters=None
    ):

        failure = {
            "experiment_id": experiment_id,
            "attempt": attempt,
            "category": category,
            "reason": str(reason),
            "parameters": make_json_safe(parameters),
            "operational": category == "operational"
        }

        self.failures.append(failure)

        return failure

    def request_proposal(
        self,
        generate_proposal,
        history,
        experiment_id,
        on_failure=None
    ):
        """
        Request one valid proposal within
        a bounded attempt budget.

        Return None if all attempts fail.
        """

        for attempt in range(
            1, self.max_attempts + 1
        ):

            self.total_attempts += 1

            parameters = None

            try:

                proposal = generate_proposal()

                if isinstance(proposal, dict):

                    parameters = proposal.get(
                        "parameters"
                    )

                validated = self.validate_candidate(
                    proposal,
                    history
                )

                self.accepted_proposals += 1

                return validated

            except DuplicateProposalError as exc:

                failure = self.record_failure(
                    experiment_id=experiment_id,
                    attempt=attempt,
                    category="duplicate",
                    reason=exc,
                    parameters=parameters
                )

            except ValueError as exc:

                failure = self.record_failure(
                    experiment_id=experiment_id,
                    attempt=attempt,
                    category="invalid",
                    reason=exc,
                    parameters=parameters
                )

            except (
                APIError,
                TimeoutError,
                ConnectionError
            ) as exc:

                failure = self.record_failure(
                    experiment_id=experiment_id,
                    attempt=attempt,
                    category="operational",
                    reason=exc,
                    parameters=parameters
                )

            print(
                f"Proposal attempt "
                f"{attempt}/{self.max_attempts} "
                f"rejected: {failure['category']}"
            )

            if on_failure is not None:

                on_failure(deepcopy(failure))

        return None

    def get_failures(self):

        return deepcopy(self.failures)

    def get_summary(self):

        return {
            "total_attempts":
                self.total_attempts,

            "accepted_proposals":
                self.accepted_proposals,

            "duplicate_proposals": sum(
                failure["category"] == "duplicate"
                for failure in self.failures
            ),

            "invalid_proposals": sum(
                failure["category"] == "invalid"
                for failure in self.failures
            ),

            "operational_failures": sum(
                failure["category"] == "operational"
                for failure in self.failures
            )
        }
