
import json
import math
import random

from src.experiment_runner import (
    SEARCH_SPACE,
    validate_proposal
)


class RandomSearch:
    """
    Reproducible random hyperparameter search.

    This method does not use an LLM or previous
    validation losses to generate proposals.
    """

    def __init__(
        self,
        seed=101,
        config_path="configs/benchmark.json"
    ):

        self.seed = seed
        self.rng = random.Random(seed)

        with open(config_path) as f:
            self.config = json.load(f)

        self.search_space = self.config["search_space"]

        self.zero_probability = self.config[
            "random_search"
        ]["zero_probability"]

        if not 0 <= self.zero_probability <= 1:
            raise ValueError(
                "Invalid zero probability"
            )

        # Verify consistency with experiment runner
        for name, bounds in SEARCH_SPACE.items():

            configured_bounds = (
                self.search_space[name]["min"],
                self.search_space[name]["max"]
            )

            if configured_bounds != tuple(bounds):

                raise ValueError(
                    f"Search space mismatch: {name}"
                )

    def sample_log_uniform(self, minimum, maximum):

        return math.exp(
            self.rng.uniform(
                math.log(minimum),
                math.log(maximum)
            )
        )

    def sample_with_zero(self, minimum, maximum):

        if self.rng.random() < self.zero_probability:
            return 0.0

        return self.rng.uniform(
            minimum,
            maximum
        )

    def sample_parameters(self):

        lr = self.search_space["learning_rate"]
        dropout = self.search_space["dropout"]
        wd = self.search_space["weight_decay"]

        parameters = {
            "learning_rate": self.sample_log_uniform(
                lr["min"],
                lr["max"]
            ),
            "dropout": self.sample_with_zero(
                dropout["min"],
                dropout["max"]
            ),
            "weight_decay": self.sample_with_zero(
                wd["min"],
                wd["max"]
            )
        }

        return validate_proposal(parameters)

    @staticmethod
    def configuration_key(parameters):

        return tuple(
            float(parameters[name])
            for name in sorted(SEARCH_SPACE)
        )

    def propose(self, history, baseline_config=None):
        """
        Generate one new random configuration.

        History is used only for duplicate detection,
        not for performance-guided sampling.
        """

        tested = set()

        for experiment in history:

            if experiment.get("status") != "success":
                continue

            if not experiment.get("valid", True):
                continue

            parameters = experiment["parameters"]

            tested.add(
                self.configuration_key(parameters)
            )

        max_attempts = self.config[
            "benchmark"
        ]["max_proposal_attempts"]

        for attempt in range(1, max_attempts + 1):

            parameters = self.sample_parameters()

            key = self.configuration_key(parameters)

            if key in tested:
                continue

            return {
                "hypothesis": None,
                "reasoning": (
                    "Randomly sampled configuration "
                    "from the predefined search space."
                ),
                "parameters": parameters,
                "proposal_method": "random_search",
                "search_seed": self.seed,
                "sampling_attempts": attempt
            }

        raise ValueError(
            "Unable to generate a unique configuration"
        )
