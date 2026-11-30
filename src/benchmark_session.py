
import json
import time
import uuid

from copy import deepcopy
from pathlib import Path
from datetime import datetime, timezone

from src.benchmark_config import load_benchmark_config

from src.experiment_runner import (
    SEARCH_SPACE,
    validate_proposal,
    run_experiment
)

from src.random_search import RandomSearch

from src.research_agent import ResearchAgent

from src.memory_augmented_agent import (
    MemoryAugmentedResearchAgent
)

from src.memory.manager import MemoryManager

from src.proposal_manager import ProposalManager

from src.benchmark_strategies import generate_candidate

from src.evaluation_metrics import (
    calculate_run_metrics,
    is_valid_experiment
)


BASELINE_LOSS = 2.002828299999237


def save_json(path, data):
    """
    Save JSON using an atomic file replacement.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary_path.replace(path)


def zero_llm_metrics():
    """
    Random Search does not consume LLM tokens.
    """

    return {
        "total_calls": 0,
        "successful_calls": 0,
        "failed_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "total_tokens": 0,
        "llm_inference_seconds": 0.0,
        "input_tokens_missing_calls": 0,
        "output_tokens_missing_calls": 0,
        "thinking_tokens_missing_calls": 0,
        "total_tokens_missing_calls": 0
    }


class BenchmarkSession:

    def __init__(
        self,
        method,
        run_index=1,
        config_path="configs/benchmark.json",
        output_root="results/benchmark",
        baseline_loss=BASELINE_LOSS,
        experiment_budget=None
    ):

        self.config_path = config_path

        self.config = load_benchmark_config(
            config_path
        )

        if method not in self.config["methods"]:

            raise ValueError(
                f"Unsupported method: {method}"
            )

        self.method = method

        self.run_index = run_index

        self.protocol_id = self.config[
            "protocol_id"
        ]

        self.settings = self.config["benchmark"]

        self.training = self.config["training"]

        if not (
            1 <= run_index
            <= self.settings["runs_per_method"]
        ):
            raise ValueError("Invalid run index")

        self.experiment_budget = (
            self.settings["experiments_per_run"]
            if experiment_budget is None
            else experiment_budget
        )

        if (
            type(self.experiment_budget) is not int
            or not 1 <= self.experiment_budget
            <= self.settings["experiments_per_run"]
        ):

            raise ValueError(
                "Invalid experiment budget"
            )

        # Existing experiment runner uses these
        # fixed evaluation settings.

        if (
            self.training["eval_interval"] != 50
            or self.training["eval_batches"] != 20
        ):

            raise ValueError(
                "Experiment runner evaluation mismatch"
            )

        self.baseline_loss = baseline_loss

        self.baseline_path = self.config[
            "baseline_config_path"
        ]

        with open(
            self.baseline_path,
            encoding="utf-8"
        ) as f:

            self.baseline_config = json.load(f)

        self.baseline_parameters = validate_proposal({
            name: self.baseline_config[name]
            for name in SEARCH_SPACE
        })

        # Unique session directory

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S")

        self.run_id = (
            f"{timestamp}_{uuid.uuid4().hex[:8]}"
        )

        self.run_dir = (
            Path(output_root)
            / method
            / f"run_{run_index}_{self.run_id}"
        )

        self.run_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        self.history = []

        self.best_loss = baseline_loss

        self.best_parameters = deepcopy(
            self.baseline_parameters
        )

        self.memory_manager = None

        self.agent = None

        self.started = None

        self.status = "initialized"

        self.stop_reason = None

        self.proposal_manager = ProposalManager(
            max_attempts=self.settings[
                "max_proposal_attempts"
            ]
        )

        self.initialize_baseline()

        self.initialize_agent()

        self.save_metadata()

    def initialize_baseline(self):
        """
        Every session begins with the same baseline.
        """

        baseline_record = {
            "experiment_id": 0,
            "protocol_id": self.protocol_id,
            "status": "success",
            "valid": True,
            "parameters": deepcopy(
                self.baseline_parameters
            ),
            "best_val_loss": self.baseline_loss,
            "decision": "BASELINE",
            "hypothesis": None,
            "reasoning": "Shared initial baseline"
        }

        self.history.append(baseline_record)

    def initialize_agent(self):

        if self.method == "random_search":

            seed = self.settings[
                "random_search_seeds"
            ][self.run_index - 1]

            self.agent = RandomSearch(
                seed=seed,
                config_path=self.config_path
            )

            return

        llm_settings = {
            "model_name":
                self.config["research_model"],

            "temperature":
                self.settings["temperature"],

            "timeout_seconds":
                self.settings["api_timeout_seconds"]
        }

        if self.method == "standard_agent":

            self.agent = ResearchAgent(
                **llm_settings
            )

        elif self.method == "memory_augmented":

            # Never reuse memory from previous runs.

            self.memory_manager = MemoryManager(
                protocol_id=self.protocol_id,
                memory_dir=self.run_dir / "memory"
            )

            self.memory_manager.record_experiment(
                deepcopy(self.history[0])
            )

            self.agent = MemoryAugmentedResearchAgent(
                memory_manager=self.memory_manager,
                **llm_settings
            )

    def save_metadata(self):

        metadata = {
            "run_id": self.run_id,
            "method": self.method,
            "run_index": self.run_index,
            "protocol_id": self.protocol_id,
            "baseline_loss": self.baseline_loss,
            "baseline_parameters":
                self.baseline_parameters,
            "experiment_budget":
                self.experiment_budget,
            "status": self.status,
            "stop_reason": self.stop_reason
        }

        save_json(
            self.run_dir / "metadata.json",
            metadata
        )

        save_json(
            self.run_dir / "benchmark_config.json",
            self.config
        )

        save_json(
            self.run_dir / "baseline_config.json",
            self.baseline_config
        )

    def handle_proposal_failure(self, failure):

        if self.memory_manager is not None:

            self.memory_manager.record_proposal_failure(
                reason=failure["reason"],
                parameters=(
                    None
                    if failure["category"] == "invalid"
                    else failure["parameters"]
                ),
                attempt=failure["attempt"],
                operational=failure["operational"]
            )

        save_json(
            self.run_dir / "proposal_failures.json",
            self.proposal_manager.get_failures()
        )

    def request_proposal(self, experiment_id):

        return self.proposal_manager.request_proposal(
            generate_proposal=lambda: generate_candidate(
                method=self.method,
                agent=self.agent,
                history=self.history,
                baseline_config=self.baseline_config
            ),
            history=self.history,
            experiment_id=experiment_id,
            on_failure=self.handle_proposal_failure
        )

    def execute_experiment(
        self,
        experiment_id,
        proposal
    ):

        result = run_experiment(
            experiment_id=experiment_id,
            proposal=proposal["parameters"],
            baseline_path=self.baseline_path,
            output_root=str(
                self.run_dir / "experiments"
            ),
            max_steps=self.training["max_steps"],
            timeout_seconds=self.training[
                "timeout_seconds"
            ]
        )

        result["protocol_id"] = self.protocol_id

        result["hypothesis"] = proposal.get(
            "hypothesis"
        )

        result["reasoning"] = proposal.get(
            "reasoning"
        )

        result["reference_loss"] = self.best_loss

        result["valid"] = is_valid_experiment(
            result
        )

        if not result["valid"]:

            result["status"] = "failed"

            result["best_val_loss"] = None

            result["decision"] = "FAILED"

            result["improvement_pct"] = None

            return result

        loss = result["best_val_loss"]

        result["improvement_pct"] = (
            (self.best_loss - loss)
            / self.best_loss
        ) * 100 if self.best_loss > 0 else None

        if loss < self.best_loss:

            result["decision"] = "KEEP"

            self.best_loss = loss

            self.best_parameters = deepcopy(
                result["parameters"]
            )

        else:

            result["decision"] = "DISCARD"

        return result

    def record_experiment(self, result):

        self.history.append(
            deepcopy(result)
        )

        if self.memory_manager is not None:

            self.memory_manager.record_experiment(
                deepcopy(result)
            )

    def get_llm_metrics(self):

        if self.method == "random_search":

            return zero_llm_metrics()

        return self.agent.get_metrics()

    def get_elapsed_seconds(self):

        if self.started is None:

            return 0.0

        return (
            time.perf_counter()
            - self.started
        )

    def calculate_metrics(self):

        metrics = calculate_run_metrics(
            history=self.history,
            baseline_loss=self.baseline_loss,
            experiment_budget=self.experiment_budget,
            llm_metrics=self.get_llm_metrics(),
            proposal_failures=(
                self.proposal_manager.get_failures()
            ),
            total_elapsed_seconds=(
                self.get_elapsed_seconds()
            )
        )

        metrics.update({
            "run_id": self.run_id,
            "method": self.method,
            "run_index": self.run_index,
            "protocol_id": self.protocol_id,
            "status": self.status,
            "stop_reason": self.stop_reason,
            "best_parameters": self.best_parameters,
            "proposal_attempts":
                self.proposal_manager.total_attempts
        })

        return metrics

    def save_progress(self):

        save_json(
            self.run_dir / "history.json",
            self.history
        )

        save_json(
            self.run_dir / "proposal_failures.json",
            self.proposal_manager.get_failures()
        )

        save_json(
            self.run_dir / "proposal_summary.json",
            self.proposal_manager.get_summary()
        )

        save_json(
            self.run_dir / "metrics.json",
            self.calculate_metrics()
        )

        if self.memory_manager is not None:

            save_json(
                self.run_dir / "memory_summary.json",
                self.memory_manager.get_summary()
            )

        self.save_metadata()

    def run(self):

        if self.status != "initialized":

            raise RuntimeError(
                "This session has already been started"
            )

        self.started = time.perf_counter()

        self.status = "running"

        print("\n" + "=" * 60)

        print("AUTONOMOUS BENCHMARK SESSION")

        print("Method:", self.method)

        print("Run ID:", self.run_id)

        print("Budget:", self.experiment_budget)

        print("Baseline loss:", self.baseline_loss)

        print("=" * 60)

        try:

            self.save_progress()

            for experiment_id in range(
                1,
                self.experiment_budget + 1
            ):

                print(
                    f"\nExperiment {experiment_id}/"
                    f"{self.experiment_budget}"
                )

                proposal = self.request_proposal(
                    experiment_id
                )

                if proposal is None:

                    self.status = "incomplete"

                    self.stop_reason = (
                        "proposal_attempt_budget_exhausted"
                    )

                    print(
                        "Stopping: no valid proposal."
                    )

                    break

                print(
                    "Hypothesis:",
                    proposal.get("hypothesis")
                )

                print(
                    "Parameters:",
                    proposal["parameters"]
                )

                result = self.execute_experiment(
                    experiment_id,
                    proposal
                )

                self.record_experiment(result)

                print(
                    "Validation loss:",
                    result.get("best_val_loss")
                )

                print(
                    "Decision:",
                    result["decision"]
                )

                print(
                    "Best loss so far:",
                    self.best_loss
                )

                self.save_progress()

            if self.status == "running":

                self.status = "completed"

        except KeyboardInterrupt:

            self.status = "interrupted"

            self.stop_reason = "manual_interruption"

        except Exception as exc:

            self.status = "error"

            self.stop_reason = (
                f"{type(exc).__name__}: {exc}"
            )

            raise

        finally:

            self.save_progress()

        metrics = self.calculate_metrics()

        print("\n" + "=" * 60)

        print("SESSION FINISHED")

        print("Status:", self.status)

        print("Best loss:", self.best_loss)

        print("Results:", self.run_dir)

        print("=" * 60)

        return metrics
