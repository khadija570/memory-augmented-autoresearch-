
import json
import time
import argparse

from pathlib import Path
from datetime import datetime
from uuid import uuid4

from google.genai.errors import ServerError, ClientError

from src.memory.manager import MemoryManager
from src.memory_augmented_agent import (
    MemoryAugmentedResearchAgent
)
from src.experiment_runner import run_experiment


def run_autoresearch_memory(
    experiment_budget=5,
    max_proposal_attempts=3,
    model_name="gemini-3.8-flash",
    baseline_loss=2.002828
):

    start_time = time.perf_counter()

    # Create an isolated research session
    run_id = (
        datetime.now().strftime("%Y%m%d_%H%M%S")
        + "_" + uuid4().hex[:8]
    )

    run_dir = (
        Path("results/autoresearch_memory")
        / run_id
    )

    run_dir.mkdir(parents=True, exist_ok=False)

    with open("configs/baseline.json") as f:
        baseline_config = json.load(f)

    protocol_id = "tinystories_minigpt_300steps_v2"

    manager = MemoryManager(
        protocol_id=protocol_id,
        memory_dir=run_dir / "memory"
    )

    agent = MemoryAugmentedResearchAgent(
        memory_manager=manager,
        model_name=model_name
    )

    baseline_parameters = {
        "learning_rate": baseline_config["learning_rate"],
        "dropout": baseline_config["dropout"],
        "weight_decay": baseline_config.get(
            "weight_decay", 0.01
        )
    }

    # Initialize memory with the baseline only
    manager.record_experiment({
        "experiment_id": 0,
        "status": "success",
        "parameters": baseline_parameters,
        "best_val_loss": baseline_loss
    })

    completed_experiments = 0
    successful_experiments = 0
    proposal_attempts = 0
    proposal_failures = []

    stop_reason = "experiment_budget_exhausted"

    def save_summary():

        summary = {
            "run_id": run_id,
            "agent_type": "memory_augmented",
            "agent_model": model_name,
            "protocol_id": protocol_id,
            "experiment_budget": experiment_budget,
            "completed_experiments": completed_experiments,
            "successful_experiments": successful_experiments,
            "proposal_attempts": proposal_attempts,
            "proposal_failures": proposal_failures,
            "baseline_loss": baseline_loss,
            "best_experiment": manager.get_best_experiment(),
            "memory_summary": manager.get_summary(),
            "stop_reason": stop_reason,
            "total_elapsed_seconds": (
                time.perf_counter() - start_time
            )
        }

        with open(run_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=4)

        return summary

    print("MEMORY-AUGMENTED AUTORESEARCH STARTED")
    print("Run directory:", run_dir)
    print("Initial best loss:", manager.get_best_loss())
    print("Experiment budget:", experiment_budget)

    for iteration in range(1, experiment_budget + 1):

        print("\n" + "=" * 50)
        print("Research iteration", iteration)
        print("=" * 50)

        # Retrieve current experimental knowledge
        context = manager.get_context()

        with open(
            run_dir / f"context_{iteration:03d}.json",
            "w"
        ) as f:
            json.dump(context, f, indent=4)

        print("Memory state:")
        print(
            "Valid experiments:",
            context["research_state"]["total_valid_experiments"]
        )
        print(
            "Semantic findings:",
            len(context["semantic_findings"])
        )
        print(
            "Scientific failures:",
            len(context["scientific_failures"])
        )

        proposal = None

        # Bounded proposal retries
        for attempt in range(
            1, max_proposal_attempts + 1
        ):

            proposal_attempts += 1

            try:

                proposal = agent.propose_from_memory(
                    baseline_config
                )

                break

            except (ServerError, ClientError,
                    ValueError, KeyError) as error:

                code = getattr(error, "code", None)

                operational = isinstance(
                    error, (ServerError, ClientError)
                )

                reason = (
                    f"{type(error).__name__}: {error}"
                )

                print(
                    f"Proposal attempt {attempt} failed:",
                    reason
                )

                manager.record_proposal_failure(
                    reason=reason,
                    attempt=attempt,
                    operational=operational
                )

                proposal_failures.append({
                    "iteration": iteration,
                    "attempt": attempt,
                    "reason": reason,
                    "operational": operational
                })

                # Stop on non-retryable client errors
                if isinstance(error, ClientError):
                    if code != 429:
                        break

                # Exponential backoff
                if attempt < max_proposal_attempts:
                    if operational:
                        delay = 5 * (2 ** (attempt - 1))
                        print(f"Retrying in {delay} seconds")
                        time.sleep(delay)

        if proposal is None:

            stop_reason = "no_valid_proposal"

            print(
                "No valid proposal obtained. "
                "Stopping safely."
            )

            break

        print("Hypothesis:", proposal["hypothesis"])
        print("Parameters:", proposal["parameters"])

        # Save the proposal before execution
        with open(
            run_dir / f"proposal_{iteration:03d}.json",
            "w"
        ) as f:
            json.dump(proposal, f, indent=4)

        # Execute the experiment
        result = run_experiment(
            experiment_id=iteration,
            proposal=proposal["parameters"],
            output_root=str(run_dir / "experiments"),
            max_steps=300
        )

        result["hypothesis"] = proposal["hypothesis"]
        result["reasoning"] = proposal["reasoning"]
        result["agent_model"] = model_name

        # Automatically update all memory components
        stored = manager.record_experiment(result)

        completed_experiments += 1

        if stored["status"] == "success":
            successful_experiments += 1

        print("Status:", stored["status"])
        print("Validation loss:", stored.get("best_val_loss"))
        print("Decision:", stored["decision"])
        print("Current best loss:", manager.get_best_loss())

        print(
            "Updated semantic findings:",
            len(manager.semantic)
        )

        print(
            "Updated failure summary:",
            manager.failure.get_summary()
        )

        # Save progress after each iteration
        save_summary()

    summary = save_summary()

    print("\nMEMORY-AUGMENTED AUTORESEARCH FINISHED")
    print(json.dumps(summary, indent=4))

    return summary


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--budget",
        type=int,
        default=5
    )

    parser.add_argument(
        "--model",
        default="gemini-3.8-flash"
    )

    parser.add_argument(
        "--baseline-loss",
        type=float,
        required=True
    )

    args = parser.parse_args()

    if args.budget < 1:
        parser.error("Budget must be positive")

    run_autoresearch_memory(
        experiment_budget=args.budget,
        model_name=args.model,
        baseline_loss=args.baseline_loss
    )
