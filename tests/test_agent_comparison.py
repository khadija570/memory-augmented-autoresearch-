
import json
from copy import deepcopy
from unittest.mock import patch, Mock

from src.research_agent import ResearchAgent

from src.memory_augmented_agent import (
    MemoryAugmentedResearchAgent
)


def test_agent_comparison():

    # Identical baseline configuration

    baseline_config = {
        "learning_rate": 0.001,
        "dropout": 0.1,
        "weight_decay": 0.01
    }

    baseline_experiment = {
        "experiment_id": 0,
        "status": "success",
        "parameters": baseline_config,
        "best_val_loss": 2.0028283
    }

    # Standard agent knowledge

    history = [baseline_experiment]

    # Memory agent knowledge

    memory_context = {
        "research_state": {
            "best_loss": 2.0028283,
            "total_valid_experiments": 1
        },
        "episodic_memory": [
            baseline_experiment
        ],
        "semantic_findings": [],
        "scientific_failures": []
    }

    memory_manager = Mock()

    memory_manager.get_context.return_value = (
        memory_context
    )

    memory_manager.has_tested.return_value = False

    # Identical simulated LLM response

    valid_proposal = {
        "hypothesis": "Reducing dropout improves convergence.",
        "reasoning": "Test regularization under a fixed budget.",
        "parameters": {
            "learning_rate": 0.001,
            "dropout": 0.0,
            "weight_decay": 0.01
        }
    }

    with patch(
        "src.research_agent.LLMClient"
    ) as MockClient:

        standard_llm = Mock()
        memory_llm = Mock()

        MockClient.side_effect = [
            standard_llm,
            memory_llm
        ]

        standard_llm.generate.return_value = (
            deepcopy(valid_proposal)
        )

        memory_llm.generate.return_value = (
            deepcopy(valid_proposal)
        )

        standard_agent = ResearchAgent()

        memory_agent = MemoryAugmentedResearchAgent(
            memory_manager=memory_manager
        )

        # TEST 1: Identical LLM settings

        calls = MockClient.call_args_list

        assert len(calls) == 2

        assert calls[0] == calls[1]

        print("PASS: Identical LLM settings")

        # TEST 2: Identical shared methods

        assert (
            type(standard_agent).build_prompt
            is type(memory_agent).build_prompt
        )

        assert (
            type(standard_agent).validate_response
            is type(memory_agent).validate_response
        )

        assert (
            type(standard_agent).propose
            is type(memory_agent).propose
        )

        print("PASS: Identical shared research methods")

        # TEST 3: Different knowledge representations

        standard_context = standard_agent.build_context(
            history
        )

        structured_context = memory_agent.build_context(
            history
        )

        assert standard_context == {
            "history": history
        }

        assert structured_context == memory_context

        assert standard_context != structured_context

        print("PASS: Different knowledge representations")

        # TEST 4: Identical instructions outside context

        standard_prompt = standard_agent.build_prompt(
            history,
            baseline_config
        )

        memory_prompt = memory_agent.build_prompt(
            history,
            baseline_config
        )

        normalized_standard_prompt = (
            standard_prompt.replace(
                json.dumps(standard_context, indent=2),
                "[EXPERIMENTAL_CONTEXT]",
                1
            )
        )

        normalized_memory_prompt = (
            memory_prompt.replace(
                json.dumps(structured_context, indent=2),
                "[EXPERIMENTAL_CONTEXT]",
                1
            )
        )

        assert standard_prompt != memory_prompt

        assert (
            normalized_standard_prompt
            == normalized_memory_prompt
        )

        print("PASS: Identical instructions outside context")

        # TEST 5: Identical proposal processing

        standard_proposal = standard_agent.propose(
            history,
            baseline_config
        )

        memory_proposal = memory_agent.propose_from_memory(
            baseline_config
        )

        assert standard_proposal == memory_proposal

        print("PASS: Identical valid proposal processing")

        # TEST 6: Identical invalid proposal rejection

        invalid_proposal = {
            **valid_proposal,
            "parameters": {
                "learning_rate": 100.0,
                "dropout": 0.0,
                "weight_decay": 0.01
            }
        }

        standard_llm.generate.return_value = (
            deepcopy(invalid_proposal)
        )

        memory_llm.generate.return_value = (
            deepcopy(invalid_proposal)
        )

        operations = [
            lambda: standard_agent.propose(
                history,
                baseline_config
            ),
            lambda: memory_agent.propose_from_memory(
                baseline_config
            )
        ]

        for operation in operations:

            try:

                operation()

            except ValueError:

                pass

            else:

                raise AssertionError(
                    "Invalid proposal accepted"
                )

        print("PASS: Identical invalid proposal rejection")

        # TEST 7: Identical metrics interface

        example_metrics = {
            "total_calls": 2,
            "successful_calls": 2,
            "input_tokens": 500,
            "output_tokens": 100,
            "thinking_tokens": 200,
            "total_tokens": 800,
            "llm_inference_seconds": 10.0
        }

        standard_llm.get_metrics.return_value = (
            example_metrics
        )

        memory_llm.get_metrics.return_value = (
            example_metrics
        )

        assert (
            standard_agent.get_metrics()
            == memory_agent.get_metrics()
        )

        print("PASS: Identical metrics interface")

        # TEST 8: Independent LLM clients

        assert standard_agent.llm is not memory_agent.llm

        print("PASS: Independent LLM clients")

    print("\nALL COMPARATIVE AGENT TESTS PASSED")


if __name__ == "__main__":

    test_agent_comparison()
