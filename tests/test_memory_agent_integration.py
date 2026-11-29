
from unittest.mock import patch, Mock

from src.memory_augmented_agent import (
    MemoryAugmentedResearchAgent
)


def test_memory_augmented_agent():

    baseline_config = {
        "learning_rate": 0.001,
        "dropout": 0.1,
        "weight_decay": 0.01
    }

    memory_context = {
        "research_state": {
            "best_loss": 2.0028283,
            "total_valid_experiments": 1
        },
        "episodic_memory": [],
        "semantic_findings": [],
        "scientific_failures": []
    }

    valid_proposal = {
        "hypothesis": "Removing dropout improves convergence.",
        "reasoning": "The model has a limited training budget.",
        "parameters": {
            "learning_rate": 0.001,
            "dropout": 0.0,
            "weight_decay": 0.01
        }
    }

    # Simulate the memory manager

    memory_manager = Mock()

    memory_manager.get_context.return_value = (
        memory_context
    )

    memory_manager.has_tested.return_value = False

    # Simulate the LLM client

    with patch("src.research_agent.LLMClient") as MockClient:

        mock_llm = MockClient.return_value

        mock_llm.generate.return_value = valid_proposal

        agent = MemoryAugmentedResearchAgent(
            memory_manager=memory_manager
        )

        # Test 1: Shared LLM configuration

        MockClient.assert_called_once_with(
            model_name="gemini-3.8-flash",
            temperature=0.2,
            timeout_seconds=180
        )

        print("PASS: Shared LLM configuration")

        # Test 2: Structured memory retrieval

        context = agent.build_context(history=[])

        assert context == memory_context

        memory_manager.get_context.assert_called_once()

        print("PASS: Structured memory retrieved")

        # Test 3: Shared research prompt

        prompt = agent.build_prompt(
            history=[],
            baseline_config=baseline_config
        )

        assert "RESEARCH OBJECTIVE" in prompt

        assert "AVAILABLE EXPERIMENTAL KNOWLEDGE" in prompt

        assert "300 optimization steps" in prompt

        assert '"semantic_findings"' in prompt

        assert '"scientific_failures"' in prompt

        print("PASS: Shared prompt with structured memory")

        # Test 4: Valid memory-informed proposal

        proposal = agent.propose_from_memory(
            baseline_config
        )

        assert proposal["parameters"]["dropout"] == 0.0

        mock_llm.generate.assert_called_once_with(prompt)

        memory_manager.has_tested.assert_called_once_with(
            proposal["parameters"]
        )

        print("PASS: Valid memory-informed proposal")

        # Test 5: Duplicate configuration rejection

        memory_manager.has_tested.return_value = True

        try:

            agent.propose_from_memory(baseline_config)

        except ValueError as error:

            assert "Duplicate configuration" in str(error)

            print("PASS: Duplicate configuration rejected")

        else:

            raise AssertionError(
                "Duplicate configuration was accepted"
            )

        # Test 6: Invalid hyperparameters

        memory_manager.has_tested.return_value = False

        mock_llm.generate.return_value = {
            **valid_proposal,
            "parameters": {
                "learning_rate": 100.0,
                "dropout": 0.0,
                "weight_decay": 0.01
            }
        }

        try:

            agent.propose_from_memory(baseline_config)

        except ValueError:

            print("PASS: Invalid hyperparameters rejected")

        else:

            raise AssertionError(
                "Invalid parameters were accepted"
            )

        # Test 7: Shared metrics

        mock_llm.get_metrics.return_value = {
            "total_calls": 3,
            "input_tokens": 800,
            "output_tokens": 100,
            "thinking_tokens": 200,
            "total_tokens": 1100
        }

        metrics = agent.get_metrics()

        assert metrics["total_calls"] == 3

        assert metrics["total_tokens"] == 1100

        print("PASS: Shared LLM metrics accessible")

    print("\nALL MEMORY AGENT TESTS PASSED")


if __name__ == "__main__":

    test_memory_augmented_agent()
