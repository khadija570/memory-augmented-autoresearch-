
from unittest.mock import patch

from src.research_agent import ResearchAgent


def test_research_agent():

    baseline_config = {
        "learning_rate": 0.001,
        "dropout": 0.1,
        "weight_decay": 0.01
    }

    history = [
        {
            "experiment_id": 0,
            "status": "success",
            "parameters": baseline_config,
            "best_val_loss": 2.0028283,
            "decision": "KEEP"
        }
    ]

    valid_proposal = {
        "hypothesis": "Reducing dropout improves convergence.",
        "reasoning": "The training budget is limited.",
        "parameters": {
            "learning_rate": 0.001,
            "dropout": 0.0,
            "weight_decay": 0.01
        }
    }

    with patch("src.research_agent.LLMClient") as MockClient:

        mock_llm = MockClient.return_value

        mock_llm.generate.return_value = valid_proposal

        agent = ResearchAgent()

        # Test 1: Shared LLM configuration

        MockClient.assert_called_once_with(
            model_name="gemini-3.8-flash",
            temperature=0.2,
            timeout_seconds=180
        )

        print("PASS: Shared LLM configuration")

        # Test 2: Chronological context

        context = agent.build_context(history)

        assert context == {"history": history}

        print("PASS: Chronological history preserved")

        # Test 3: Shared prompt

        prompt = agent.build_prompt(
            history,
            baseline_config
        )

        assert "RESEARCH OBJECTIVE" in prompt
        assert "AVAILABLE EXPERIMENTAL KNOWLEDGE" in prompt
        assert "300 optimization steps" in prompt
        assert '"history"' in prompt

        print("PASS: Shared research prompt")

        # Test 4: Valid proposal

        proposal = agent.propose(
            history,
            baseline_config
        )

        assert proposal["parameters"]["dropout"] == 0.0

        mock_llm.generate.assert_called_once_with(prompt)

        print("PASS: Valid proposal generated")

        # Test 5: Invalid hyperparameters

        mock_llm.generate.return_value = {
            **valid_proposal,
            "parameters": {
                "learning_rate": 10.0,
                "dropout": 0.0,
                "weight_decay": 0.01
            }
        }

        try:

            agent.propose(history, baseline_config)

        except ValueError:

            print("PASS: Invalid hyperparameters rejected")

        else:

            raise AssertionError(
                "Invalid proposal was accepted"
            )

        # Test 6: Missing hypothesis

        mock_llm.generate.return_value = {
            "reasoning": "Example reasoning",
            "parameters": baseline_config
        }

        try:

            agent.propose(history, baseline_config)

        except ValueError:

            print("PASS: Missing hypothesis rejected")

        else:

            raise AssertionError(
                "Missing hypothesis was accepted"
            )

        # Test 7: Metrics retrieval

        mock_llm.get_metrics.return_value = {
            "total_calls": 3,
            "input_tokens": 500,
            "output_tokens": 100,
            "total_tokens": 600
        }

        metrics = agent.get_metrics()

        assert metrics["total_calls"] == 3
        assert metrics["total_tokens"] == 600

        print("PASS: LLM metrics accessible")

    print("\nALL STANDARD AGENT TESTS PASSED")


if __name__ == "__main__":

    test_research_agent()
