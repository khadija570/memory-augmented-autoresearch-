
from src.shared_prompt import build_research_prompt


def test_shared_prompt():

    baseline = {
        "learning_rate": 0.001,
        "dropout": 0.1,
        "weight_decay": 0.01
    }

    standard_context = {
        "history": [
            {
                "experiment_id": 0,
                "best_val_loss": 2.0028283
            }
        ]
    }

    memory_context = {
        "research_state": {
            "best_loss": 2.0028283
        },
        "semantic_findings": [],
        "scientific_failures": []
    }

    standard_prompt = build_research_prompt(
        baseline,
        standard_context
    )

    memory_prompt = build_research_prompt(
        baseline,
        memory_context
    )

    shared_instructions = [
        "RESEARCH OBJECTIVE",
        "ALLOWED SEARCH SPACE",
        "BASELINE CONFIGURATION",
        "EVIDENCE INTERPRETATION",
        "EXPERIMENTAL CONSTRAINTS",
        "YOUR TASK",
        "300 optimization steps"
    ]

    for instruction in shared_instructions:

        assert instruction in standard_prompt
        assert instruction in memory_prompt

    print("PASS: Shared research instructions")

    assert '"history"' in standard_prompt

    print("PASS: Standard context included")

    assert '"semantic_findings"' in memory_prompt

    print("PASS: Structured memory context included")

    assert standard_prompt != memory_prompt

    print("PASS: Different knowledge representations")

    assert build_research_prompt(
        baseline, {}
    ) == build_research_prompt(
        baseline, {}
    )

    print("PASS: Deterministic prompt construction")

    print("\nALL SHARED PROMPT TESTS PASSED")


if __name__ == "__main__":
    test_shared_prompt()
