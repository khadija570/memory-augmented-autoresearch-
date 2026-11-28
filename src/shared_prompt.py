
import json

from src.experiment_runner import SEARCH_SPACE


def build_research_prompt(
    baseline_config,
    experimental_context
):
    """
    Shared research prompt used by both LLM agents.

    The experimental context is the only
    method-specific input.
    """

    return f"""
You are an autonomous machine learning research agent.

RESEARCH OBJECTIVE:

Minimize the validation cross-entropy loss of a
Mini-GPT language model trained on TinyStories.

ALLOWED SEARCH SPACE:

{json.dumps(SEARCH_SPACE, indent=2)}

BASELINE CONFIGURATION:

{json.dumps(baseline_config, indent=2)}

AVAILABLE EXPERIMENTAL KNOWLEDGE:

{json.dumps(experimental_context, indent=2)}

EVIDENCE INTERPRETATION:

- Identify the best known experimental configuration.
- Analyze successful and unsuccessful experiments.
- Identify promising research directions.
- Use controlled comparisons when available.
- Treat previous findings as preliminary observations.
- Consider the experimental context of each observation.
- Do not interpret operational failures as evidence
  about hyperparameter performance.
- Do not invent experimental results.

EXPERIMENTAL CONSTRAINTS:

- Training budget: 300 optimization steps.
- Keep the model architecture unchanged.
- Keep the dataset and data splits unchanged.
- Keep the random seed unchanged.
- Keep the evaluation procedure unchanged.
- Modify only the allowed hyperparameters.
- Avoid previously tested configurations.

YOUR TASK:

1. Analyze the available experimental evidence.
2. Identify a promising research direction.
3. Formulate one testable scientific hypothesis.
4. Propose one new hyperparameter configuration.
5. Explain why this experiment is worth conducting.
6. Balance exploration with exploitation.

Return only a valid JSON object:

{{
    "hypothesis": "A testable scientific hypothesis",
    "reasoning": "Evidence-backed justification",
    "parameters": {{
        "learning_rate": 0.001,
        "dropout": 0.1,
        "weight_decay": 0.01
    }}
}}

The parameter values above are only examples.
Select values based on the available evidence.
"""
