
from src.experiment_runner import validate_proposal
from src.shared_prompt import build_research_prompt
from src.llm_client import LLMClient


class ResearchAgent:
    """
    Standard autonomous research agent using
    chronological experimental history.
    """

    def __init__(
        self,
        model_name="gemini-3.8-flash",
        temperature=0.2,
        timeout_seconds=180
    ):

        self.model_name = model_name

        self.llm = LLMClient(
            model_name=model_name,
            temperature=temperature,
            timeout_seconds=timeout_seconds
        )

        # Preserve compatibility with existing code
        self.client = self.llm.client

    def build_context(self, history):

        return {
            "history": history
        }

    def build_prompt(self, history, baseline_config):

        context = self.build_context(history)

        return build_research_prompt(
            baseline_config=baseline_config,
            experimental_context=context
        )

    @staticmethod
    def validate_response(proposal):

        if not isinstance(proposal, dict):
            raise ValueError(
                "Proposal must be a dictionary"
            )

        for field in ["hypothesis", "reasoning"]:

            value = proposal.get(field)

            if not isinstance(value, str) or not value.strip():

                raise ValueError(
                    f"Invalid or missing {field}"
                )

        if "parameters" not in proposal:

            raise ValueError(
                "Missing hyperparameters"
            )

        proposal["parameters"] = validate_proposal(
            proposal["parameters"]
        )

        return proposal

    def propose(self, history, baseline_config):

        prompt = self.build_prompt(
            history,
            baseline_config
        )

        proposal = self.llm.generate(prompt)

        return self.validate_response(proposal)

    def get_metrics(self):

        return self.llm.get_metrics()
