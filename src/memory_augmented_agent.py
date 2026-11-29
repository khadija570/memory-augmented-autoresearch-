
from src.research_agent import ResearchAgent


class MemoryAugmentedResearchAgent(ResearchAgent):
    """
    Autonomous research agent using structured
    experimental memory instead of raw history.
    """

    def __init__(
        self,
        memory_manager,
        model_name="gemini-3.8-flash",
        temperature=0.2,
        timeout_seconds=180
    ):

        super().__init__(
            model_name=model_name,
            temperature=temperature,
            timeout_seconds=timeout_seconds
        )

        self.memory_manager = memory_manager

    def build_context(self, history):
        """
        Retrieve structured experimental knowledge.

        The chronological history argument is kept
        for compatibility with the parent class.
        """

        return self.memory_manager.get_context()

    def propose_from_memory(self, baseline_config):
        """
        Generate a validated memory-informed proposal.
        """

        proposal = super().propose(
            history=[],
            baseline_config=baseline_config
        )

        parameters = proposal["parameters"]

        # Preserve duplicate detection against
        # the complete experimental history.

        if self.memory_manager.has_tested(parameters):

            raise ValueError(
                "Duplicate configuration: "
                "already tested in valid experiments"
            )

        return proposal
