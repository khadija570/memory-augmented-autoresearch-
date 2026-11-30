
def generate_candidate(
    method,
    agent,
    history,
    baseline_config
):
    """
    Generate exactly one candidate.

    The common ProposalManager is responsible
    for duplicate detection and retries.
    """

    if method == "random_search":

        return {
            "hypothesis": None,
            "reasoning": (
                "Randomly sampled configuration "
                "from the predefined search space."
            ),
            "parameters": agent.sample_parameters(),
            "proposal_method": "random_search",
            "search_seed": agent.seed
        }

    if method in (
        "standard_agent",
        "memory_augmented"
    ):

        return agent.propose(
            history=history,
            baseline_config=baseline_config
        )

    raise ValueError(
        f"Unsupported research method: {method}"
    )
