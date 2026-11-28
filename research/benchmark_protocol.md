
# Controlled Benchmark Protocol

## Research Question

Does structured experimental memory improve the
performance, efficiency, and reliability of autonomous
LLM research agents under constrained computational budgets?

## Compared Methods

1. Random Search
2. Standard Autoresearch with chronological history
3. Memory-Augmented Autoresearch

## Primary Hypothesis

Structured experimental memory improves the best
validation loss discovered under an equivalent
training experiment budget.

## Secondary Hypotheses

- Structured memory improves search efficiency.
- Selective retrieval limits context growth.
- Failure memory reduces redundant proposals.

## Controlled Experimental Conditions

- Dataset: TinyStories
- Target model: MiniGPT
- Identical model architecture and data splits
- Research LLM: Gemini 3.8 Flash
- Training budget: 300 optimization steps per experiment
- Evaluation interval: 50 steps
- Evaluation batches: 20
- Training seed: 42
- Identical hyperparameter search space
- Identical corrected training implementation
- Initial knowledge: verified baseline only

## Experimental Budget

Each method receives:

- 10 new training experiments per research session
- 3 independent research sessions

Total: 90 new training experiments.

## Random Search Strategy

Learning rate is sampled from a log-uniform distribution.

Dropout and weight decay use mixed distributions,
with a fixed probability of selecting zero.

Previously evaluated configurations are rejected.

## Evaluation Metrics

Primary metric:

- Best validation cross-entropy loss

Secondary metrics:

- Relative improvement
- Best-loss trajectory
- Convergence AUC
- Experiments required to reach the best configuration
- Input and output token consumption
- Duplicate and invalid proposals
- Operational failures
- Successful experiment count
- Training time
- LLM inference time
- Total wall-clock time

## Experimental Fairness

Both LLM agents use the same model, generation settings,
shared research instructions, search space, validation
rules, and retry policy.

The primary difference is the representation and
retrieval of experimental knowledge.

Every research session starts with isolated memory
or history containing only the verified baseline.

Pilot experiments are excluded from formal evaluation.

Incomplete sessions must be reported explicitly.
Operational failures must not be treated as scientific
evidence about hyperparameter performance.

## Generalization

Configurations are selected using validation data only.

Held-out test data is used after configuration selection.

Additional training seeds may be used to assess
the robustness of selected configurations.

## Limitations

The benchmark investigates a constrained
hyperparameter optimization task rather than
unrestricted autonomous ML research.

Three independent runs provide exploratory evidence,
not definitive statistical conclusions.

External LLM latency and availability may affect
wall-clock efficiency.

Memory augmentation does not directly modify
the research LLM's neural network weights.
