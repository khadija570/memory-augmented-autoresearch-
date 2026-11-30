# Memory-Augmented Autoresearch

**Improving Autonomous LLM Research Agents Through Structured Experimental Memory**

An experimental framework investigating whether structured experimental memory can improve the performance, consistency, and efficiency of autonomous AI research agents.

**PyTorch · Gemini · Autonomous Agents · Experimental Memory · LLM Research · TinyStories**

## 1. Abstract

Recent advances in large language models have enabled autonomous research agents capable of proposing hypotheses, executing experiments, evaluating results, and iteratively improving machine learning systems. However, effectively exploiting knowledge accumulated throughout the research process remains an important challenge.

This project investigates the integration of structured experimental memory into an autonomous research agent for language model optimization. The proposed architecture combines episodic, semantic, and failure memory to inform subsequent experimental decisions.

A controlled benchmark compares three research strategies: random search, a standard LLM-based research agent, and a memory-augmented research agent.

Across 90 formal training experiments and 10 held-out model evaluations, the memory-augmented agent achieved the lowest mean validation and test losses, with a 3.30% reduction in test loss relative to the original MiniGPT baseline and a 36.54% reduction in observed test-loss variability relative to the standard agent.

However, the standard agent demonstrated faster convergence, revealing a trade-off between final performance and early experimental efficiency.

These preliminary findings motivate further investigation into memory mechanisms for autonomous research and recursive self-improvement.

## 2. Research Motivation

Autonomous research agents can generate experimental hypotheses and evaluate their effectiveness without continuous human intervention.

Nevertheless, several challenges remain:

- Effective exploitation of previous experimental observations.
- Identification of promising research directions.
- Avoidance of redundant experiments.
- Learning from unsuccessful hypotheses.
- Balancing exploration and exploitation.
- Maintaining computational efficiency over extended research sessions.

Inspired by Andrej Karpathy's autoresearch project, this work explores whether structured experimental knowledge can improve the research process itself.

Rather than relying exclusively on raw experimental history, the proposed agent organizes previous observations into reusable memory representations.

## 3. Research Questions

- **RQ1 — Performance:** Does structured experimental memory improve the final performance of autonomously discovered models?
- **RQ2 — Sample efficiency:** Does memory enable agents to discover promising configurations with fewer experiments?
- **RQ3 — Computational efficiency:** What additional computational and token overhead does structured memory introduce?
- **RQ4 — Reliability:** Does memory reduce redundant proposals, invalid configurations, and experimental failures?

## 4. System Architecture

![Research Architecture](artifacts/figures/fig01_architecture.png)

The framework implements three research strategies within a shared experimental environment.

### Random Search

A non-LLM baseline that samples hyperparameter configurations from a predefined search space.

### Standard Research Agent

An LLM-based agent that generates experimental hypotheses using previous experimental results represented as raw history.

### Memory-Augmented Research Agent

An LLM-based agent that constructs its experimental context using three complementary memory components:

| Memory component | Function |
|---|---|
| Episodic memory | Stores previous experimental configurations, results, and decisions. |
| Semantic memory | Extracts structured findings from accumulated experimental evidence. |
| Failure memory | Records unsuccessful experiments and proposal failures. |

A memory retrieval mechanism constructs the context used to generate subsequent research hypotheses.

Structured memory is maintained independently within each memory-augmented research session. Experimental knowledge is not shared across competing strategies.

### Autonomous Research Loop

1. Construct the experimental context.
2. Generate a new hypothesis and hyperparameter configuration.
3. Validate the proposed configuration.
4. Detect previously evaluated configurations.
5. Execute a controlled training experiment.
6. Evaluate validation performance.
7. Apply the KEEP, DISCARD, or FAILED decision policy.
8. Update the experimental history and, where applicable, structured memory.
9. Repeat until the experimental budget is exhausted.

## 5. Experimental Methodology

### Experimental Environment

| Parameter | Configuration |
|---|---|
| Dataset | TinyStories |
| Target language model | MiniGPT |
| Research LLM | Gemini 3.5 Flash-Lite |
| Training framework | PyTorch |
| Hardware | NVIDIA Tesla T4 |
| Training steps per experiment | 300 |
| Training seed | 42 |
| Evaluation interval | 50 steps |
| Validation batches | 20 |
| Research strategies | 3 |
| Research sessions per strategy | 3 |
| Experiments per session | 10 |
| Total formal experiments | 90 |
| Held-out model evaluations | 10 |

### Hyperparameter Search Space

| Hyperparameter | Minimum | Maximum |
|---|---:|---:|
| Learning rate | 0.0001 | 0.003 |
| Dropout | 0.0 | 0.3 |
| Weight decay | 0.0 | 0.1 |

All strategies operate within the same search space, training budget, dataset splits, target model architecture, and evaluation framework.

The initial experimental knowledge is restricted to the original baseline. Pilot experiments are excluded from the formal benchmark.

### Evaluation Protocol

The primary optimization objective is the minimization of validation cross-entropy loss.

The best checkpoint from each research session is selected using validation performance and subsequently evaluated on a held-out test sample.

The original MiniGPT baseline is also evaluated for comparison.

Secondary evaluation metrics include:

- Test cross-entropy loss and perplexity.
- Relative improvement over the original baseline.
- Best-so-far convergence trajectories.
- Normalized convergence area under the curve.
- Number of experiments required to reach the best result.
- LLM token consumption.
- Computational execution time.
- Proposal quality and experimental reliability.

## 6. Experimental Results

### 6.1 Overall Performance

| Metric | Random Search | Standard Agent | Memory-Augmented |
|---|---:|---:|---:|
| Mean validation loss ↓ | 1.951402 | 1.939682 | **1.936133** |
| Mean test loss ↓ | 1.967510 | 1.957342 | **1.952604** |
| Test improvement over baseline ↑ | 2.56% | 3.06% | **3.30%** |
| Test perplexity ↓ | 7.158046 | 7.083576 | **7.048254** |
| Test-loss standard deviation ↓ | 0.046870 | 0.036302 | **0.023037** |
| Normalized convergence AUC ↓ | 1.965040 | **1.949536** | 1.968178 |
| Mean experiments to best ↓ | 6.67 | **6.00** | 9.00 |

Results are aggregated across three research sessions per strategy.

![Validation and Test Performance](artifacts/figures/fig03_validation_test.png)

The memory-augmented agent achieved the lowest mean validation and held-out test losses within the fixed experimental budget.

Compared with the standard agent, structured memory was associated with approximately 0.24% lower mean test loss. Compared with random search, the reduction was approximately 0.76%.

These improvements are modest and should be interpreted as preliminary empirical observations rather than statistically established superiority.

### 6.2 Convergence Analysis

![Research Convergence](artifacts/figures/fig02_convergence.png)

The standard agent demonstrated faster early-stage convergence, identifying promising configurations within the first five experiments.

The memory-augmented agent improved more gradually and achieved the lowest mean best-so-far validation loss during the final experiments.

This pattern suggests that structured memory may become increasingly useful as experimental evidence accumulates. Further experiments are required to establish whether memory accumulation explains this behavior.

Shaded regions represent one standard deviation across the three research sessions.

### 6.3 Performance Consistency

![Performance Stability](artifacts/figures/fig04_stability.png)

The memory-augmented agent exhibited the lowest observed variability in held-out test performance.

Its test-loss standard deviation was:

- 36.54% lower than that of the standard agent.
- Approximately 50.85% lower than that of random search.

Although these observations suggest greater consistency, the limited number of research sessions prevents strong statistical conclusions.

### 6.4 Computational Efficiency

| Metric | Random Search | Standard Agent | Memory-Augmented |
|---|---:|---:|---:|
| Mean training time | 124.43 s | 121.08 s | 120.50 s |
| Mean LLM inference time | 0.00 s | 13.39 s | 13.51 s |
| Mean total execution time | 125.95 s | 136.09 s | 136.00 s |
| Mean LLM tokens | 0 | 29,636 | 29,893 |

![Computational Efficiency](artifacts/figures/fig05_computational_efficiency.png)

Structured experimental memory introduced approximately 0.87% additional measured LLM token consumption relative to the standard agent.

The two LLM-based strategies exhibited nearly identical mean total execution times under the evaluated conditions.

### 6.5 Experimental Reliability

All three strategies successfully completed their 30 assigned experiments.

Across the 90 formal experiments:

- Successful experiments: 90/90.
- Duplicate proposals: 0.
- Invalid proposals: 0.
- Operational failures: 0.

No reliability advantage was observed for the memory-augmented strategy under these experimental conditions.

### 6.6 Performance–Efficiency Trade-off

![Performance Efficiency Trade-off](artifacts/figures/fig06_performance_tradeoff.png)

The experimental results reveal a trade-off between final model performance and convergence efficiency.

The standard agent achieves better early-stage convergence, while the memory-augmented agent achieves better mean final performance and lower observed variability.

This motivates further research into adaptive memory retrieval and research policies that balance immediate experimental gains against long-term knowledge accumulation.

## 7. Repository Structure

| Directory | Description |
|---|---|
| `src/` | Research agents, memory mechanisms, training, evaluation, and benchmark orchestration. |
| `tests/` | Unit and integration tests. |
| `configs/` | Baseline and experimental configurations. |
| `research/` | Research methodology and protocol documentation. |
| `artifacts/figures/` | Scientific figures and architecture diagrams. |
| `artifacts/results/` | Published benchmark results and experimental histories. |
| `artifacts/provenance/` | Experimental provenance and dataset fingerprints. |
| `data/` | Locally prepared datasets, excluded from version control. |
| `results/` | Generated experimental outputs, excluded from version control. |

## 8. Installation and Reproducibility

### Clone the repository

```bash
git clone https://github.com/khadija570/memory-augmented-autoresearch-.git
cd memory-augmented-autoresearch-
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Prepare the dataset

```bash
python -m src.prepare_data
```

### Train the original baseline

```bash
python -m src.train --config configs/baseline.json --max_steps 300 --eval_interval 50 --eval_batches 20 --output_dir results/baseline
```

### Configure the research LLM

Set the `GEMINI_API_KEY` environment variable before executing LLM-based research strategies.

Never commit API credentials to the repository.

### Inspect the formal benchmark plan

```bash
python -m src.benchmark_cli plan --config configs/benchmark_v2.json --runs 3 --budget 10
```

### Execute a small benchmark

```bash
python -m src.benchmark_cli run --config configs/benchmark_v2.json --runs 1 --budget 2 --confirm
```

### Execute the formal benchmark

```bash
python -m src.benchmark_cli run --config configs/benchmark_v2.json --runs 3 --budget 10 --confirm
```

GPU acceleration is recommended for model training. Deterministic CUDA execution requires the appropriate environment configuration, including `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

LLM-generated proposals and API availability may vary between executions. Exact replication of the autonomous research trajectories is therefore not guaranteed.

## 9. Scientific Transparency

The repository provides selected experimental evidence to support independent inspection of the reported findings.

Available artifacts include:

- Formal benchmark configurations and execution plans.
- Individual research session histories.
- Structured experimental memory records.
- Aggregated performance and computational metrics.
- Held-out evaluation results.
- Dataset fingerprints and experimental provenance.
- Original and amended held-out evaluation protocols.

The original baseline was omitted from the initial saved evaluation manifest. It was subsequently restored through a documented protocol amendment after the nine experimental test results had been observed.

The original protocol and experimental results are preserved for transparency.

Model checkpoints and datasets are excluded from the published repository to maintain a lightweight distribution.

## 10. Limitations

Several limitations should be considered when interpreting the results:

- Only three research sessions were conducted per strategy.
- The target model is a small language model trained on TinyStories.
- Each training experiment is restricted to 300 optimization steps.
- The search space contains only three hyperparameters.
- Training uses a fixed random seed.
- Held-out evaluation uses sampled batches rather than the complete test dataset.
- The contribution of each memory component has not been isolated through ablation studies.
- Only one research LLM is used in the formal benchmark.
- Experimental memory improves the context available to the agent but does not modify the research LLM's parameters.

Consequently, this project demonstrates memory-augmented autonomous experimentation rather than full recursive self-improvement.

## 11. Future Research Directions

### Memory Ablation Studies

Evaluate episodic, semantic, and failure memory independently to identify their respective contributions.

### Adaptive Memory Retrieval

Investigate retrieval mechanisms that dynamically select relevant experimental knowledge according to the current research objective.

### Meta-Research Policies

Develop agents capable of evaluating and improving their own hypothesis-generation and experiment-selection strategies.

### Long-Horizon Autonomous Research

Extend the experimental budget to investigate whether structured memory becomes increasingly beneficial over longer research trajectories.

### Generalization and Transfer

Study whether experimental knowledge can transfer across datasets, model architectures, and research tasks.

### Toward Recursive Self-Improvement

Investigate mechanisms through which autonomous agents can improve their research policies, memory representations, and decision-making processes using accumulated experimental evidence.

## 12. Related Work

This project draws inspiration from research on autonomous experimentation, language models, and memory-augmented agents.

- Andrej Karpathy — [Autoresearch](https://github.com/karpathy/autoresearch).
- Eldan and Li — [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759).
- Shinn et al. — [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366).
- Bergstra and Bengio — [Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html).

## 13. Author

**Khadija El Gourain**

Final-year Engineering Student  
Data Science, Big Data and Artificial Intelligence  
National School of Applied Sciences (ENSA), Agadir, Morocco

Research interests: Large Language Models, Autonomous Research Agents, Agentic AI, Experimental Memory, and Recursive Self-Improvement.

GitHub: [khadija570](https://github.com/khadija570)

---

*An exploratory research project investigating how structured experimental knowledge can contribute to more effective autonomous AI research.*