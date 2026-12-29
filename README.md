# Variance-Aware Rubric Rewards for Heart-Focused Medical QA with GRPO

<p align="center">
  <img src="evaluation_animation.gif" alt="Cumulative accuracy of all evaluated models across 500 held-out heart-related HealthBench samples" width="800">
</p>

---

**Improving Heart-Focused Medical Question Answering in LLMs via Variance-Aware Rubric Rewards with Group Relative Policy Optimization**

Arash Ahmadi\*, Parisa Masnadi Khiabani\*, Sarah Sharif, Charles Nicholson, David Ebert, Mike Banad

<sub>School of Electrical and Computer Engineering, University of Oklahoma · Data Science and Analytics Institute, University of Oklahoma · School of Industrial and Systems Engineering, University of Oklahoma · Office of Responsible Artificial Intelligence (ORAI), University of Arizona · INQUIRE Laboratory, University of Oklahoma · Data Institute for Societal Challenges (DISC), University of Oklahoma</sub>

<sub>\*Co-first authors with equal contribution. Correspondence: bana@ou.edu</sub>

---

## Abstract

Large language models can support medical question answering, yet clinical use is limited by privacy, cost and reliability. This repository contains the training and evaluation pipeline of a GRPO framework that trains Qwen3-14B with rubric feedback for heart-related medical questions. We propose a **Variance-Aware Reward Framework** that replaces binary rubric aggregation and single overall scoring with continuous rewards computed from the outcome of every criterion.

On a held-out heart-related subset of HealthBench (500 evaluation rows from 174 prompts, seed 42), our best GRPO variant improves accuracy from **0.362 to 0.502** (+38.7%) and F1 from **0.532 to 0.668** (+25.7%) relative to the base model. This is close to GPT-OSS-120B (0.508) at the same limit of 1,024 output tokens. The final model runs on a single workstation GPU with 4-bit quantization and LoRA adapters, which allows private local use. It is a research model and not a medical device.

## Results

The answers of all models, the verdict of the judge for every criterion and a script that recomputes the tables are in [`additional_experiments/`](additional_experiments/README.md).

### Full Model Comparison

An answer passes when it gets more than half of the possible positive points of its rubric. Accuracy is the share of answers that pass. Precision is always 1 in this setting, so F1 follows from accuracy. The intervals are computed with a bootstrap by prompt.

| Model | Accuracy | 95% CI | F1 | 95% CI |
|-------|----------|--------|-----|--------|
| Kimi-K2 (~1T params) | **0.570** | [0.505, 0.635] | **0.726** | [0.671, 0.776] |
| GPT-OSS-120B | 0.508 | [0.438, 0.576] | 0.674 | [0.610, 0.731] |
| **Qwen3-14B GRPO (Complexity)** | **0.502** | [0.430, 0.572] | **0.668** | [0.601, 0.728] |
| **Qwen3-14B GRPO (Hybrid)** | **0.498** | [0.429, 0.563] | **0.665** | [0.601, 0.720] |
| Qwen3-14B GRPO (RaR-Implicit)\* | 0.490 | [0.420, 0.558] | 0.658 | [0.591, 0.716] |
| Qwen3-14B GRPO (RaR-Explicit)\* | 0.478 | [0.409, 0.545] | 0.647 | [0.581, 0.705] |
| MedGemma-27B | 0.448 | [0.378, 0.518] | 0.619 | [0.548, 0.682] |
| Gemma3-12B | 0.442 | [0.373, 0.512] | 0.613 | [0.543, 0.677] |
| Phi4-14B | 0.442 | [0.370, 0.514] | 0.613 | [0.540, 0.679] |
| Llama-4-Scout-17B | 0.432 | [0.365, 0.499] | 0.603 | [0.535, 0.666] |
| Llama-3.3-70B | 0.398 | [0.335, 0.461] | 0.569 | [0.502, 0.631] |
| MedGemma-4B | 0.396 | [0.324, 0.467] | 0.567 | [0.489, 0.636] |
| Llama-4-Maverick-17B | 0.390 | [0.322, 0.458] | 0.561 | [0.487, 0.628] |
| Qwen3-14B Base | 0.362 | [0.296, 0.429] | 0.532 | [0.457, 0.600] |
| Qwen3-14B SFT\* | 0.332 | [0.268, 0.398] | 0.498 | [0.423, 0.569] |
| MedGemma-1.5-4B | 0.322 | [0.258, 0.388] | 0.487 | [0.411, 0.559] |

\* Scored in a later round, in which the base model reached 0.376.

At 1,024 output tokens we found no significant difference between our two models and GPT-OSS-120B. Many answers of GPT-OSS-120B are cut off at this limit. With 3,072 tokens it is clearly better (0.747, against 0.494 for Complexity, 0.489 for Hybrid and 0.391 for the base model).

### Improvement Over the Base Model

| Model | Acc Δ | Acc Δ% | F1 Δ | F1 Δ% |
|-------------|-------|--------|------|--------|
| GRPO (Complexity) | +0.140 | +38.7% | +0.137 | +25.7% |
| GRPO (Hybrid) | +0.136 | +37.6% | +0.133 | +25.1% |
| GRPO (RaR-Implicit)\* | +0.114 | +30.3% | +0.111 | +20.3% |
| GRPO (RaR-Explicit)\* | +0.102 | +27.1% | +0.100 | +18.4% |
| SFT\* | -0.044 | -11.7% | -0.048 | -8.8% |

\* Relative to the base model of the same later round.

All four GRPO rewards improve the base model, while SFT alone does not. The differences between our rewards and the two RaR rewards are not significant. An earlier version of this page listed lower values for the RaR models (0.396 and 0.412). They came from an unintentional bug in the training script of these baselines. Both models were trained again with the corrected script, and the values above replace the old ones.

### Per-Criterion Evaluation Visualization

The animation below shows how four of the models satisfy or miss individual rubric criteria on the evaluation prompts. The animation at the top of this page shows the main scoring round of March 2026 and still has the earlier RaR values. If the video does not play inline, [click here to view or download it](criteria_animation.mp4).

<p align="center">
  <video src="criteria_animation.mp4" controls width="800">
  </video>
</p>

## Approach

The pipeline covers data curation, reinforcement learning with GRPO and comparative evaluation. Supervised fine-tuning (SFT) is a separate baseline. The GRPO runs start from the base model.

### Data Curation

Training data comes from [RaR-Medicine](https://huggingface.co/datasets/google/rar-medicine), a dataset of medical questions with reference answers and rubric annotations. Each rubric defines criteria that a good response should satisfy (positive criteria with positive point values) and behaviors it should avoid (negative criteria with negative point values). We filter the full corpus to heart-related queries using a dedicated classifier built on MedGemma 3:27B. The classifier assigns a binary heart-related label along with a theme category (e.g., heart attack, hypertension, arrhythmia) and keyword evidence grounded in the original query text. A keyword verification step ensures that the classifier's decisions are traceable to actual content in the prompt rather than hallucinated associations.

The filtered heart-related subset is augmented with synthetic reasoning traces generated by MedGemma 3:27B. These traces provide step-by-step clinical reasoning that connects the question to the reference answer, written in continuous prose. The training split is then divided into two random halves of 904 questions, one for SFT and one for GRPO. SFT learns from the reference answers and the reasoning traces. GRPO uses only the questions and the rubric scores of its own answers.

Evaluation uses a separate held-out dataset, [HealthBench](https://github.com/openai/healthbench), which provides 5,000 multi-turn medical conversations with rubric criteria written by 262 physicians from 26 medical specialties and 60 countries, with over 48,000 unique rubric criteria spanning seven clinical themes and five behavioral axes. Most of its conversations were generated with a language model, and the rest come from physician red teaming and health search queries. We evaluate on 500 heart-related rows, which come from 174 prompts.

### Supervised Fine-Tuning (SFT)

The SFT baseline teaches the model a structured output format that separates reasoning from recommendations. Responses are formatted with explicit `<start_working_out>` / `<end_working_out>` tags for the reasoning trace and `<SOLUTION>` / `</SOLUTION>` tags for the final answer. Instruction tokens (everything before the reasoning section) are masked during training so the model only learns to generate responses, not to memorize prompts. The model uses LoRA adapters (rank 16, alpha 32) targeting all attention and MLP projections, with gradient checkpointing and 4-bit quantization to keep training feasible on academic hardware.

### Group Relative Policy Optimization (GRPO)

GRPO starts from the base model and optimizes response quality against rubric-based rewards. GRPO avoids a separate critic/value model and instead computes advantages from relative scores among sampled completions for each prompt. This reduces memory requirements compared to PPO-style methods and fits reward settings where relative ranking is more reliable than absolute calibration.

For each training prompt, the model generates $G=6$ completions. A judge model (GPT-OSS-120B, served via the Groq inference platform) evaluates each completion against every rubric criterion independently, returning a binary present/absent decision per criterion. The criterion-level verdicts are aggregated into positive and negative scores, which are then transformed into a scalar reward through one of the reward shaping functions described below.

Training focuses on prompts with more than three rubric criteria, filtering out trivially simple examples that would produce uninformative reward signals. Each reward variant trains for 1,000 GRPO steps (~26 hours on a single NVIDIA RTX 6000 PRO). The Complexity run was continued from the Hybrid model, so it has 2,000 steps in total. Runs with equal training are listed in [`additional_experiments/`](additional_experiments/README.md).

### Reward Functions

A central challenge in applying GRPO to rubric-based tasks is that naive binary rewards (perfect score or zero) produce near-zero variance in each sampled group, collapsing the advantage estimates and preventing learning. Our reward functions address this by preserving partial-credit information and keeping differences between the sampled answers visible.

**Hybrid Reward.** This function combines a continuous base reward proportional to the normalized rubric score with a discrete perfection bonus:

$$r_{\text{hybrid}} = \max(0,\; 15 \cdot s_{\text{norm}} - 4.5 \cdot \rho) + 5 \cdot \mathbb{1}[\text{all positive met} \wedge \text{no negative triggered}]$$

The base portion (up to 15 points) scales linearly with the fraction of positive criteria met, with a penalty proportional to the fraction of negative criteria triggered. A 5-point bonus is added only when all positive criteria are satisfied and no negative criteria are triggered. This design provides gradient signal for incremental improvements while maintaining a strong incentive for fully correct and safe responses.

**Complexity-Aware Reward.** This function applies a power-law transformation to the normalized score and scales the result by a logarithmic complexity factor:

$$r_{\text{complexity}} = 20 \cdot \hat{s}^{1.2} \cdot \left(1 + 0.2 \cdot \frac{\log(1 + n_c)}{\log(26)}\right)$$

where $\hat{s} = \max(0,\; s_{\text{norm}} - 0.5\rho)$ is the penalty-adjusted score and $n_c$ is the number of rubric criteria. The convex power curve ($\alpha = 1.2$) emphasizes high-quality responses. The complexity factor is the same for all answers to one prompt, so it cancels when GRPO normalizes the rewards of a group. The working part of this reward is therefore the exponent and the penalty.

## Dataset

The repository includes the heart-related RaR-Medicine dataset used for training:

**[`(dataset) rar_medicine_with_synthetic_reasoning_2026-02-09-06-26-40.jsonl`](<(dataset) rar_medicine_with_synthetic_reasoning_2026-02-09-06-26-40.jsonl>)**

| Property | Value |
|----------|-------|
| Records | 2,206 |
| Format | JSONL |
| Size | ~16 MB |
| Splits | train (1,808) · val (204) · test (194) |
| Heart themes | 14 cardiac categories |
| Source | Filtered from [RaR-Medicine](https://huggingface.co/datasets/google/rar-medicine) |
| Classifier | MedGemma 3:27B |
| Reasoning traces | MedGemma 3:27B |

Each record contains a medical question, a reference answer, a set of signed rubric criteria (positive for desired behaviors, negative for pitfalls), verified heart-related classification metadata, and a synthetic reasoning trace. The train split is divided into two halves for SFT and GRPO. No record is shared, although six question texts occur in both halves.

See [DATASET.md](DATASET.md) for the full schema, field descriptions, theme list, and example records.

**[HealthBench](https://github.com/openai/healthbench)** (evaluation): A held-out medical benchmark with 5,000 multi-turn conversations and rubric annotations from 262 physicians in 26 medical specialties and 60 countries. We evaluate on 500 heart-related rows from 174 prompts. No HealthBench data appears in the training pipeline.

## Usage

### Prerequisites

Training was conducted on a single NVIDIA RTX 6000 PRO (Blackwell Workstation Edition, 600W TDP). The 4-bit quantized model with LoRA adapters can also be served on other workstation GPUs for inference. A Groq API key is required for the LLM judge during GRPO training and for frontier model evaluation.

```bash
pip install unsloth torch pandas numpy datasets trl pydantic seaborn matplotlib scikit-learn groq pyarrow
export GROQ_API_KEY="your-key-here"
```

### Running the Full Pipeline

The script below is the one that trained the published Hybrid and Complexity models. The scripts of the later runs are in [`additional_experiments/training/`](additional_experiments/training/).

The main script `Hybrid-Complexity-Qwen3-14B.py` supports modular execution through command-line flags:

```bash
# SFT, GRPO and evaluation in one call
python Hybrid-Complexity-Qwen3-14B.py --both-sft-grpo --eval-local --eval-groq

# Quick verification (5 SFT steps + 5 GRPO steps + limited eval)
python Hybrid-Complexity-Qwen3-14B.py --smoke-train

# SFT only
python Hybrid-Complexity-Qwen3-14B.py --only-sft

# GRPO only
python Hybrid-Complexity-Qwen3-14B.py --only-grpo --reward-type hybrid

# Evaluation only (requires existing checkpoints)
python Hybrid-Complexity-Qwen3-14B.py --only-eval --eval-local --eval-groq

# Run both reward types sequentially
python Hybrid-Complexity-Qwen3-14B.py --both-sft-grpo --reward-type all
```

### Key Options

| Flag | Description |
|------|-------------|
| `--reward-type {hybrid,complexity,all}` | Reward function for GRPO training (default: hybrid) |
| `--sft-steps N` | Override SFT training steps (default: 500) |
| `--grpo-steps N` | Override GRPO training steps (default: 1000) |
| `--eval-samples N` | Number of evaluation samples (default: 500) |
| `--gpu N` | Explicitly select a GPU index |
| `--gpu-failover` | Automatically retry on another GPU after OOM |
| `--skip-smoke-test` | Skip pre-training model verification |
| `--smoke-train` | Minimal pipeline verification (5 steps each) |

### Training Configuration

| Parameter | SFT | GRPO |
|-----------|-----|------|
| Batch size | 4 (×4 gradient accumulation = 16 effective) | 1 prompt, 6 completions per prompt |
| Learning rate | 2×10⁻⁴ | 5×10⁻⁶ |
| Optimizer | AdamW 8-bit | AdamW 8-bit |
| Max sequence length | 4,096 tokens | 1,024 token completions |
| Steps | 500 (16 examples each, about 9 passes over 904 questions) | 1,000 |
| LoRA rank | 16 (alpha 32) | 16 (alpha 32) |
| Quantization | 4-bit | 4-bit |
| Wall-clock time | ~2 hours | ~26 hours |

### GPU Auto-Selection

The script automatically queries `nvidia-smi` for GPU utilization and selects the GPU with the most free memory and less than 30% utilization. If `--gpu-failover` is enabled and training crashes with an out-of-memory error, the script automatically relaunches itself on the next available GPU with sufficient memory.

## Citation

If you use this code, dataset, or methodology in your research, please cite:

```bibtex
@article{ahmadi2026variance,
  title={Improving Heart-Focused Medical Question Answering in LLMs via Variance-Aware Rubric Rewards with GRPO},
  author={Ahmadi, Arash and Masnadi Khiabani, Parisa and Sharif, Sarah and Nicholson, Charles and Ebert, David and Banad, Mike},
  year={2026}
}
```

## License

Please refer to the individual dataset licenses for [RaR-Medicine](https://huggingface.co/datasets/google/rar-medicine) and [HealthBench](https://github.com/openai/healthbench). The training code in this repository is provided for research purposes.

---

## License scope

Original INQUIRE Lab code is licensed under PolyForm Noncommercial License 1.0.0. Original INQUIRE Lab datasets, figures, and documentation are licensed under CC BY-NC 4.0. See [LICENSE](LICENSE) for scope and the full license texts. Materials from other rights holders retain their original terms.
