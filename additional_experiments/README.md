# Additional experiments

This folder holds the code and the results of the experiments that were added in the revision of December 2026. It covers the baselines trained with supervised fine-tuning and with the RaR rewards, further tests of the reward settings, further judges, a larger test set and a longer output limit.

## Check the tables

```bash
python analysis/compute_tables.py > tables.md
```

The script needs only Python and NumPy and takes a few seconds. It recomputes Tables 2 and 3 of the paper and Supplementary Tables 10, 11, 14 to 19, 21, 22 and 25 from the stored verdicts. Its output is saved in [`analysis/tables.md`](analysis/tables.md). Intervals and P values use random draws, so the last digit can differ slightly from the printed tables.

## Contents

| Folder | Content |
|---|---|
| `training/train_sft_hybrid_complexity.py` | SFT, Hybrid and Complexity, with options for the changed reward settings and for SFT without synthetic traces |
| `training/train_rar.py` | RaR-Explicit and RaR-Implicit |
| `evaluation/` | Generation of the answers, all judges, multiple choice questions and data checks |
| `analysis/` | The script above and its output |
| `results/test_set/` | `prompt_id` of HealthBench and the points of each criterion for the 500 rows and the 234 further prompts |
| `results/answers/` | Answers of all models |
| `results/verdicts/` | Verdict and short justification of the judge for every criterion |
| `results/multiple_choice/` | Chosen options and answers for 1,131 questions of MedMCQA and MedQA |
| `results/physician_agreement/` | Verdicts of the judges next to the physician labels of HealthBench, 3,182 rows |
| `results/data_checks/` | Second labels of the heart filter, check of the reasoning traces, RaR-Implicit grades |
| `results/training_logs/` | Rewards of 12,000 training answers and the log of every training step |

The answers and verdicts are compressed JSON lines, one line per answer. `python -c "import gzip; print(gzip.open('results/answers/rows_500/sft.jsonl.gz','rt',encoding='utf-8').readline())"` prints the first line of a file.

## Scoring rounds

| Name | Content |
|---|---|
| `main_round` | 500 rows, all models of Table 2, March 2026 |
| `rows_500` | The same 500 rows, all of our models scored in one round in December 2026 |
| `rows_234` | The heart prompts of HealthBench outside these rows. Together with the 174 prompts of the 500 rows they make 408 prompts |
| `one_row_per_prompt` | One row for each of the 174 prompts |
| `limit_3072` | The 174 prompts with an output limit of 3,072 tokens in place of 1,024 |

The hosted judge is GPT-OSS-120B on Groq. `gpt_oss_120b_own_server` is the same model on our own NVIDIA H200 GPU. Names that end in `_again` are Hybrid and Complexity trained again with the same number of steps and the same judge server as the RaR baselines.

One answer of Kimi-K2 in the main round (`sample_idx` 235) was lost to an error of the provider and counts as not passed.

## Run the evaluation again

The texts of the HealthBench prompts and rubrics are not copied here, so that the benchmark does not leak into future training data. The first command downloads the public file and rebuilds the inputs.

```bash
cd evaluation
python rebuild_prompts.py
python generate_answers_rows_234.py items_extra.json answers base=base hybrid=PATH_TO_ADAPTER
GROQ=1 GROQ_API_KEY=... python judge_answers.py items_extra.json 6 answers/hybrid.jsonl
```

Without `GROQ=1` the judge script expects a server with the OpenAI interface on port 18322, for example `vllm serve openai/gpt-oss-120b --port 18322`.

## Training

```bash
cd training
RUN_TAG=hybrid JUDGE_BASE_URL=http://127.0.0.1:18322/v1 python train_sft_hybrid_complexity.py --only-grpo --reward-type hybrid
RUN_TAG=sft_without_traces SFT_TRACES=0 python train_sft_hybrid_complexity.py --only-sft
JUDGE_BASE_URL=http://127.0.0.1:18322/v1 python train_rar.py --reward-type rar_implicit
```

The scripts read the training data from `rar-dataset-results/rar_medicine_with_synthetic_reasoning_2026-02-09-06-26-40.jsonl`, which is the dataset file in the main folder of this repository without the prefix `(dataset)`. `R_ALPHA`, `R_LAMBDA` and `R_BONUS` change the reward settings. All GRPO runs start from the base model.

## Not included

The ratings of the clinicians are not part of this folder. The trained adapters are too large for this repository and are available on request.
