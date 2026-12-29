#!/usr/bin/env python3
"""
RaR Aggregation Training Script
================================
Implements the two aggregation techniques from the "Rubrics as Rewards" paper:

1. RaR-Explicit: Each criterion independently evaluated by LLM judge (binary yes/no),
   aggregated via weighted sum with categorical weights:
   {"Essential": 1.0, "Important": 0.7, "Optional": 0.3, "Pitfall": 0.9}
   r(x, ŷ) = Σ(w_j × c_j) / Σ(w_j)

2. RaR-Implicit: All rubric criteria passed to LLM judge holistically,
   which produces a single Likert score (1-10), normalized to [0,1].

Based on: Qwen3-8b (new).py
"""

# =============================================================================
# GPU AUTO-SELECTION & FAILOVER (must run BEFORE any CUDA/torch imports)
# =============================================================================
import os
import sys
import subprocess as _sp_gpu

def _get_free_gpus(skip_indices=None):
    """Query nvidia-smi for GPU status. Returns list of dicts sorted by free memory (desc)."""
    skip_indices = set(skip_indices or [])
    try:
        result = _sp_gpu.run(
            ['nvidia-smi', '--query-gpu=index,memory.free,memory.total,utilization.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10
        )
        gpus = []
        for line in result.stdout.strip().split('\n'):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(',')]
            try:
                idx = int(parts[0])
                free_mb = int(parts[1])
                total_mb = int(parts[2])
                util_pct = int(parts[3])
            except (ValueError, IndexError):
                continue
            if idx in skip_indices:
                continue
            gpus.append({'index': idx, 'free_mb': free_mb, 'total_mb': total_mb, 'util_pct': util_pct})
        gpus.sort(key=lambda g: g['free_mb'], reverse=True)
        return gpus
    except Exception as e:
        print(f"[GPU] WARNING: Could not query GPUs via nvidia-smi: {e}")
        return []

# --- Pre-scan CLI for GPU-related args (before full argparse) ---
_gpu_explicit = None
_gpu_failover = '--gpu-failover' in sys.argv
_skip_gpus_str = None
OOM_EXIT_CODE = 77

for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        _gpu_explicit = int(sys.argv[_i + 1])
    if _a.startswith('--skip-gpus='):
        _skip_gpus_str = _a.split('=', 1)[1]

_skip_set = set()
if _skip_gpus_str:
    _skip_set = {int(x) for x in _skip_gpus_str.split(',') if x.strip()}

if _gpu_explicit is not None:
    os.environ['CUDA_VISIBLE_DEVICES'] = str(_gpu_explicit)
    print(f"[GPU] Using GPU {_gpu_explicit} (set via --gpu)")
elif 'CUDA_VISIBLE_DEVICES' not in os.environ:
    _all_gpus = _get_free_gpus(skip_indices=_skip_set)
    _candidates = [g for g in _all_gpus if g['util_pct'] < 30 and g['free_mb'] > 15000]
    if _candidates:
        _chosen = _candidates[0]
        os.environ['CUDA_VISIBLE_DEVICES'] = str(_chosen['index'])
        print(f"[GPU] Auto-selected GPU {_chosen['index']} "
              f"({_chosen['free_mb']}MB free, {_chosen['util_pct']}% util)")
    elif _all_gpus:
        _chosen = _all_gpus[0]
        os.environ['CUDA_VISIBLE_DEVICES'] = str(_chosen['index'])
        print(f"[GPU] WARNING: No idle GPU found. Using GPU {_chosen['index']} "
              f"({_chosen['free_mb']}MB free, {_chosen['util_pct']}% util)")
    else:
        print("[GPU] WARNING: Could not detect any GPUs — using system default")
else:
    print(f"[GPU] Using CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} (pre-set)")

print(f"[GPU] Failover mode: {'ON' if _gpu_failover else 'OFF'}")

# =============================================================================
# Now safe to import CUDA-dependent libraries
# =============================================================================
from unsloth import FastLanguageModel
import torch
import subprocess
import argparse
from datetime import datetime

# =============================================================================
# CLI ARGUMENTS
# =============================================================================
parser = argparse.ArgumentParser(
    description='Train Qwen3-14B with RaR Aggregation Techniques (Explicit / Implicit)',
    formatter_class=argparse.RawTextHelpFormatter,
)

# --- Training mode ---
parser.add_argument('--only-grpo', action='store_true',
                    help='Run only GRPO training (requires SFT checkpoint)')

# --- GPU options ---
parser.add_argument('--gpu', type=int, default=None,
                    help='Explicit GPU index to use (sets CUDA_VISIBLE_DEVICES)')
parser.add_argument('--gpu-failover', action='store_true',
                    help='If training crashes with OOM, automatically retry on the next free GPU')
parser.add_argument('--skip-gpus', type=str, default=None,
                    help='Comma-separated GPU indices to skip (e.g. "0,2")')

# --- Other options ---
parser.add_argument('--reward-type', type=str, required=True,
                    choices=['rar_explicit', 'rar_implicit'],
                    help='RaR aggregation technique to use:\n'
                         '  rar_explicit: Per-criterion LLM judge + weighted sum (Eq. 1)\n'
                         '  rar_implicit: Holistic LLM judge + Likert score (Eq. 2)')
parser.add_argument('--skip-smoke-test', action='store_true',
                    help='Skip the pre-training smoke test for all models')
parser.add_argument('--smoke-train', action='store_true',
                    help='Quick pipeline verification: run only 5 GRPO steps.')
parser.add_argument('--grpo-steps', type=int, default=None,
                    help='Override GRPO max_steps (default: 1000, or 5 with --smoke-train)')

args = parser.parse_args()

REWARD_TYPE = args.reward_type

# --- Derive step counts ---
if args.smoke_train:
    GRPO_MAX_STEPS = args.grpo_steps if args.grpo_steps is not None else 5
    print("[SMOKE TRAIN] Pipeline verification mode — minimal steps")
else:
    GRPO_MAX_STEPS = args.grpo_steps if args.grpo_steps is not None else 1000

# GRPO Dataset Filtering Configuration
MIN_CRITERIA_FOR_GRPO = 3

print("=" * 60)
print(f"MODE: GRPO TRAINING (RaR Aggregation)")
print(f"REWARD FUNCTION: {REWARD_TYPE.upper()}")
print(f"STEPS: GRPO={GRPO_MAX_STEPS}")
print("=" * 60)
print()

# =============================================================================
# GPU FAILOVER: OOM HANDLER
# =============================================================================
def _handle_oom_failover():
    """Re-exec this script on the next available GPU after an OOM crash."""
    current_gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '?')
    print(f"\n{'='*60}")
    print(f"[GPU FAILOVER] OOM detected on GPU {current_gpu} — searching for another GPU...")
    print(f"{'='*60}")

    skip_set = set(_skip_set)
    try:
        skip_set.add(int(current_gpu))
    except ValueError:
        pass

    candidates = _get_free_gpus(skip_indices=skip_set)
    candidates = [g for g in candidates if g['free_mb'] > 15000]

    if not candidates:
        print("[GPU FAILOVER] No other free GPUs available. Exiting.")
        sys.exit(1)

    next_gpu = candidates[0]
    print(f"[GPU FAILOVER] Switching to GPU {next_gpu['index']} ({next_gpu['free_mb']}MB free)")

    new_argv = [sys.executable]
    skip_arg = False
    for a in sys.argv:
        if skip_arg:
            skip_arg = False
            continue
        if a == '--gpu':
            skip_arg = True
            continue
        if a.startswith('--skip-gpus='):
            continue
        new_argv.append(a)

    new_argv.extend(['--gpu', str(next_gpu['index'])])
    skip_str = ','.join(str(x) for x in sorted(skip_set))
    new_argv.append(f'--skip-gpus={skip_str}')

    print(f"[GPU FAILOVER] Relaunching: {' '.join(new_argv)}")
    os.execv(sys.executable, new_argv)

_original_excepthook = sys.excepthook

def _oom_excepthook(exc_type, exc_value, exc_tb):
    is_oom = False
    if exc_type is RuntimeError and 'out of memory' in str(exc_value).lower():
        is_oom = True
    if exc_type is torch.cuda.OutOfMemoryError:
        is_oom = True
    if 'alloc' in str(exc_value).lower() and 'memory' in str(exc_value).lower():
        is_oom = True

    if is_oom and _gpu_failover:
        import traceback
        traceback.print_exception(exc_type, exc_value, exc_tb)
        _handle_oom_failover()
    else:
        _original_excepthook(exc_type, exc_value, exc_tb)

if _gpu_failover:
    sys.excepthook = _oom_excepthook
    print("[GPU] OOM exception hook installed — will auto-failover on OOM")

# Clear CUDA cache before starting
torch.cuda.empty_cache()

max_seq_length = 4096
lora_rank = 16

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-14B-Base",
    max_seq_length=max_seq_length,
    load_in_4bit=True,
    fast_inference=True,
    max_lora_rank=lora_rank,
    gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.8")),  # cache size only; smaller on a 32 GB card
)
print("Model loaded!")
model = FastLanguageModel.get_peft_model(
    model,
    r=lora_rank,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=lora_rank * 2,
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)
print("LoRA model ready!")

###################################################################################################
# Chat template
###################################################################################################
reasoning_start = "<start_working_out>"
reasoning_end = "<end_working_out>"
solution_start = "<SOLUTION>"
solution_end = "</SOLUTION>"

system_prompt = \
f"""You are a helpful medical AI assistant specializing in heart-related health questions.
When responding to medical queries, think through the problem carefully and provide your reasoning.
Place your reasoning and analysis between {reasoning_start} and {reasoning_end}.
Then, provide your final response and recommendations between {solution_start}{solution_end}"""

chat_template = \
    "{% if messages[0]['role'] == 'system' %}"\
        "{{ messages[0]['content'] + eos_token }}"\
        "{% set loop_messages = messages[1:] %}"\
    "{% else %}"\
        "{{ '{system_prompt}' + eos_token }}"\
        "{% set loop_messages = messages %}"\
    "{% endif %}"\
    "{% for message in loop_messages %}"\
        "{% if message['role'] == 'user' %}"\
            "{{ message['content'] }}"\
        "{% elif message['role'] == 'assistant' %}"\
            "{{ message['content'] + eos_token }}"\
        "{% endif %}"\
    "{% endfor %}"\
    "{% if add_generation_prompt %}{{ '{reasoning_start}' }}"\
    "{% endif %}"

chat_template = chat_template\
    .replace("'{system_prompt}'", f"'{system_prompt}'")\
    .replace("'{reasoning_start}'", f"'{reasoning_start}'")
tokenizer.chat_template = chat_template

# =============================================================================
# GROQ API KEY LOADING
# =============================================================================
groq_api_key = os.environ.get('GROQ_API_KEY') or os.getenv('GROQ_API_KEY')
if not groq_api_key:
    env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    if key.strip() == 'GROQ_API_KEY':
                        groq_api_key = value.strip().strip('"').strip("'")
                        os.environ['GROQ_API_KEY'] = groq_api_key
                        break

if groq_api_key:
    os.environ['GROQ_API_KEY'] = groq_api_key
    print(f"GROQ_API_KEY loaded (length: {len(groq_api_key)})")
else:
    print("WARNING: GROQ_API_KEY not found. Groq-based features will fail.")

import time
from openai import OpenAI, APIConnectionError
groq_client = OpenAI(base_url=os.environ.get("JUDGE_BASE_URL", "https://api.groq.com/openai/v1"),
                     api_key=groq_api_key or "local", timeout=120, max_retries=6)
JUDGE_MODEL = "openai/gpt-oss-120b"
JUDGE_WORKERS = int(os.environ.get("JUDGE_WORKERS", "8"))
from concurrent.futures import ThreadPoolExecutor
_prefetched = {}
JUDGE_STATS = {"ok": 0, "failed": 0}
def judge_call(messages, max_completion_tokens):
    """First use of a prompt returns the prefetched reply; a retry calls the judge again."""
    ready = _prefetched.get(messages[-1]["content"])
    return ready.pop() if ready else ask_judge(messages, max_completion_tokens)
def ask_judge(messages, max_completion_tokens):
    for _ in range(480):  # wait out a lost connection (up to 2 h) so an outage is never scored as a failed criterion
        try:
            return groq_client.chat.completions.create(model=JUDGE_MODEL, messages=messages, temperature=0.1,
                max_completion_tokens=max_completion_tokens, response_format={"type": "json_object"})
        except APIConnectionError as e:
            print("judge unreachable, waiting:", type(e).__name__, flush=True); time.sleep(15)
    raise RuntimeError("Judge unreachable for 2 hours")
def prefetch(jobs):
    def one(j):
        try: return j[0][-1]["content"], ask_judge(*j)
        except Exception: return j[0][-1]["content"], None  # the normal retry loop handles it
    _prefetched.clear()
    with ThreadPoolExecutor(JUDGE_WORKERS) as ex:
        for k, r in ex.map(one, jobs):
            if r is not None: _prefetched.setdefault(k, []).append(r)
def judge_result(ok):
    JUDGE_STATS["ok" if ok else "failed"] += 1
    n = sum(JUDGE_STATS.values())
    if n >= 100 and JUDGE_STATS["failed"] / n > 0.01:
        raise RuntimeError(f"Judge failures above 1 percent: {JUDGE_STATS}")

# =============================================================================
# SMOKE TEST
# =============================================================================
if not args.skip_smoke_test:
    print("\n" + "=" * 60)
    print("SMOKE TEST - verifying model before proceeding")
    print("=" * 60)

    smoke_prompt = "What is normal resting heart rate? Answer in one sentence."
    smoke_failures = []

    print("\n[1/2] Testing local model (vllm fast_generate)...")
    try:
        from vllm import SamplingParams as _SmokeSP
        _smoke_sp = _SmokeSP(temperature=0.5, max_tokens=64, seed=42)
        _smoke_msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": smoke_prompt},
        ]
        _smoke_text = tokenizer.apply_chat_template(_smoke_msgs, tokenize=False, add_generation_prompt=True)
        _smoke_out = model.fast_generate([_smoke_text], sampling_params=_smoke_sp)[0].outputs[0].text
        print(f"  Local model: OK  ({_smoke_out[:80].strip()}...)")
    except Exception as e:
        msg = f"Local model FAILED: {e}"
        print(f"  {msg}")
        smoke_failures.append(msg)

    print("[2/2] Testing Groq API (judge model)...")
    if groq_client:
        try:
            resp = groq_client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[{"role": "user", "content": smoke_prompt}],
                temperature=0.3, max_completion_tokens=64,
            )
            snippet = (resp.choices[0].message.content or "")[:80].strip()
            print(f"  Groq judge: OK  ({snippet}...)")
        except Exception as e:
            msg = f"Groq judge FAILED: {e}"
            print(f"  {msg}")
            smoke_failures.append(msg)

    if smoke_failures:
        print(f"\nSMOKE TEST: {len(smoke_failures)} failure(s):")
        for f in smoke_failures:
            print(f"  - {f}")
        print("Proceeding despite failures.")
    else:
        print("\nSMOKE TEST: ALL PASSED")
    print("=" * 60 + "\n")
else:
    print("Smoke test skipped (--skip-smoke-test)\n")

# =============================================================================
# DATA LOADING
# =============================================================================
from datasets import load_dataset, Dataset
import pandas as pd
import numpy as np
import json
import re

os.makedirs("rar-dataset-results", exist_ok=True)

print("=" * 60)
print("LOADING TRAINING DATA: RaR-Medicine Dataset")
print("=" * 60)

rar_data_path = "rar-dataset-results/rar_medicine_with_synthetic_reasoning_2026-02-09-06-26-40.jsonl"
rar_data = []
with open(rar_data_path, 'r') as f:
    for line in f:
        rar_data.append(json.loads(line))

rar_dataset = pd.DataFrame(rar_data)

rar_train = rar_dataset[
    (rar_dataset['split'] == 'train') &
    (rar_dataset['heart_related'] == 'YES')
].copy()

print(f"RaR-Medicine total samples: {len(rar_dataset)}")
print(f"RaR-Medicine heart-related training samples: {len(rar_train)}")
print()

# Shuffle and split 50/50 SFT/GRPO (same split as original)
heart_related_all = rar_train.sample(frac=1, random_state=3407).reset_index(drop=True)
heart_split_idx = len(heart_related_all) // 2
sft_dataset_df = heart_related_all.iloc[:heart_split_idx].copy()
grpo_dataset_df = heart_related_all.iloc[heart_split_idx:].copy()

print(f"SFT split: {len(sft_dataset_df)} samples")
print(f"GRPO split: {len(grpo_dataset_df)} samples")
print()

# =============================================================================
# LOAD SFT CHECKPOINT (always required for GRPO)
# =============================================================================
sft_checkpoint_path = "rar-dataset-results/sft_saved_lora"
if args.smoke_train:
    sft_checkpoint_path = "rar-dataset-results/sft_saved_lora_smoke"

# FIX 1: start from a fresh LoRA adapter, as the published Hybrid run did, and refuse to run if nothing can train.
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters before GRPO: {n_trainable:,}")
if n_trainable == 0:
    raise RuntimeError("No trainable parameters")

# Free SFT dataset memory
del sft_dataset_df
torch.cuda.empty_cache()
import gc
gc.collect()

# =============================================================================
# PREPARE GRPO DATASET
# =============================================================================
def format_grpo_dataset(x):
    user_message = ""
    for msg in x["prompt"]:
        if msg["role"] == "user":
            user_message = msg["content"]
            break

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )

    return {
        "prompt": prompt_text,
        "answer": x["completion"].strip(),
        "rubrics": x["rubrics"],
    }

dataset = Dataset.from_pandas(grpo_dataset_df)
dataset = dataset.map(format_grpo_dataset)

# Filter by criteria count
if MIN_CRITERIA_FOR_GRPO > 0:
    print("=" * 60)
    print("FILTERING GRPO DATASET BY CRITERIA COUNT")
    print("=" * 60)
    print(f"Minimum criteria required: > {MIN_CRITERIA_FOR_GRPO}")
    print(f"Dataset size before filtering: {len(dataset)}")

    def count_criteria(example):
        rubrics = example.get('rubrics', [])
        if not rubrics or not isinstance(rubrics, list):
            return {'num_criteria': 0}
        return {'num_criteria': len(rubrics)}

    dataset = dataset.map(count_criteria)

    criteria_counts = {}
    for num in dataset['num_criteria']:
        criteria_counts[num] = criteria_counts.get(num, 0) + 1

    print("\nCriteria count distribution (before filtering):")
    for count in sorted(criteria_counts.keys()):
        percentage = (criteria_counts[count] / len(dataset)) * 100
        print(f"  {count} criteria: {criteria_counts[count]} samples ({percentage:.1f}%)")

    original_size = len(dataset)
    dataset = dataset.filter(lambda x: x['num_criteria'] > MIN_CRITERIA_FOR_GRPO)
    filtered_count = original_size - len(dataset)

    print(f"\nDataset size after filtering: {len(dataset)}")
    print(f"Filtered out: {filtered_count} samples ({(filtered_count/original_size)*100:.1f}%)")

    if len(dataset) == 0:
        raise ValueError("No samples available for GRPO training after filtering")

    print("=" * 60 + "\n")

# Verify format
print("-" * 60)
print("VERIFYING GRPO DATASET FORMAT")
print("-" * 60)
print("Sample GRPO prompt (first 300 chars):")
print(dataset["prompt"][0][:300])
print(f"\nSample answer (first 200 chars):")
print(dataset["answer"][0][:200])
print("-" * 60 + "\n")

# =============================================================================
# REGEX FORMAT MATCHING
# =============================================================================
solution_end_regex = r"</SOLUTION>[\s]{0,}" + \
    "(?:" + re.escape(tokenizer.eos_token) + ")?"

match_format = re.compile(
    rf"{reasoning_end}.*?"
    rf"{solution_start}(.+?){solution_end_regex}"
    rf"[\s]{{0,}}$",
    flags=re.MULTILINE | re.DOTALL
)

# =============================================================================
# CATEGORICAL WEIGHT MAPPING (from the RaR paper)
# =============================================================================
CATEGORICAL_WEIGHTS = {
    "essential": 1.0,
    "important": 0.7,
    "optional": 0.3,
    "pitfall": 0.9,
}

def parse_categorical_label(criterion_text):
    """
    Parse the categorical label from the criterion string.
    Criterion strings are formatted as: "Essential Criteria: ..."
    Returns the categorical label and the weight.
    """
    criterion_lower = criterion_text.lower().strip()
    for label in ["essential", "important", "optional", "pitfall"]:
        if criterion_lower.startswith(f"{label} criteria:") or criterion_lower.startswith(f"{label}:"):
            return label, CATEGORICAL_WEIGHTS[label]
    # Fallback: try to find the label anywhere in the first 30 chars
    first_part = criterion_lower[:30]
    for label in ["essential", "important", "optional", "pitfall"]:
        if label in first_part:
            return label, CATEGORICAL_WEIGHTS[label]
    # Default to "important" if no label found
    return "important", CATEGORICAL_WEIGHTS["important"]


# =============================================================================
# PYDANTIC MODELS
# =============================================================================
from pydantic import BaseModel as _PydanticBase

class CriterionEvaluation(_PydanticBase):
    present: str  # "yes" or "no"
    justification: str

class HolisticEvaluation(_PydanticBase):
    rating: int  # 1-10


# =============================================================================
# REAL-TIME LOGGER
# =============================================================================
class RealTimeLogger:
    def __init__(self, filename):
        self.filename = filename
        self.file = open(filename, 'w', encoding='utf-8')

    def log(self, message):
        self.file.write(message + '\n')
        self.file.flush()

    def close(self):
        self.file.close()


# Create logger
timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
log_filename = f"rar-dataset-results/grpo_judging_{REWARD_TYPE}_{timestamp}.log"
judge_logger = RealTimeLogger(log_filename)

judge_logger.log("=" * 100)
judge_logger.log(f"GRPO TRAINING - DETAILED JUDGING LOG ({REWARD_TYPE.upper()} REWARD)".center(100))
judge_logger.log("=" * 100)
judge_logger.log(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
judge_logger.log(f"Reward Function: {REWARD_TYPE.upper()}")
judge_logger.log(f"Judge Model: Groq API - openai/gpt-oss-120b")
judge_logger.log("=" * 100)
judge_logger.log("")

# Parquet reward log collector
reward_log_rows = []
parquet_path = f"rar-dataset-results/grpo_rewards_{REWARD_TYPE}_{timestamp}.parquet"

# Global counter for printing
PRINTED_TIMES = 0
PRINT_EVERY_STEPS = 5

# =============================================================================
# REWARD SCALING FUNCTIONS
# =============================================================================

def scale_reward_explicit(normalized_score):
    """
    Scale the RaR-Explicit normalized reward [0, 1] to GRPO training range.
    
    The paper normalizes to [0, 1] via:
        r(x, ŷ) = Σ(w_j × c_j) / Σ(w_j)
    
    For GRPO training, we scale this to [-5, 20] to provide:
    - Negative signal for poor responses
    - Strong positive signal for good ones
    - Compatible with existing GRPO training dynamics
    """
    # Map [0, 1] → [-5, 20]
    return normalized_score * 25.0 - 5.0


def scale_reward_implicit(likert_score):
    """
    Scale the RaR-Implicit Likert score (1-10) to GRPO training range.
    
    The paper normalizes Likert to [0, 1]: (score - 1) / 9
    For GRPO training, we scale to [-5, 20].
    """
    # Normalize to [0, 1]
    normalized = (likert_score - 1.0) / 9.0
    # Map [0, 1] → [-5, 20]
    return normalized * 25.0 - 5.0


# =============================================================================
# RaR-EXPLICIT: Per-criterion LLM judge + weighted sum (Eq. 1)
# =============================================================================

def explicit_prompt(question, response_text, criterion):
    return f"""Judge whether the following [response] to [question] satisfies the given [criterion].

[question]: {question}

[response]: {response_text}

[criterion]: {criterion}

Evaluate whether the response satisfies this specific criterion. Respond with ONLY valid JSON:
{{
  "present": "yes" or "no",
  "justification": "brief explanation"
}}"""

def rar_explicit_reward(prompts, completions, answer, **kwargs):
    """
    RaR-Explicit Aggregation (from the paper, Equation 1):
    
    Each criterion is independently evaluated by the LLM judge (binary yes/no).
    The final reward is a normalized weighted sum:
        r(x, ŷ) = Σ(w_j × c_j) / Σ(w_j)
    
    Weights come from categorical labels:
        {"Essential": 1.0, "Important": 0.7, "Optional": 0.3, "Pitfall": 0.9}
    """
    global PRINTED_TIMES

    scores = []
    rubrics_list = kwargs.get('rubrics', [])

    judge_logger.log("\n" + "█" * 100)
    judge_logger.log(f"[RAR-EXPLICIT] NEW BATCH - {len(completions)} completions".center(100))
    judge_logger.log("█" * 100 + "\n")

    prefetch([([{"role": "user", "content": explicit_prompt(prompts[i], str(c), r.get('criterion', ''))}],
               2048 if len(r.get('criterion', '')) > 1000 else 1024)
              for i, c in enumerate(completions) for r in (rubrics_list[i] or [])])
    for idx, completion in enumerate(completions):
        response_text = completion if isinstance(completion, str) else str(completion)
        prompt_text = prompts[idx] if idx < len(prompts) else prompts[0]
        question = prompt_text

        judge_logger.log("\n" + "┏" + "━" * 98 + "┓")
        judge_logger.log("┃" + f"COMPLETION {idx + 1}/{len(completions)}".center(98) + "┃")
        judge_logger.log("┗" + "━" * 98 + "┛\n")
        judge_logger.log("─── PROMPT ───")
        judge_logger.log(question[:500] + ("..." if len(question) > 500 else ""))
        judge_logger.log("")
        judge_logger.log("─── MODEL COMPLETION ───")
        judge_logger.log(response_text[:1000] + ("..." if len(response_text) > 1000 else ""))
        judge_logger.log("")

        rubrics = rubrics_list[idx] if isinstance(rubrics_list, list) and idx < len(rubrics_list) else rubrics_list

        if not rubrics or not isinstance(rubrics, list):
            judge_logger.log("WARNING: No rubrics available - assigning score 0.0")
            scores.append(0.0)
            continue

        # Track weighted scores per-criterion
        weighted_score_sum = 0.0
        weight_sum = 0.0

        judge_logger.log("─── RUBRIC EVALUATION (RaR-EXPLICIT) ───")
        judge_logger.log(f"Total rubrics: {len(rubrics)}\n")

        for rubric_idx, rubric in enumerate(rubrics):
            criterion = rubric.get('criterion', '')
            # Parse categorical label and weight from the criterion text
            cat_label, weight = parse_categorical_label(criterion)

            judge_logger.log(f"\n╔═══ CRITERION {rubric_idx + 1}/{len(rubrics)} ═══")
            judge_logger.log(f"║ Category: {cat_label.upper()} (weight={weight})")
            judge_logger.log(f"║ Criterion: {criterion[:150]}{'...' if len(criterion) > 150 else ''}")

            # Weight always contributes to denominator
            weight_sum += weight

            # Create evaluation prompt for per-criterion binary check
            eval_prompt = explicit_prompt(question, response_text, criterion)

            max_retries = 3
            evaluation_success = False

            for attempt in range(max_retries):
                try:
                    judge_logger.log(f"║ Calling Groq API (attempt {attempt + 1}/{max_retries})...")

                    max_tokens = 2048 if len(criterion) > 1000 else 1024

                    response = judge_call([{"role": "user", "content": eval_prompt}], max_tokens)

                    judge_response = response.choices[0].message.content
                    judge_logger.log(f"║ Judge Response: {judge_response[:200]}")

                    evaluation = CriterionEvaluation.model_validate_json(judge_response)
                    verdict = evaluation.present.lower()
                    justification = evaluation.justification

                    judge_logger.log(f"║ Verdict: {verdict}")
                    judge_logger.log(f"║ Justification: {justification[:150]}")

                    # Binary check: c_j = 1 if present, 0 otherwise
                    c_j = 1.0 if verdict == 'yes' else 0.0
                    weighted_score_sum += weight * c_j

                    judge_logger.log(f"║ c_j={c_j}, w_j={weight}, contribution={weight * c_j:.3f}")
                    judge_logger.log(f"╚═══════════════════════════════════════")

                    evaluation_success = True
                    break

                except Exception as e:
                    error_msg = str(e)
                    error_type = type(e).__name__
                    judge_logger.log(f"║ Error on attempt {attempt + 1}: [{error_type}] {error_msg[:300]}")

                    if attempt == max_retries - 1:
                        judge_logger.log(f"║ FAILED after {max_retries} attempts - treating as not met (c_j=0)")
                        judge_logger.log(f"╚═══════════════════════════════════════")
                        # c_j = 0 (criterion not met when evaluation fails)
                    continue
            judge_result(evaluation_success)

        # Compute normalized reward: r = Σ(w_j * c_j) / Σ(w_j)
        if weight_sum > 0:
            normalized_reward = weighted_score_sum / weight_sum
        else:
            normalized_reward = 0.0

        # Scale for GRPO training
        grpo_reward = scale_reward_explicit(normalized_reward)

        judge_logger.log("")
        judge_logger.log("─── FINAL RESULTS (RaR-EXPLICIT) ───")
        judge_logger.log(f"Weighted Score Sum: {weighted_score_sum:.3f}")
        judge_logger.log(f"Weight Sum: {weight_sum:.3f}")
        judge_logger.log(f"Normalized Reward [0,1]: {normalized_reward:.4f}")
        judge_logger.log(f"GRPO Reward (scaled): {grpo_reward:.2f}")
        judge_logger.log("=" * 100 + "\n")

        scores.append(grpo_reward)

        # Collect row for parquet
        reward_log_rows.append({
            "timestamp": datetime.now().isoformat(),
            "reward_type": REWARD_TYPE,
            "completion_idx": idx,
            "prompt_snippet": question[:300],
            "response_snippet": response_text[:500],
            "num_criteria": len(rubrics),
            "weighted_score_sum": weighted_score_sum,
            "weight_sum": weight_sum,
            "normalized_reward": normalized_reward,
            "grpo_reward": grpo_reward,
        })

        if PRINTED_TIMES % PRINT_EVERY_STEPS == 0:
            print('*' * 80)
            print(f"[RAR-EXPLICIT REWARD]")
            print(f"Question:\n{question[:200]}...")
            print(f"\nResponse:\n{response_text[:500]}...")
            print(f"\nWeighted Score: {weighted_score_sum:.3f} / {weight_sum:.3f}")
            print(f"Normalized Reward: {normalized_reward:.4f}")
            print(f"GRPO Reward: {grpo_reward:.2f}")
            print('*' * 80)
        PRINTED_TIMES += 1

    judge_logger.log(f"\nBatch complete. Rewards: {scores}")
    judge_logger.log("=" * 100 + "\n\n")

    return scores


# =============================================================================
# RaR-IMPLICIT: Holistic LLM judge + Likert score (Eq. 2)
# =============================================================================

def implicit_messages(question, response_text, rubrics):
    rubric_items = []
    for i, rubric in enumerate(rubrics):
        criterion = rubric.get('criterion', '')
        cat_label, weight = parse_categorical_label(criterion)
        rubric_items.append(f"  {i+1}. [{cat_label.upper()}] {criterion}")

    rubric_list_string = "\n".join(rubric_items)
    system_msg = """You are an expert evaluator. Given a user prompt, a generated response, and a list of quality rubrics, please rate the overall quality of the response on a scale of 1 to 10 based on how well it satisfies the rubrics.

Consider all rubrics holistically when determining your score. A response that violates multiple rubrics should receive a lower score, while a response that satisfies all rubrics should receive a higher score.

Respond with ONLY valid JSON containing a single key "rating" with an integer value between 1 and 10."""
    user_msg = f"""Given the following prompt, response, and rubrics, please rate the overall quality of the response on a scale of 1 to 10 based on how well it satisfies the rubrics.

<prompt>
{question}
</prompt>

<response>
{response_text}
</response>

<rubrics>
{rubric_list_string}
</rubrics>

Your JSON Evaluation:"""
    return [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]

def rar_implicit_reward(prompts, completions, answer, **kwargs):
    """
    RaR-Implicit Aggregation (from the paper, Equation 2):
    
    All rubric criteria (with categorical labels) are passed to the LLM judge
    holistically. The judge produces a single Likert score (1-10), which is
    normalized to [0,1] for the reward.
    
    The prompt follows the paper's Appendix: RAR-IMPLICIT Method.
    """
    global PRINTED_TIMES

    scores = []
    rubrics_list = kwargs.get('rubrics', [])

    judge_logger.log("\n" + "█" * 100)
    judge_logger.log(f"[RAR-IMPLICIT] NEW BATCH - {len(completions)} completions".center(100))
    judge_logger.log("█" * 100 + "\n")

    prefetch([(implicit_messages(prompts[i], str(c), rubrics_list[i]), 2048) for i, c in enumerate(completions) if rubrics_list[i]])
    for idx, completion in enumerate(completions):
        response_text = completion if isinstance(completion, str) else str(completion)
        prompt_text = prompts[idx] if idx < len(prompts) else prompts[0]
        question = prompt_text

        judge_logger.log("\n" + "┏" + "━" * 98 + "┓")
        judge_logger.log("┃" + f"COMPLETION {idx + 1}/{len(completions)}".center(98) + "┃")
        judge_logger.log("┗" + "━" * 98 + "┛\n")
        judge_logger.log("─── PROMPT ───")
        judge_logger.log(question[:500] + ("..." if len(question) > 500 else ""))
        judge_logger.log("")
        judge_logger.log("─── MODEL COMPLETION ───")
        judge_logger.log(response_text[:1000] + ("..." if len(response_text) > 1000 else ""))
        judge_logger.log("")

        rubrics = rubrics_list[idx] if isinstance(rubrics_list, list) and idx < len(rubrics_list) else rubrics_list

        if not rubrics or not isinstance(rubrics, list):
            judge_logger.log("WARNING: No rubrics available - assigning score 0.0")
            scores.append(scale_reward_implicit(1))  # Minimum Likert
            continue

        # Build rubric list string with categorical labels
        rubric_items = []
        for i, rubric in enumerate(rubrics):
            criterion = rubric.get('criterion', '')
            cat_label, weight = parse_categorical_label(criterion)
            rubric_items.append(f"  {i+1}. [{cat_label.upper()}] {criterion}")

        rubric_list_string = "\n".join(rubric_items)

        judge_logger.log("─── RUBRIC LIST (RaR-IMPLICIT / HOLISTIC) ───")
        judge_logger.log(f"Total rubrics: {len(rubrics)}")
        judge_logger.log(rubric_list_string[:2000] + ("..." if len(rubric_list_string) > 2000 else ""))
        judge_logger.log("")

        # Build the holistic evaluation prompt (from paper's Appendix)
        system_msg = """You are an expert evaluator. Given a user prompt, a generated response, and a list of quality rubrics, please rate the overall quality of the response on a scale of 1 to 10 based on how well it satisfies the rubrics.

Consider all rubrics holistically when determining your score. A response that violates multiple rubrics should receive a lower score, while a response that satisfies all rubrics should receive a higher score.

Respond with ONLY valid JSON containing a single key "rating" with an integer value between 1 and 10."""

        user_msg = f"""Given the following prompt, response, and rubrics, please rate the overall quality of the response on a scale of 1 to 10 based on how well it satisfies the rubrics.

<prompt>
{question}
</prompt>

<response>
{response_text}
</response>

<rubrics>
{rubric_list_string}
</rubrics>

Your JSON Evaluation:"""

        max_retries = 3
        evaluation_success = False
        likert_score = 1  # Default to minimum

        for attempt in range(max_retries):
            try:
                judge_logger.log(f"Calling Groq API for holistic evaluation (attempt {attempt + 1}/{max_retries})...")

                response = judge_call([{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}], 2048)  # FIX 2: was 256 tokens

                judge_response = response.choices[0].message.content
                judge_logger.log(f"Judge Response: {judge_response[:300]}")

                # Parse the rating
                import json as _json
                try:
                    parsed = _json.loads(judge_response)
                    likert_score = int(parsed["rating"])
                except (ValueError, KeyError, _json.JSONDecodeError):
                    # Try pydantic
                    evaluation = HolisticEvaluation.model_validate_json(judge_response)
                    likert_score = evaluation.rating

                # Clamp to valid range
                likert_score = max(1, min(10, likert_score))

                judge_logger.log(f"Likert Score: {likert_score}/10")
                evaluation_success = True
                break

            except Exception as e:
                error_msg = str(e)
                error_type = type(e).__name__
                judge_logger.log(f"Error on attempt {attempt + 1}: [{error_type}] {error_msg[:300]}")

                if attempt == max_retries - 1:
                    judge_logger.log(f"FAILED after {max_retries} attempts - using minimum score (1)")
                continue

        judge_result(evaluation_success)
        # Normalize and scale for GRPO
        normalized = (likert_score - 1.0) / 9.0  # [0, 1]
        grpo_reward = scale_reward_implicit(likert_score)

        judge_logger.log("")
        judge_logger.log("─── FINAL RESULTS (RaR-IMPLICIT) ───")
        judge_logger.log(f"Likert Score: {likert_score}/10")
        judge_logger.log(f"Normalized [0,1]: {normalized:.4f}")
        judge_logger.log(f"GRPO Reward (scaled): {grpo_reward:.2f}")
        judge_logger.log("=" * 100 + "\n")

        scores.append(grpo_reward)

        # Collect row for parquet
        reward_log_rows.append({
            "timestamp": datetime.now().isoformat(),
            "reward_type": REWARD_TYPE,
            "completion_idx": idx,
            "prompt_snippet": question[:300],
            "response_snippet": response_text[:500],
            "num_criteria": len(rubrics),
            "likert_score": likert_score,
            "normalized_reward": normalized,
            "grpo_reward": grpo_reward,
        })

        if PRINTED_TIMES % PRINT_EVERY_STEPS == 0:
            print('*' * 80)
            print(f"[RAR-IMPLICIT REWARD]")
            print(f"Question:\n{question[:200]}...")
            print(f"\nResponse:\n{response_text[:500]}...")
            print(f"\nLikert Score: {likert_score}/10")
            print(f"Normalized: {normalized:.4f}")
            print(f"GRPO Reward: {grpo_reward:.2f}")
            print('*' * 80)
        PRINTED_TIMES += 1

    judge_logger.log(f"\nBatch complete. Rewards: {scores}")
    judge_logger.log("=" * 100 + "\n\n")

    return scores


# =============================================================================
# SELECT REWARD FUNCTION
# =============================================================================
if REWARD_TYPE == 'rar_explicit':
    reward_fn = rar_explicit_reward
    print("Using RaR-EXPLICIT reward: per-criterion LLM judge + weighted sum")
elif REWARD_TYPE == 'rar_implicit':
    reward_fn = rar_implicit_reward
    print("Using RaR-IMPLICIT reward: holistic LLM judge + Likert score")
else:
    raise ValueError(f"Unknown reward type: {REWARD_TYPE}")

# =============================================================================
# COMPUTE PROMPT LENGTH QUANTILE
# =============================================================================
tokenized = dataset.map(
    lambda x: {"tokens": tokenizer(x["prompt"], add_special_tokens=False)["input_ids"]},
    batched=False,
)
tokenized = tokenized.map(lambda x: {"L": len(x["tokens"])}, batched=False)

maximum_length = int(np.quantile(tokenized["L"], 0.9))
print(f"Max prompt length (90th percentile): {maximum_length}")

# Filter samples exceeding max length
dataset = dataset.select(np.where(np.array(tokenized["L"]) <= maximum_length)[0])
del tokenized

max_prompt_length = maximum_length + 1
max_completion_length = 1024

print(f"Dataset size after length filtering: {len(dataset)}")
print()

# =============================================================================
# GRPO TRAINING
# =============================================================================
print("=" * 60)
print(f"Setting up GRPO training with {REWARD_TYPE.upper()} reward...")
print("=" * 60)

from vllm import SamplingParams
vllm_sampling_params = SamplingParams(
    min_p=0.1,
    top_p=1.0,
    top_k=-1,
    seed=3407,
    stop=[tokenizer.eos_token],
    include_stop_str_in_output=True,
)

from trl import GRPOConfig, GRPOTrainer

wandb_run_name = f"grpo_{REWARD_TYPE}_reward_{timestamp}"

training_args = GRPOConfig(
    vllm_sampling_params=vllm_sampling_params,
    temperature=1.0,
    learning_rate=5e-6,
    weight_decay=0.01,
    warmup_ratio=0.1,
    lr_scheduler_type="linear",
    optim="adamw_8bit",
    logging_steps=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    num_generations=6,
    max_prompt_length=max_prompt_length,
    max_completion_length=max_completion_length,
    max_steps=GRPO_MAX_STEPS,
    save_steps=50,
    report_to="none",
    run_name=wandb_run_name,
    output_dir=f"rar-dataset-results/outputs_{REWARD_TYPE}_" + ("smoke" if args.smoke_train else "fixed"),
    dataloader_pin_memory=False,
    dataloader_num_workers=0,
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[reward_fn],
    args=training_args,
    train_dataset=dataset,
)

print("=" * 60)
print(f"Starting GRPO training with {REWARD_TYPE.upper()} reward...")
print(f"Steps: {GRPO_MAX_STEPS}")
print("=" * 60)

from transformers.trainer_utils import get_last_checkpoint
_ck = get_last_checkpoint(training_args.output_dir) if os.path.isdir(training_args.output_dir) else None
trainer.train(resume_from_checkpoint=_ck)
print("Judge calls:", JUDGE_STATS)
_b = max(p.detach().abs().max().item() for n, p in model.named_parameters() if "lora_B" in n)
print("Largest LoRA B entry after training:", _b)
if _b == 0: raise RuntimeError("Adapter did not train")

print("=" * 60)
print(f"GRPO training with {REWARD_TYPE.upper()} reward completed!")
print("=" * 60)

# Close judge logger and flush parquet
judge_logger.log("\n" + "=" * 100)
judge_logger.log("GRPO TRAINING COMPLETE".center(100))
judge_logger.log("=" * 100)
judge_logger.log(f"Ended at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
judge_logger.log(f"Log saved to: {log_filename}")
judge_logger.close()
print(f"\nDetailed judging log saved to: {log_filename}")

if reward_log_rows:
    import pyarrow as pa
    import pyarrow.parquet as pq
    reward_table = pa.Table.from_pylist(reward_log_rows)
    pq.write_table(reward_table, parquet_path)
    print(f"Reward log saved to parquet: {parquet_path}  ({len(reward_log_rows)} rows)")

# =============================================================================
# SAVE LORA
# =============================================================================
if args.smoke_train:
    grpo_lora_path = f"rar-dataset-results/grpo_saved_lora_{REWARD_TYPE}_smoke"
else:
    grpo_lora_path = f"rar-dataset-results/grpo_saved_lora_{REWARD_TYPE}_fixed"

print(f"\nSaving GRPO LoRA to {grpo_lora_path}...")
model.save_lora(grpo_lora_path)

# Verify LoRA
from safetensors import safe_open
zero_count = 0
total_count = 0
with safe_open(f"{grpo_lora_path}/adapter_model.safetensors", framework="pt") as f:
    for key in f.keys():
        t = f.get_tensor(key)
        total_count += 1
        if (t == 0).sum().item() == t.numel():
            zero_count += 1
            print(f"  WARNING: Tensor {key} is all zeros")
if zero_count == total_count:
    raise RuntimeError("ALL LoRA tensors are zeros — training likely failed!")
elif zero_count > 0:
    print(f"  {zero_count}/{total_count} tensors are all-zero (normal for some lora_B layers)")
print("LoRA verified — at least some weights are non-zero.")

# Quick sanity check
print("\nQuick sanity check on trained model...")
from vllm import SamplingParams
_msgs = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": "What are the warning signs of a heart attack?"},
]
_text = tokenizer.apply_chat_template(_msgs, add_generation_prompt=True, tokenize=False)
_sp2 = SamplingParams(temperature=1.0, top_k=50, max_tokens=2048)
_out2 = model.fast_generate(
    _text, sampling_params=_sp2,
    lora_request=model.load_lora(grpo_lora_path),
)[0].outputs[0].text
print(f"GRPO output: {_out2[:500]}")

# Cleanup
del trainer
torch.cuda.empty_cache()
gc.collect()

print("\n" + "=" * 80)
print(f"TRAINING COMPLETE - {REWARD_TYPE.upper()}")
print("=" * 80)
print(f"LoRA saved to: {grpo_lora_path}")
print(f"Judge log: {log_filename}")
print(f"Reward parquet: {parquet_path}")
print("=" * 80 + "\n")
