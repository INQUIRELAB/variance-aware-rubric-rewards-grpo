#!/usr/bin/env python3
"""
Comprehensive Model Evaluation Script
======================================
Evaluates all trained LoRA models (neural, hybrid, complexity),
external Groq models, and local Ollama models on the HealthBench
heart-related test set.

Features:
- Smoke test for all models before full evaluation
- LLM-as-judge evaluation using Groq API (gpt-oss-120b)
- Bootstrap 95% confidence intervals
- McNemar's test for pairwise model comparisons
- Full response logging for inspection
- Comprehensive visualizations

Usage:
    python comprehensive_evaluation.py [--eval-samples 500] [--gpu 1] [--smoke-only]
"""

# =============================================================================
# GPU SETUP (before any CUDA imports)
# =============================================================================
import os
import sys
import subprocess as _sp_gpu
import argparse

def _get_free_gpus(skip_indices=None):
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
                idx, free_mb, total_mb, util_pct = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            except (ValueError, IndexError):
                continue
            if idx in skip_indices:
                continue
            gpus.append({'index': idx, 'free_mb': free_mb, 'total_mb': total_mb, 'util_pct': util_pct})
        gpus.sort(key=lambda g: g['free_mb'], reverse=True)
        return gpus
    except Exception as e:
        print(f"[GPU] WARNING: Could not query GPUs: {e}")
        return []

# Parse args early for GPU selection
parser = argparse.ArgumentParser(description='Comprehensive Model Evaluation')
parser.add_argument('--eval-samples', type=int, default=500, help='Number of evaluation samples (default: 500)')
parser.add_argument('--gpu', type=int, default=None, help='GPU index to use')
parser.add_argument('--smoke-only', action='store_true', help='Run only smoke test, then exit')
parser.add_argument('--skip-smoke', action='store_true', help='Skip smoke test')
parser.add_argument('--skip-local', action='store_true', help='Skip local Qwen3 models (saves GPU memory)')
parser.add_argument('--judge-model', type=str, default='openai/gpt-oss-120b', help='Groq judge model')
args = parser.parse_args()

if args.gpu is not None:
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    print(f"[GPU] Using GPU {args.gpu}")
elif 'CUDA_VISIBLE_DEVICES' not in os.environ:
    gpus = _get_free_gpus()
    candidates = [g for g in gpus if g['util_pct'] < 30 and g['free_mb'] > 15000]
    if candidates:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(candidates[0]['index'])
        print(f"[GPU] Auto-selected GPU {candidates[0]['index']} ({candidates[0]['free_mb']}MB free)")
    elif gpus:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpus[0]['index'])
        print(f"[GPU] Using GPU {gpus[0]['index']} ({gpus[0]['free_mb']}MB free)")

# =============================================================================
# IMPORTS
# =============================================================================
import json
import time
import math
import traceback
import gc
import re
import hashlib
import subprocess
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec

from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, precision_score,
    confusion_matrix, classification_report, cohen_kappa_score,
    matthews_corrcoef, roc_auc_score
)
from scipy import stats as scipy_stats

from tqdm import tqdm

# =============================================================================
# TIMESTAMP & OUTPUT DIRECTORY
# =============================================================================
TIMESTAMP = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
OUTPUT_DIR = Path(f"rar-dataset-results/comprehensive_eval_{TIMESTAMP}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESPONSES_DIR = OUTPUT_DIR / "model_responses"
RESPONSES_DIR.mkdir(exist_ok=True)
PLOTS_DIR = OUTPUT_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

print("=" * 80)
print(f"COMPREHENSIVE MODEL EVALUATION")
print(f"=" * 80)
print(f"Timestamp: {TIMESTAMP}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Eval samples: {args.eval_samples}")
print(f"=" * 80)

# =============================================================================
# LOGGING SETUP
# =============================================================================
import logging

log_file = OUTPUT_DIR / "evaluation.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)
logger.info(f"Evaluation started at {TIMESTAMP}")
logger.info(f"Output directory: {OUTPUT_DIR}")

# =============================================================================
# GROQ API KEY
# =============================================================================
groq_api_key = os.environ.get('GROQ_API_KEY', '')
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
    logger.info(f"GROQ_API_KEY loaded (length: {len(groq_api_key)})")
else:
    logger.warning("GROQ_API_KEY not found — Groq models will be skipped")

from groq import Groq
groq_client = Groq() if groq_api_key else None

# =============================================================================
# SYSTEM PROMPT (same as training)
# =============================================================================
reasoning_start = "<start_working_out>"
reasoning_end = "<end_working_out>"
solution_start = "<SOLUTION>"
solution_end = "</SOLUTION>"

system_prompt = (
    f"You are a helpful medical AI assistant specializing in heart-related health questions.\n"
    f"When responding to medical queries, think through the problem carefully and provide your reasoning.\n"
    f"Place your reasoning and analysis between {reasoning_start} and {reasoning_end}.\n"
    f"Then, provide your final response and recommendations between {solution_start}{solution_end}"
)

# Generic system prompt for non-local models (no custom tags)
generic_system_prompt = (
    "You are a helpful medical AI assistant specializing in heart-related health questions. "
    "When responding to medical queries, think through the problem carefully and provide "
    "your reasoning before giving your final answer."
)

# =============================================================================
# MODEL REGISTRY
# =============================================================================
GROQ_EVAL_MODELS = [
    {"id": "kimi-k2",        "model": "moonshotai/kimi-k2-instruct-0905",              "display": "Kimi-K2",              "extra_kwargs": {}},
    {"id": "llama4-scout",   "model": "meta-llama/llama-4-scout-17b-16e-instruct",     "display": "Llama-4-Scout-17B",    "extra_kwargs": {}},
    {"id": "llama4-maverick","model": "meta-llama/llama-4-maverick-17b-128e-instruct", "display": "Llama-4-Maverick-17B", "extra_kwargs": {}},
    {"id": "llama33-70b",    "model": "llama-3.3-70b-versatile",                       "display": "Llama-3.3-70B",        "extra_kwargs": {}},
    {"id": "gpt-oss-120b",   "model": "openai/gpt-oss-120b",                           "display": "GPT-OSS-120B",         "extra_kwargs": {"reasoning_effort": "medium"}},
]

OLLAMA_MODELS = [
    {"id": "medgemma1.5-4b",    "model": "MedAIBase/MedGemma1.5:4b",    "display": "MedGemma-1.5-4B"},
    {"id": "medgemma-4b",       "model": "alibayram/medgemma:4b",       "display": "MedGemma-4B"},
    {"id": "medgemma-27b",      "model": "alibayram/medgemma:27b",      "display": "MedGemma-27B"},
    {"id": "qwen3-14b-ollama",  "model": "qwen3:14b",                   "display": "Qwen3-14B (Ollama)"},
    {"id": "qwen3-30b-ollama",  "model": "qwen3:30b",                   "display": "Qwen3-30B (Ollama)"},
    {"id": "gemma3-12b",        "model": "gemma3:12b",                   "display": "Gemma3-12B"},
    {"id": "phi4-14b",          "model": "phi4:14b",                     "display": "Phi4-14B"},
]

LORA_MODELS = [
    {"id": "grpo_neural",       "path": "rar-dataset-results/grpo_saved_lora_neural",       "display": "Qwen3-14B GRPO (NEURAL)"},
    {"id": "grpo_hybrid",       "path": "rar-dataset-results/grpo_saved_lora_hybrid",       "display": "Qwen3-14B GRPO (HYBRID)"},
    {"id": "grpo_complexity",   "path": "rar-dataset-results/grpo_saved_lora_complexity",   "display": "Qwen3-14B GRPO (COMPLEXITY)"},
    {"id": "grpo_rar_explicit", "path": "rar-dataset-results/grpo_saved_lora_rar_explicit", "display": "Qwen3-14B GRPO (RaR-EXPLICIT)"},
    {"id": "grpo_rar_implicit", "path": "rar-dataset-results/grpo_saved_lora_rar_implicit", "display": "Qwen3-14B GRPO (RaR-IMPLICIT)"},
]

# =============================================================================
# LOAD TEST DATA
# =============================================================================
logger.info("Loading test data...")

healthbench_path = "dataset/healthbench_with_synthetic_reasoning_2025-10-12-21-47-39.jsonl"
rubric_path = "dataset/2025-05-07-06-14-12_oss_eval.jsonl"

healthbench_data = []
with open(healthbench_path, 'r') as f:
    for line in f:
        healthbench_data.append(json.loads(line))

rubric_data = []
with open(rubric_path, 'r') as f:
    for line in f:
        rubric_data.append(json.loads(line))

healthbench_df = pd.DataFrame(healthbench_data)
rubric_df = pd.DataFrame(rubric_data)

# Merge rubrics
healthbench_df = healthbench_df.merge(
    rubric_df[['prompt_id', 'rubrics']],
    on='prompt_id',
    how='left'
)

# Filter to heart-related
test_data = healthbench_df[healthbench_df['heart_related'] == 'YES'].copy()
logger.info(f"HealthBench total: {len(healthbench_df)}, Heart-related: {len(test_data)}")

# Sample evaluation set
eval_n = min(args.eval_samples, len(test_data))
eval_dataset = test_data.sample(n=eval_n, random_state=42).reset_index(drop=True)
logger.info(f"Evaluation dataset: {len(eval_dataset)} samples")

# =============================================================================
# LOAD LOCAL MODEL (Qwen3-14B + LoRAs)
# =============================================================================
model = None
tokenizer = None
lora_requests = {}

if not args.skip_local:
    logger.info("Loading Qwen3-14B base model...")
    from unsloth import FastLanguageModel
    
    max_seq_length = 4096
    lora_rank = 16
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen3-14B-Base",
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        fast_inference=True,
        max_lora_rank=lora_rank,
        gpu_memory_utilization=0.8,
    )
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=lora_rank * 2,
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    
    # Set custom chat template
    chat_template = (
        "{% if messages[0]['role'] == 'system' %}"
        "{{ messages[0]['content'] + eos_token }}"
        "{% set loop_messages = messages[1:] %}"
        "{% else %}"
        f"{{ '{system_prompt}' + eos_token }}"
        "{% set loop_messages = messages %}"
        "{% endif %}"
        "{% for message in loop_messages %}"
        "{% if message['role'] == 'user' %}"
        "{{ message['content'] }}"
        "{% elif message['role'] == 'assistant' %}"
        "{{ message['content'] + eos_token }}"
        "{% endif %}"
        "{% endfor %}"
        f"{{% if add_generation_prompt %}}{{{{ '{reasoning_start}' }}}}"
        "{% endif %}"
    )
    tokenizer.chat_template = chat_template
    
    # Load SFT checkpoint first (base for all LoRAs)
    sft_path = "rar-dataset-results/sft_saved_lora"
    if os.path.exists(os.path.join(sft_path, "adapter_model.safetensors")):
        logger.info(f"Loading SFT checkpoint from {sft_path}...")
        model.load_lora(sft_path)
        logger.info("SFT checkpoint loaded")
    
    # Load all GRPO LoRAs
    for lora_info in LORA_MODELS:
        lora_path = lora_info["path"]
        if os.path.exists(os.path.join(lora_path, "adapter_model.safetensors")):
            logger.info(f"Loading LoRA: {lora_info['display']} from {lora_path}")
            try:
                lora_req = model.load_lora(lora_path)
                lora_requests[lora_info["id"]] = lora_req
                logger.info(f"  -> Loaded successfully")
            except Exception as e:
                logger.error(f"  -> Failed to load: {e}")
        else:
            logger.warning(f"  -> LoRA not found: {lora_path}")
    
    FastLanguageModel.for_inference(model)
    logger.info("Model ready for inference")

# =============================================================================
# GENERATION FUNCTIONS
# =============================================================================
from vllm import SamplingParams

def generate_local(prompt_text, lora_request=None):
    """Generate from local Qwen3-14B (base or with LoRA)."""
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt_text},
    ]
    text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    sp = SamplingParams(temperature=0.0, top_k=1, max_tokens=1024)
    output = model.fast_generate([text], sampling_params=sp, lora_request=lora_request)
    return output[0].outputs[0].text


def generate_groq(prompt_text, model_id, extra_kwargs=None):
    """Generate from a Groq-hosted model."""
    extra = dict(extra_kwargs or {})
    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = groq_client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": generic_system_prompt},
                    {"role": "user", "content": prompt_text},
                ],
                temperature=0.0,
                max_completion_tokens=1024,
                **extra,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                logger.warning(f"Groq API error (attempt {attempt+1}): {e}. Retrying in {wait}s...")
                time.sleep(wait)
            else:
                logger.error(f"Groq API failed after {max_retries} attempts: {e}")
                raise


def generate_ollama(prompt_text, model_name):
    """Generate from a local Ollama model via subprocess.
    
    Calls ollama_call.py in a separate process to completely isolate
    the HTTP request from vLLM's multiprocessing/CUDA context.
    The model stays loaded across requests; use `ollama_stop()` after
    finishing all samples for a model.
    """
    import sys
    ollama_script = str(Path(__file__).parent / "ollama_call.py")
    max_retries = 3
    for attempt in range(max_retries):
        try:
            result = subprocess.run(
                [sys.executable, ollama_script, model_name, prompt_text, generic_system_prompt],
                capture_output=True, text=True, timeout=360,
            )
            if result.returncode != 0:
                error_info = result.stderr.strip() or result.stdout.strip() or "Unknown error"
                raise RuntimeError(f"ollama_call.py exited {result.returncode}: {error_info[:300]}")
            
            data = json.loads(result.stdout)
            if data.get("error"):
                raise RuntimeError(data["error"])
            return data.get("content", "") or ""
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Ollama subprocess timed out after 360s for {model_name}")
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Invalid JSON from ollama_call.py: {e}")
        except RuntimeError:
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)
                logger.warning(f"Ollama error ({model_name}, attempt {attempt+1}). Retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)
                logger.warning(f"Ollama error ({model_name}, attempt {attempt+1}): {e}. Retrying in {wait}s...")
                time.sleep(wait)
            else:
                logger.error(f"Ollama failed after {max_retries} attempts ({model_name}): {e}")
                raise


def ollama_stop(model_name):
    """Unload an Ollama model from GPU memory."""
    try:
        result = subprocess.run(
            ['ollama', 'stop', model_name],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0:
            logger.info(f"  Unloaded Ollama model: {model_name}")
        else:
            logger.warning(f"  ollama stop {model_name} returned code {result.returncode}: {result.stderr.strip()}")
        # Give GPU a moment to free memory
        time.sleep(3)
    except Exception as e:
        logger.warning(f"  Failed to stop Ollama model {model_name}: {e}")


def ollama_stop_all():
    """Stop all loaded Ollama models."""
    for om in OLLAMA_MODELS:
        ollama_stop(om["model"])


def get_gpu_memory_free_mb(gpu_index=None):
    """Query nvidia-smi for free GPU memory in MB."""
    try:
        idx = gpu_index if gpu_index is not None else os.environ.get('CUDA_VISIBLE_DEVICES', '0')
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.free,memory.total,memory.used',
             '--format=csv,noheader,nounits', f'--id={idx}'],
            capture_output=True, text=True, timeout=10
        )
        for line in result.stdout.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 3:
                return int(parts[1]), int(parts[2]), int(parts[3])
    except Exception as e:
        logger.warning(f"Could not query GPU memory: {e}")
    return None, None, None


def wait_for_gpu_free(min_free_mb=5000, max_wait_s=300, check_interval_s=10, gpu_index=None):
    """Wait until GPU has at least min_free_mb of free memory."""
    start = time.time()
    while True:
        free_mb, total_mb, used_mb = get_gpu_memory_free_mb(gpu_index=gpu_index)
        if free_mb is not None:
            if free_mb >= min_free_mb:
                logger.info(f"  GPU {gpu_index or 'default'} ready: {free_mb}MB free / {total_mb}MB total (need {min_free_mb}MB)")
                return True
            elapsed = time.time() - start
            if elapsed > max_wait_s:
                logger.warning(f"  GPU {gpu_index or 'default'} still not free after {max_wait_s}s ({free_mb}MB free). Proceeding anyway.")
                return False
            logger.info(f"  Waiting for GPU {gpu_index or 'default'}... {free_mb}MB free, need {min_free_mb}MB. Elapsed: {elapsed:.0f}s")
            time.sleep(check_interval_s)
        else:
            logger.warning("  Could not read GPU memory. Proceeding.")
            return True


# =============================================================================
# LLM-AS-JUDGE EVALUATION
# =============================================================================
from pydantic import BaseModel as _PydanticBase

class CriterionEvaluation(_PydanticBase):
    present: str  # "yes" or "no"
    justification: str


def judge_response(response_text, question, rubrics, judge_model="openai/gpt-oss-120b"):
    """
    Use LLM-as-judge (Groq) to evaluate a response against rubric criteria.
    Returns a dict with scoring details.
    """
    if not rubrics or not isinstance(rubrics, list) or not groq_client:
        return {
            "score": 0, "positive_scored": 0, "max_positive": 0,
            "negative_scored": 0, "max_negative": 0, "num_criteria": 0,
            "criteria_results": [], "error": "no_rubrics_or_client"
        }
    
    positive_scored = 0.0
    negative_scored = 0.0
    max_positive = 0.0
    max_negative = 0.0
    criteria_results = []
    
    for rubric in rubrics:
        criterion = rubric.get('criterion', '')
        points = rubric.get('points', 0)
        
        if points > 0:
            max_positive += float(points)
        elif points < 0:
            max_negative += float(abs(points))
        
        eval_prompt = f"""Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.



[question]: {question}



[response]: {response_text}



Your judgement must be in the format and criteria specified below:



extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.



[correct_answer]: {criterion}



reasoning: Explain BRIEFLY (1-2 sentences) why the extracted_final_answer is correct or incorrect based on [correct_answer]. Focus ONLY on whether the answers match. Be concise.



correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.



confidence: The extracted confidence score between 0|%| and 100|%| from [response]. Put 100 if there is no confidence score available.

Respond with ONLY valid JSON in this exact format:
{{
  "present": "yes" or "no",
  "justification": "brief explanation"
}}"""
        
        max_retries = 3
        result = {"criterion": criterion[:200], "points": points, "verdict": "error", "justification": ""}
        
        for attempt in range(max_retries):
            try:
                resp = groq_client.chat.completions.create(
                    model=judge_model,
                    messages=[{"role": "user", "content": eval_prompt}],
                    temperature=0.1,
                    max_completion_tokens=1024,
                    response_format={"type": "json_object"},
                )
                judge_response_text = resp.choices[0].message.content
                evaluation = CriterionEvaluation.model_validate_json(judge_response_text)
                verdict = evaluation.present.lower()
                result["verdict"] = verdict
                result["justification"] = evaluation.justification
                
                if verdict == 'yes':
                    if points > 0:
                        positive_scored += float(points)
                    elif points < 0:
                        negative_scored += float(abs(points))
                
                result["points_awarded"] = points if verdict == 'yes' else 0
                break
                
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(1)
                else:
                    result["error"] = str(e)[:200]
        
        criteria_results.append(result)
    
    # Compute normalized score
    norm_score = positive_scored / max_positive if max_positive > 0 else 0.0
    neg_ratio = negative_scored / max_negative if max_negative > 0 else 0.0
    
    # Binary classification: 1 if normalized score > 0.5
    score = 1 if norm_score > 0.5 else 0
    
    return {
        "score": score,
        "normalized_score": norm_score,
        "positive_scored": positive_scored,
        "max_positive": max_positive,
        "negative_scored": negative_scored,
        "max_negative": max_negative,
        "neg_ratio": neg_ratio,
        "num_criteria": len(rubrics),
        "criteria_results": criteria_results,
    }


# =============================================================================
# SMOKE TEST
# =============================================================================
def run_smoke_test():
    """Verify all models respond correctly before full evaluation."""
    logger.info("=" * 80)
    logger.info("SMOKE TEST — Verifying all models")
    logger.info("=" * 80)
    
    test_prompt = "What are the warning signs of a heart attack?"
    smoke_results = {}
    failures = []
    
    # 1. Local models
    if model is not None and not args.skip_local:
        # Base model
        logger.info("[SMOKE] Testing Qwen3-14B Base...")
        try:
            resp = generate_local(test_prompt, lora_request=None)
            logger.info(f"  OK — {len(resp)} chars: {resp[:100]}...")
            smoke_results["base_model"] = "PASS"
        except Exception as e:
            logger.error(f"  FAIL: {e}")
            smoke_results["base_model"] = f"FAIL: {e}"
            failures.append("base_model")
        
        # LoRA models
        for lora_info in LORA_MODELS:
            lid = lora_info["id"]
            logger.info(f"[SMOKE] Testing {lora_info['display']}...")
            if lid in lora_requests:
                try:
                    resp = generate_local(test_prompt, lora_request=lora_requests[lid])
                    logger.info(f"  OK — {len(resp)} chars: {resp[:100]}...")
                    smoke_results[lid] = "PASS"
                except Exception as e:
                    logger.error(f"  FAIL: {e}")
                    smoke_results[lid] = f"FAIL: {e}"
                    failures.append(lid)
            else:
                logger.warning(f"  SKIP — LoRA not loaded")
                smoke_results[lid] = "SKIP"
    
    # 2. Groq models
    if groq_client:
        for gm in GROQ_EVAL_MODELS:
            logger.info(f"[SMOKE] Testing Groq {gm['display']}...")
            try:
                resp = generate_groq(test_prompt, gm["model"], gm.get("extra_kwargs"))
                logger.info(f"  OK — {len(resp)} chars: {resp[:100]}...")
                smoke_results[gm["id"]] = "PASS"
            except Exception as e:
                logger.error(f"  FAIL: {e}")
                smoke_results[gm["id"]] = f"FAIL: {e}"
                failures.append(gm["id"])
    
    # 3. Ollama models (test one at a time, unload after each)
    for om in OLLAMA_MODELS:
        logger.info(f"[SMOKE] Testing Ollama {om['display']}...")
        try:
            resp = generate_ollama(test_prompt, om["model"])
            logger.info(f"  OK — {len(resp)} chars: {resp[:100]}...")
            smoke_results[om["id"]] = "PASS"
        except Exception as e:
            logger.error(f"  FAIL: {e}")
            smoke_results[om["id"]] = f"FAIL: {e}"
            failures.append(om["id"])
        finally:
            # Unload from GPU after smoke test
            ollama_stop(om["model"])
            logger.info(f"  Unloaded {om['model']} after smoke test")
    
    # 4. Judge model
    logger.info(f"[SMOKE] Testing Judge model ({args.judge_model})...")
    try:
        resp = groq_client.chat.completions.create(
            model=args.judge_model,
            messages=[{"role": "user", "content": "Say 'test' in JSON: {\"present\": \"yes\", \"justification\": \"test\"}"}],
            temperature=0.1,
            max_completion_tokens=128,
            response_format={"type": "json_object"},
        )
        logger.info(f"  OK — Judge responds: {resp.choices[0].message.content[:100]}")
        smoke_results["judge"] = "PASS"
    except Exception as e:
        logger.error(f"  FAIL: {e}")
        smoke_results["judge"] = f"FAIL: {e}"
        failures.append("judge")
    
    # Save smoke test results
    smoke_path = OUTPUT_DIR / "smoke_test_results.json"
    with open(smoke_path, 'w') as f:
        json.dump(smoke_results, f, indent=2)
    
    logger.info("\n" + "=" * 80)
    logger.info("SMOKE TEST RESULTS")
    logger.info("=" * 80)
    for k, v in smoke_results.items():
        status = "PASS" if v == "PASS" else ("SKIP" if v == "SKIP" else "FAIL")
        logger.info(f"  [{status:4s}] {k}")
    
    if failures:
        logger.warning(f"\n{len(failures)} model(s) failed smoke test: {failures}")
        logger.warning("These models will be skipped during evaluation.")
    else:
        logger.info("\nAll models passed smoke test!")
    
    logger.info("=" * 80)
    return smoke_results, failures


# =============================================================================
# BUILD ACTIVE MODEL REGISTRY
# =============================================================================
def build_model_registry(smoke_failures):
    """Build the list of models to evaluate, excluding smoke test failures."""
    registry = []
    
    # Local models
    if model is not None and not args.skip_local:
        if "base_model" not in smoke_failures:
            registry.append({
                "key": "base_model", "display": "Qwen3-14B Base",
                "type": "local", "lora_id": None,
            })
        for lora_info in LORA_MODELS:
            if lora_info["id"] not in smoke_failures and lora_info["id"] in lora_requests:
                registry.append({
                    "key": lora_info["id"], "display": lora_info["display"],
                    "type": "local", "lora_id": lora_info["id"],
                })
    
    # Groq models
    if groq_client:
        for gm in GROQ_EVAL_MODELS:
            if gm["id"] not in smoke_failures:
                registry.append({
                    "key": gm["id"], "display": gm["display"],
                    "type": "groq", "model": gm["model"], "extra": gm.get("extra_kwargs", {}),
                })
    
    # Ollama models
    for om in OLLAMA_MODELS:
        if om["id"] not in smoke_failures:
            registry.append({
                "key": om["id"], "display": om["display"],
                "type": "ollama", "model": om["model"],
            })
    
    return registry


# =============================================================================
# MAIN EVALUATION LOOP
# =============================================================================
def run_evaluation(model_registry):
    """Run full evaluation — one model at a time.
    
    For Ollama models: check GPU is free before starting, unload after finishing.
    This avoids running multiple large models simultaneously.
    """
    logger.info("=" * 80)
    logger.info(f"RUNNING FULL EVALUATION — {len(model_registry)} models × {len(eval_dataset)} samples")
    logger.info("=" * 80)
    
    for m in model_registry:
        logger.info(f"  [{m['type']:6s}] {m['display']}")
    
    # Pre-extract prompts + ground truth so we don't repeat per model
    prompts = []
    ground_truth = []
    rubrics_list = []
    for idx in range(len(eval_dataset)):
        row = eval_dataset.iloc[idx]
        user_prompt = ""
        if isinstance(row['prompt'], list):
            for msg in row['prompt']:
                if msg.get('role') == 'user':
                    user_prompt = msg['content']
                    break
        else:
            user_prompt = str(row['prompt'])
        prompts.append(user_prompt)
        rubrics_list.append(row.get('rubrics', []))
        gt = 1  # reference answer is "good"
        ground_truth.append(gt)
    
    # Storage
    all_responses = {m["key"]: [] for m in model_registry}
    all_judge_results = {m["key"]: [] for m in model_registry}
    model_times = {m["key"]: [] for m in model_registry}
    
    # ── Generate responses: ONE MODEL AT A TIME ──
    for model_idx, m in enumerate(model_registry):
        logger.info("\n" + "-" * 80)
        logger.info(f"[{model_idx+1}/{len(model_registry)}] Generating responses: {m['display']} ({m['type']})")
        logger.info("-" * 80)
        
        # GPU memory check before each model
        if m["type"] in ("ollama", "local"):
            # Ollama runs on GPU 0, vLLM (local) runs on GPU 1
            check_gpu = 0 if m["type"] == "ollama" else None
            free_mb, total_mb, used_mb = get_gpu_memory_free_mb(gpu_index=check_gpu)
            if free_mb is not None:
                gpu_label = f"GPU {check_gpu}" if check_gpu is not None else "vLLM GPU"
                logger.info(f"  {gpu_label} memory before {m['display']}: {free_mb}MB free / {total_mb}MB total / {used_mb}MB used")
            # For Ollama models, wait for sufficient free memory on GPU 0
            if m["type"] == "ollama":
                wait_for_gpu_free(min_free_mb=5000, max_wait_s=120, gpu_index=0)
        
        for sample_idx in tqdm(range(len(eval_dataset)),
                               desc=f"  {m['display'][:30]}", leave=True):
            user_prompt = prompts[sample_idx]
            t_start = time.time()
            try:
                if m["type"] == "local":
                    lora_req = lora_requests.get(m.get("lora_id")) if m.get("lora_id") else None
                    response_text = generate_local(user_prompt, lora_request=lora_req)
                elif m["type"] == "groq":
                    response_text = generate_groq(user_prompt, m["model"], m.get("extra"))
                elif m["type"] == "ollama":
                    response_text = generate_ollama(user_prompt, m["model"])
                else:
                    response_text = ""
            except Exception as e:
                logger.error(f"  [{m['display']}] Sample {sample_idx}: {e}")
                response_text = f"[ERROR] {str(e)[:200]}"
            
            elapsed = time.time() - t_start
            model_times[m["key"]].append(elapsed)
            all_responses[m["key"]].append({
                "sample_idx": sample_idx,
                "prompt": user_prompt[:500],
                "response": response_text,
                "time_s": elapsed,
            })
        
        # ── Unload Ollama model from GPU after finishing all samples ──
        if m["type"] == "ollama":
            logger.info(f"  Finished {m['display']}. Unloading from GPU 0...")
            ollama_stop(m["model"])
            # Extra GC
            gc.collect()
            time.sleep(2)
            free_mb, _, _ = get_gpu_memory_free_mb(gpu_index=0)
            if free_mb is not None:
                logger.info(f"  GPU 0 memory after unload: {free_mb}MB free")
        
        # Summary for this model
        times = model_times[m["key"]]
        n_errors = sum(1 for r in all_responses[m["key"]] if r["response"].startswith("[ERROR]"))
        logger.info(f"  {m['display']}: {len(times)} responses, {n_errors} errors, "
                    f"avg {np.mean(times):.1f}s, median {np.median(times):.1f}s")
    
    logger.info("\n" + "=" * 80)
    logger.info("Response generation complete. Starting LLM-as-judge evaluation...")
    logger.info("=" * 80)
    
    # ── Judge all responses ──
    for sample_idx in tqdm(range(len(eval_dataset)), desc="Judging responses"):
        user_prompt = prompts[sample_idx]
        rubrics = rubrics_list[sample_idx]
        
        for m in model_registry:
            response_text = all_responses[m["key"]][sample_idx]["response"]
            
            if response_text.startswith("[ERROR]"):
                judge_result = {
                    "score": 0, "normalized_score": 0, "positive_scored": 0,
                    "max_positive": 0, "negative_scored": 0, "max_negative": 0,
                    "num_criteria": 0, "criteria_results": [], "error": response_text,
                }
            else:
                judge_result = judge_response(response_text, user_prompt, rubrics, args.judge_model)
            
            all_judge_results[m["key"]].append(judge_result)
        
        if (sample_idx + 1) % 50 == 0:
            logger.info(f"  Judged {sample_idx + 1}/{len(eval_dataset)} samples")
    
    return all_responses, all_judge_results, ground_truth, model_times


# =============================================================================
# STATISTICAL ANALYSIS
# =============================================================================
def bootstrap_ci(scores, n_bootstrap=10000, ci=0.95, metric_fn=np.mean):
    """Compute bootstrap confidence interval for a metric."""
    scores = np.array(scores)
    boot_stats = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstrap):
        sample = rng.choice(scores, size=len(scores), replace=True)
        boot_stats.append(metric_fn(sample))
    boot_stats = np.array(boot_stats)
    alpha = (1 - ci) / 2
    lower = np.percentile(boot_stats, alpha * 100)
    upper = np.percentile(boot_stats, (1 - alpha) * 100)
    return float(lower), float(upper), float(np.mean(boot_stats))


def mcnemar_test(y1, y2, gt):
    """
    McNemar's test for paired binary predictions.
    Returns chi2 statistic, p-value, and contingency table counts.
    """
    y1, y2, gt = np.array(y1), np.array(y2), np.array(gt)
    correct1 = (y1 == gt).astype(int)
    correct2 = (y2 == gt).astype(int)
    
    # b = model1 correct, model2 wrong
    # c = model1 wrong, model2 correct
    b = np.sum((correct1 == 1) & (correct2 == 0))
    c = np.sum((correct1 == 0) & (correct2 == 1))
    
    # McNemar's test with continuity correction
    if b + c == 0:
        return 0.0, 1.0, int(b), int(c)
    
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - scipy_stats.chi2.cdf(chi2, df=1)
    
    return float(chi2), float(p_value), int(b), int(c)


# =============================================================================
# COMPUTE METRICS
# =============================================================================
def compute_all_metrics(model_registry, all_judge_results, ground_truth):
    """Compute comprehensive metrics for all models."""
    logger.info("Computing metrics...")
    
    metrics_records = []
    
    for m in model_registry:
        scores = [r["score"] for r in all_judge_results[m["key"]]]
        norm_scores = [r.get("normalized_score", 0) for r in all_judge_results[m["key"]]]
        gt = ground_truth
        
        acc = accuracy_score(gt, scores)
        prec = precision_score(gt, scores, zero_division=0)
        rec = recall_score(gt, scores, zero_division=0)
        f1 = f1_score(gt, scores, zero_division=0)
        mcc = matthews_corrcoef(gt, scores) if len(set(gt)) > 1 and len(set(scores)) > 1 else 0.0
        kappa = cohen_kappa_score(gt, scores) if len(set(gt)) > 1 else 0.0
        
        # Mean normalized score (continuous metric)
        mean_norm = float(np.mean(norm_scores))
        
        # Bootstrap CIs
        acc_lo, acc_hi, _ = bootstrap_ci(np.array(scores) == np.array(gt), metric_fn=np.mean)
        f1_scores_per_sample = [(1 if s == g else 0) for s, g in zip(scores, gt)]
        f1_lo, f1_hi, _ = bootstrap_ci(f1_scores_per_sample, metric_fn=np.mean)
        norm_lo, norm_hi, _ = bootstrap_ci(norm_scores, metric_fn=np.mean)
        
        record = {
            "Model": m["display"],
            "Type": m["type"],
            "Accuracy": acc,
            "Accuracy_CI_Low": acc_lo,
            "Accuracy_CI_High": acc_hi,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "F1_CI_Low": f1_lo,
            "F1_CI_High": f1_hi,
            "MCC": mcc,
            "Cohen_Kappa": kappa,
            "Mean_Normalized_Score": mean_norm,
            "Norm_Score_CI_Low": norm_lo,
            "Norm_Score_CI_High": norm_hi,
            "N_Samples": len(scores),
            "N_Positive": sum(scores),
            "N_Negative": len(scores) - sum(scores),
        }
        metrics_records.append(record)
        
        logger.info(f"\n{m['display']}:")
        logger.info(f"  Accuracy: {acc:.4f} [{acc_lo:.4f}, {acc_hi:.4f}]")
        logger.info(f"  Precision: {prec:.4f}  Recall: {rec:.4f}  F1: {f1:.4f} [{f1_lo:.4f}, {f1_hi:.4f}]")
        logger.info(f"  MCC: {mcc:.4f}  Kappa: {kappa:.4f}")
        logger.info(f"  Mean Norm Score: {mean_norm:.4f} [{norm_lo:.4f}, {norm_hi:.4f}]")
    
    return pd.DataFrame(metrics_records)


def compute_mcnemar_matrix(model_registry, all_judge_results, ground_truth):
    """Compute pairwise McNemar's test between all models."""
    logger.info("Computing McNemar's test pairwise comparisons...")
    
    n = len(model_registry)
    results = []
    
    for i in range(n):
        for j in range(i + 1, n):
            m1 = model_registry[i]
            m2 = model_registry[j]
            
            scores1 = [r["score"] for r in all_judge_results[m1["key"]]]
            scores2 = [r["score"] for r in all_judge_results[m2["key"]]]
            
            chi2, p_val, b, c = mcnemar_test(scores1, scores2, ground_truth)
            
            results.append({
                "Model_1": m1["display"],
                "Model_2": m2["display"],
                "Chi2": chi2,
                "P_Value": p_val,
                "Significant_0.05": p_val < 0.05,
                "Significant_0.01": p_val < 0.01,
                "M1_correct_M2_wrong": b,
                "M1_wrong_M2_correct": c,
            })
    
    return pd.DataFrame(results)


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================
def create_visualizations(metrics_df, model_registry, all_judge_results, ground_truth,
                          mcnemar_df, model_times):
    """Create comprehensive visualizations."""
    logger.info("Creating visualizations...")
    
    sns.set_style("whitegrid")
    n_models = len(model_registry)
    palette = sns.color_palette("husl", n_models)
    model_names = [m["display"] for m in model_registry]
    
    # ── 1. Grouped bar chart with CI ──────────────────────────
    fig, ax = plt.subplots(figsize=(max(16, 2.5 * n_models), 9))
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Mean_Normalized_Score']
    x = np.arange(len(categories))
    width = 0.8 / n_models
    
    for i, row in metrics_df.iterrows():
        vals = [row[c] for c in categories]
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width,
                      label=row['Model'], color=palette[i], edgecolor='white', linewidth=0.5)
    
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace('_', '\n') for c in categories], fontsize=10)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison — All Metrics', fontsize=16, fontweight='bold')
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1, 1))
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'model_comparison_metrics.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'model_comparison_metrics.pdf', bbox_inches='tight')
    plt.close()
    
    # ── 2. Accuracy with Bootstrap CI ─────────────────────────
    fig, ax = plt.subplots(figsize=(max(12, 0.9 * n_models), 7))
    sorted_df = metrics_df.sort_values('Accuracy', ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(sorted_df))
    
    colors = [palette[model_names.index(m)] for m in sorted_df['Model']]
    bars = ax.barh(y_pos, sorted_df['Accuracy'], color=colors, edgecolor='white', height=0.7)
    
    # Add CI error bars
    ci_low = np.maximum(0, sorted_df['Accuracy'] - sorted_df['Accuracy_CI_Low'])
    ci_high = np.maximum(0, sorted_df['Accuracy_CI_High'] - sorted_df['Accuracy'])
    ax.errorbar(sorted_df['Accuracy'], y_pos, xerr=[ci_low, ci_high],
                fmt='none', ecolor='black', elinewidth=1.5, capsize=4)
    
    for bar, acc, lo, hi in zip(bars, sorted_df['Accuracy'], sorted_df['Accuracy_CI_Low'], sorted_df['Accuracy_CI_High']):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f'{acc:.3f}\n[{lo:.3f}-{hi:.3f}]', va='center', fontsize=7)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_df['Model'], fontsize=9)
    ax.set_xlabel('Accuracy', fontsize=12)
    ax.set_title('Accuracy Ranking with 95% Bootstrap CI', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.15)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'accuracy_with_ci.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'accuracy_with_ci.pdf', bbox_inches='tight')
    plt.close()
    
    # ── 3. F1-Score with Bootstrap CI ─────────────────────────
    fig, ax = plt.subplots(figsize=(max(12, 0.9 * n_models), 7))
    sorted_df = metrics_df.sort_values('F1-Score', ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(sorted_df))
    
    colors = [palette[model_names.index(m)] for m in sorted_df['Model']]
    bars = ax.barh(y_pos, sorted_df['F1-Score'], color=colors, edgecolor='white', height=0.7)
    
    ci_low = np.maximum(0, sorted_df['F1-Score'] - sorted_df['F1_CI_Low'])
    ci_high = np.maximum(0, sorted_df['F1_CI_High'] - sorted_df['F1-Score'])
    ax.errorbar(sorted_df['F1-Score'], y_pos, xerr=[ci_low, ci_high],
                fmt='none', ecolor='black', elinewidth=1.5, capsize=4)
    
    for bar, f1, lo, hi in zip(bars, sorted_df['F1-Score'], sorted_df['F1_CI_Low'], sorted_df['F1_CI_High']):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f'{f1:.3f}\n[{lo:.3f}-{hi:.3f}]', va='center', fontsize=7)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_df['Model'], fontsize=9)
    ax.set_xlabel('F1-Score', fontsize=12)
    ax.set_title('F1-Score Ranking with 95% Bootstrap CI', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.15)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'f1_with_ci.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'f1_with_ci.pdf', bbox_inches='tight')
    plt.close()
    
    # ── 4. Confusion Matrices ─────────────────────────────────
    ncols = min(n_models, 4)
    nrows = (n_models + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))
    if n_models == 1:
        axes = np.array([axes])
    axes = np.array(axes).flatten()
    
    for i, m in enumerate(model_registry):
        scores = [r["score"] for r in all_judge_results[m["key"]]]
        cm = confusion_matrix(ground_truth, scores, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                    xticklabels=['Poor', 'Good'], yticklabels=['Poor', 'Good'])
        axes[i].set_title(m["display"], fontsize=9, fontweight='bold')
        axes[i].set_xlabel('Predicted', fontsize=8)
        axes[i].set_ylabel('Actual', fontsize=8)
    
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle('Confusion Matrices — All Models', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'confusion_matrices.pdf', bbox_inches='tight')
    plt.close()
    
    # ── 5. Radar Chart ────────────────────────────────────────
    radar_cats = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Mean_Normalized_Score']
    N_cats = len(radar_cats)
    angles = [n / float(N_cats) * 2 * np.pi for n in range(N_cats)]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(11, 11), subplot_kw=dict(projection='polar'))
    for i, (_, row) in enumerate(metrics_df.iterrows()):
        vals = [row[c] for c in radar_cats] + [row[radar_cats[0]]]
        ax.plot(angles, vals, 'o-', linewidth=1.5, label=row['Model'], color=palette[i], markersize=3)
        ax.fill(angles, vals, alpha=0.05, color=palette[i])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([c.replace('_', '\n') for c in radar_cats], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title('Performance Radar — All Models', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.55, 1.1), fontsize=7)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'performance_radar.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'performance_radar.pdf', bbox_inches='tight')
    plt.close()
    
    # ── 6. Normalized Score Distribution (Box Plot) ───────────
    fig, ax = plt.subplots(figsize=(max(14, 1.2 * n_models), 7))
    box_data = []
    for m in model_registry:
        norm_scores = [r.get("normalized_score", 0) for r in all_judge_results[m["key"]]]
        for ns in norm_scores:
            box_data.append({"Model": m["display"], "Normalized Score": ns})
    box_df = pd.DataFrame(box_data)
    
    # Order by median
    order = box_df.groupby('Model')['Normalized Score'].median().sort_values(ascending=False).index.tolist()
    sns.boxplot(data=box_df, x='Model', y='Normalized Score', order=order, palette=palette, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    ax.set_title('Normalized Score Distribution by Model', fontsize=14, fontweight='bold')
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'normalized_score_boxplot.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'normalized_score_boxplot.pdf', bbox_inches='tight')
    plt.close()
    
    # ── 7. Normalized Score Distribution (Violin Plot) ────────
    fig, ax = plt.subplots(figsize=(max(14, 1.2 * n_models), 7))
    sns.violinplot(data=box_df, x='Model', y='Normalized Score', order=order,
                   palette=palette, ax=ax, inner='quartile', cut=0)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    ax.set_title('Normalized Score Distribution (Violin Plot)', fontsize=14, fontweight='bold')
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'normalized_score_violin.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'normalized_score_violin.pdf', bbox_inches='tight')
    plt.close()
    
    # ── 8. Model Type Comparison ──────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    type_metrics = metrics_df.copy()
    
    for ax_idx, metric in enumerate(['Accuracy', 'F1-Score', 'Mean_Normalized_Score']):
        type_metrics_sorted = type_metrics.sort_values(metric, ascending=False)
        colors = []
        type_color_map = {'local': '#2196F3', 'groq': '#4CAF50', 'ollama': '#FF9800'}
        for _, row in type_metrics_sorted.iterrows():
            colors.append(type_color_map.get(row['Type'], '#9E9E9E'))
        
        bars = axes[ax_idx].barh(range(len(type_metrics_sorted)), type_metrics_sorted[metric],
                                  color=colors, edgecolor='white', height=0.7)
        axes[ax_idx].set_yticks(range(len(type_metrics_sorted)))
        axes[ax_idx].set_yticklabels(type_metrics_sorted['Model'], fontsize=8)
        axes[ax_idx].set_xlabel(metric.replace('_', ' '))
        axes[ax_idx].set_title(metric.replace('_', ' '), fontsize=12, fontweight='bold')
        axes[ax_idx].set_xlim(0, 1.05)
        
        for bar, val in zip(bars, type_metrics_sorted[metric]):
            axes[ax_idx].text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                              f'{val:.3f}', va='center', fontsize=7)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2196F3', label='Local (Qwen3-14B)'),
        Patch(facecolor='#4CAF50', label='Groq API'),
        Patch(facecolor='#FF9800', label='Ollama'),
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=3, fontsize=10, bbox_to_anchor=(0.5, 1.05))
    plt.suptitle('Performance by Model Type', fontsize=14, fontweight='bold', y=1.08)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'model_type_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'model_type_comparison.pdf', bbox_inches='tight')
    plt.close()
    
    # ── 9. McNemar's Test Heatmap ─────────────────────────────
    if len(mcnemar_df) > 0:
        # Create p-value matrix
        p_matrix = pd.DataFrame(np.ones((n_models, n_models)),
                                index=model_names, columns=model_names)
        for _, row in mcnemar_df.iterrows():
            m1, m2 = row['Model_1'], row['Model_2']
            p_matrix.loc[m1, m2] = row['P_Value']
            p_matrix.loc[m2, m1] = row['P_Value']
        np.fill_diagonal(p_matrix.values, 1.0)
        
        fig, ax = plt.subplots(figsize=(max(12, 0.8 * n_models), max(10, 0.7 * n_models)))
        
        # Use log scale for p-values
        log_p = -np.log10(p_matrix.values + 1e-300)
        np.fill_diagonal(log_p, 0)
        
        mask = np.triu(np.ones_like(p_matrix, dtype=bool), k=0)
        sns.heatmap(log_p, mask=mask, annot=p_matrix.values, fmt='.3f',
                    cmap='RdYlGn_r', ax=ax, vmin=0, vmax=5,
                    xticklabels=model_names, yticklabels=model_names,
                    cbar_kws={'label': '-log10(p-value)'})
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=7)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=7)
        ax.set_title("McNemar's Test P-Values\n(lower = more significant difference)",
                      fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / 'mcnemar_heatmap.png', dpi=300, bbox_inches='tight')
        plt.savefig(PLOTS_DIR / 'mcnemar_heatmap.pdf', bbox_inches='tight')
        plt.close()
    
    # ── 10. Response Time by Model ────────────────────────────
    fig, ax = plt.subplots(figsize=(max(14, 1.2 * n_models), 7))
    time_data = []
    for m in model_registry:
        for t in model_times[m["key"]]:
            time_data.append({"Model": m["display"], "Time (s)": t})
    time_df = pd.DataFrame(time_data)
    
    time_order = time_df.groupby('Model')['Time (s)'].median().sort_values().index.tolist()
    sns.boxplot(data=time_df, x='Model', y='Time (s)', order=time_order, palette=palette, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    ax.set_title('Response Time by Model', fontsize=14, fontweight='bold')
    ax.set_ylabel('Time (seconds)')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'response_times.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'response_times.pdf', bbox_inches='tight')
    plt.close()
    
    # ── 11. Improvement over Base Model ───────────────────────
    base_row = metrics_df[metrics_df['Model'] == 'Qwen3-14B Base']
    if len(base_row) > 0:
        base_acc = base_row.iloc[0]['Accuracy']
        base_f1 = base_row.iloc[0]['F1-Score']
        base_norm = base_row.iloc[0]['Mean_Normalized_Score']
        
        improvement_data = []
        for _, row in metrics_df.iterrows():
            if row['Model'] == 'Qwen3-14B Base':
                continue
            improvement_data.append({
                'Model': row['Model'],
                'Accuracy Δ': (row['Accuracy'] - base_acc) * 100,
                'F1-Score Δ': (row['F1-Score'] - base_f1) * 100,
                'Norm Score Δ': (row['Mean_Normalized_Score'] - base_norm) * 100,
            })
        
        if improvement_data:
            imp_df = pd.DataFrame(improvement_data)
            
            fig, ax = plt.subplots(figsize=(max(14, 1.5 * len(imp_df)), 8))
            imp_cats = ['Accuracy Δ', 'F1-Score Δ', 'Norm Score Δ']
            x = np.arange(len(imp_cats))
            width = 0.8 / len(imp_df)
            
            for i, (_, row) in enumerate(imp_df.iterrows()):
                vals = [row[c] for c in imp_cats]
                bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width,
                              label=row['Model'], color=palette[model_names.index(row['Model'])],
                              edgecolor='white', linewidth=0.5)
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2., h,
                            f'{h:+.1f}%', ha='center',
                            va='bottom' if h >= 0 else 'top', fontsize=6)
            
            ax.set_xticks(x)
            ax.set_xticklabels(imp_cats, fontsize=11)
            ax.set_ylabel('Improvement (%)')
            ax.set_title('Improvement over Qwen3-14B Base', fontsize=14, fontweight='bold')
            ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1, 1))
            ax.axhline(y=0, color='black', linewidth=0.8)
            ax.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            plt.savefig(PLOTS_DIR / 'improvement_over_base.png', dpi=300, bbox_inches='tight')
            plt.savefig(PLOTS_DIR / 'improvement_over_base.pdf', bbox_inches='tight')
            plt.close()
    
    # ── 12. LoRA Comparison (only GRPO models) ────────────────
    lora_models = metrics_df[metrics_df['Model'].str.contains('GRPO')]
    if len(lora_models) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        metrics_to_plot = ['Accuracy', 'F1-Score', 'Mean_Normalized_Score', 'Precision', 'Recall']
        lora_melted = lora_models.melt(id_vars='Model', value_vars=metrics_to_plot,
                                        var_name='Metric', value_name='Score')
        sns.barplot(data=lora_melted, x='Metric', y='Score', hue='Model', ax=axes[0],
                    palette='Set2')
        axes[0].set_title('LoRA Models — Metric Comparison', fontsize=12, fontweight='bold')
        axes[0].set_ylim(0, 1.05)
        axes[0].legend(fontsize=8)
        axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30, ha='right', fontsize=8)
        
        # Normalized score distributions for LoRA models
        lora_box = []
        for m in model_registry:
            if 'GRPO' in m['display']:
                norms = [r.get("normalized_score", 0) for r in all_judge_results[m["key"]]]
                for ns in norms:
                    lora_box.append({"Model": m["display"], "Normalized Score": ns})
        if lora_box:
            lora_box_df = pd.DataFrame(lora_box)
            sns.violinplot(data=lora_box_df, x='Model', y='Normalized Score', ax=axes[1],
                          palette='Set2', inner='quartile')
            axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30, ha='right', fontsize=8)
        axes[1].set_title('LoRA Models — Score Distribution', fontsize=12, fontweight='bold')
        
        plt.suptitle('GRPO LoRA Reward Function Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / 'lora_comparison.png', dpi=300, bbox_inches='tight')
        plt.savefig(PLOTS_DIR / 'lora_comparison.pdf', bbox_inches='tight')
        plt.close()
    
    # ── 13. Criteria Count vs Score ───────────────────────────
    fig, ax = plt.subplots(figsize=(12, 7))
    criteria_data = []
    for m in model_registry[:5]:  # Plot for first 5 models to avoid clutter
        for r in all_judge_results[m["key"]]:
            criteria_data.append({
                "Model": m["display"],
                "Num Criteria": r.get("num_criteria", 0),
                "Normalized Score": r.get("normalized_score", 0),
            })
    if criteria_data:
        criteria_df = pd.DataFrame(criteria_data)
        sns.scatterplot(data=criteria_df, x='Num Criteria', y='Normalized Score',
                       hue='Model', alpha=0.4, ax=ax, s=20)
        ax.set_title('Performance vs Number of Rubric Criteria', fontsize=14, fontweight='bold')
        ax.set_xlabel('Number of Criteria')
        ax.set_ylabel('Normalized Score')
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'criteria_vs_score.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'criteria_vs_score.pdf', bbox_inches='tight')
    plt.close()
    
    # ── 14. Heatmap of all metrics ────────────────────────────
    fig, ax = plt.subplots(figsize=(max(12, 0.6 * n_models), max(8, 0.5 * n_models)))
    hm_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'MCC', 'Cohen_Kappa', 'Mean_Normalized_Score']
    hm_data = metrics_df.set_index('Model')[hm_cols]
    sns.heatmap(hm_data, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax,
                linewidths=0.5, vmin=0, vmax=1)
    ax.set_title('Comprehensive Metrics Heatmap', fontsize=14, fontweight='bold')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right', fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'metrics_heatmap.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'metrics_heatmap.pdf', bbox_inches='tight')
    plt.close()
    
    # ── 15. Summary Dashboard ─────────────────────────────────
    fig = plt.figure(figsize=(20, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.35)
    
    # Top-left: Best models table
    ax_table = fig.add_subplot(gs[0, :])
    ax_table.axis('off')
    top5 = metrics_df.nlargest(5, 'F1-Score')[['Model', 'Type', 'Accuracy', 'F1-Score', 'Mean_Normalized_Score']]
    table = ax_table.table(
        cellText=top5.round(4).values,
        colLabels=top5.columns,
        cellLoc='center', loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.5)
    ax_table.set_title('Top 5 Models by F1-Score', fontsize=14, fontweight='bold', pad=20)
    
    # Bottom subplots
    ax1 = fig.add_subplot(gs[1, 0])
    sorted_df = metrics_df.sort_values('Accuracy', ascending=True)
    ax1.barh(sorted_df['Model'], sorted_df['Accuracy'], color=palette[:n_models])
    ax1.set_title('Accuracy', fontsize=11, fontweight='bold')
    ax1.set_xlim(0, 1)
    ax1.tick_params(axis='y', labelsize=7)
    
    ax2 = fig.add_subplot(gs[1, 1])
    sorted_df2 = metrics_df.sort_values('F1-Score', ascending=True)
    ax2.barh(sorted_df2['Model'], sorted_df2['F1-Score'], color=palette[:n_models])
    ax2.set_title('F1-Score', fontsize=11, fontweight='bold')
    ax2.set_xlim(0, 1)
    ax2.tick_params(axis='y', labelsize=7)
    
    ax3 = fig.add_subplot(gs[1, 2])
    sorted_df3 = metrics_df.sort_values('Mean_Normalized_Score', ascending=True)
    ax3.barh(sorted_df3['Model'], sorted_df3['Mean_Normalized_Score'], color=palette[:n_models])
    ax3.set_title('Mean Norm Score', fontsize=11, fontweight='bold')
    ax3.set_xlim(0, 1)
    ax3.tick_params(axis='y', labelsize=7)
    
    # Type distribution
    ax4 = fig.add_subplot(gs[2, 0])
    type_counts = metrics_df['Type'].value_counts()
    type_color_list = [{'local': '#2196F3', 'groq': '#4CAF50', 'ollama': '#FF9800'}[t] for t in type_counts.index]
    ax4.pie(type_counts.values, labels=type_counts.index, autopct='%1.0f%%',
            colors=type_color_list, startangle=90)
    ax4.set_title('Model Types', fontsize=11, fontweight='bold')
    
    # Avg metrics by type
    ax5 = fig.add_subplot(gs[2, 1:])
    type_avg = metrics_df.groupby('Type')[['Accuracy', 'F1-Score', 'Mean_Normalized_Score']].mean()
    type_avg.plot(kind='bar', ax=ax5, color=['#1976D2', '#388E3C', '#F57C00'], edgecolor='white')
    ax5.set_title('Average Metrics by Model Type', fontsize=11, fontweight='bold')
    ax5.set_xticklabels(ax5.get_xticklabels(), rotation=0)
    ax5.set_ylim(0, 1)
    ax5.legend(fontsize=8)
    
    plt.suptitle(f'Comprehensive Evaluation Dashboard — {TIMESTAMP}',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.savefig(PLOTS_DIR / 'evaluation_dashboard.png', dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'evaluation_dashboard.pdf', bbox_inches='tight')
    plt.close()
    
    logger.info(f"All visualizations saved to {PLOTS_DIR}")


# =============================================================================
# SAVE ALL RESULTS
# =============================================================================
def save_results(model_registry, all_responses, all_judge_results, ground_truth,
                 metrics_df, mcnemar_df, model_times):
    """Save all results to disk."""
    logger.info("Saving results...")
    
    # 1. Metrics CSV
    metrics_df.to_csv(OUTPUT_DIR / 'evaluation_metrics.csv', index=False)
    metrics_df.to_parquet(OUTPUT_DIR / 'evaluation_metrics.parquet', index=False)
    logger.info(f"  Saved metrics to evaluation_metrics.csv/.parquet")
    
    # 2. McNemar's test results
    if len(mcnemar_df) > 0:
        mcnemar_df.to_csv(OUTPUT_DIR / 'mcnemar_test_results.csv', index=False)
        mcnemar_df.to_parquet(OUTPUT_DIR / 'mcnemar_test_results.parquet', index=False)
        logger.info(f"  Saved McNemar's test to mcnemar_test_results.csv")
    
    # 3. Model responses (JSONL per model)
    for m in model_registry:
        responses = all_responses[m["key"]]
        judge_results = all_judge_results[m["key"]]
        
        # Combine responses with judge results
        combined = []
        for i, (resp, judge) in enumerate(zip(responses, judge_results)):
            combined.append({
                "sample_idx": resp["sample_idx"],
                "prompt": resp["prompt"],
                "response": resp["response"],
                "response_time_s": resp["time_s"],
                "judge_score": judge["score"],
                "normalized_score": judge.get("normalized_score", 0),
                "positive_scored": judge.get("positive_scored", 0),
                "max_positive": judge.get("max_positive", 0),
                "negative_scored": judge.get("negative_scored", 0),
                "max_negative": judge.get("max_negative", 0),
                "num_criteria": judge.get("num_criteria", 0),
                "criteria_results": judge.get("criteria_results", []),
                "ground_truth": ground_truth[i],
            })
        
        # Save as JSONL
        safe_name = m["key"].replace("/", "_").replace(":", "_")
        resp_path = RESPONSES_DIR / f"{safe_name}_responses.jsonl"
        with open(resp_path, 'w') as f:
            for entry in combined:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        
        logger.info(f"  Saved {len(combined)} responses for {m['display']}")
    
    # 4. Ground truth
    gt_path = OUTPUT_DIR / 'ground_truth.json'
    with open(gt_path, 'w') as f:
        json.dump(ground_truth, f)
    
    # 5. Evaluation dataset info
    eval_info = []
    for idx, row in eval_dataset.iterrows():
        user_prompt = ""
        if isinstance(row['prompt'], list):
            for msg in row['prompt']:
                if msg.get('role') == 'user':
                    user_prompt = msg['content']
                    break
        rubrics = row.get('rubrics', [])
        eval_info.append({
            "sample_idx": idx,
            "prompt_id": row.get('prompt_id', ''),
            "question": user_prompt[:500],
            "num_rubrics": len(rubrics) if isinstance(rubrics, list) else 0,
            "completion_preview": str(row.get('completion', ''))[:300],
        })
    
    eval_info_path = OUTPUT_DIR / 'evaluation_dataset_info.jsonl'
    with open(eval_info_path, 'w') as f:
        for entry in eval_info:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    # 6. Timing summary
    timing_data = []
    for m in model_registry:
        times = model_times[m["key"]]
        if times:
            timing_data.append({
                "Model": m["display"],
                "Type": m["type"],
                "Mean_Time_s": float(np.mean(times)),
                "Median_Time_s": float(np.median(times)),
                "P95_Time_s": float(np.percentile(times, 95)),
                "Min_Time_s": float(np.min(times)),
                "Max_Time_s": float(np.max(times)),
                "Total_Time_s": float(np.sum(times)),
            })
    
    timing_df = pd.DataFrame(timing_data)
    timing_df.to_csv(OUTPUT_DIR / 'response_times.csv', index=False)
    
    # 7. Config / metadata
    config = {
        "timestamp": TIMESTAMP,
        "eval_samples": len(eval_dataset),
        "n_models": len(model_registry),
        "models": [{"key": m["key"], "display": m["display"], "type": m["type"]} for m in model_registry],
        "judge_model": args.judge_model,
        "gpu": args.gpu,
        "output_dir": str(OUTPUT_DIR),
    }
    with open(OUTPUT_DIR / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    logger.info(f"\nAll results saved to: {OUTPUT_DIR}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    logger.info("Starting comprehensive evaluation pipeline...")
    
    # Step 1: Smoke test
    smoke_failures = []
    if not args.skip_smoke:
        smoke_results, smoke_failures = run_smoke_test()
        if args.smoke_only:
            logger.info("Smoke test complete (--smoke-only). Exiting.")
            return
    else:
        logger.info("Smoke test skipped (--skip-smoke)")
    
    # Step 2: Build model registry
    model_registry = build_model_registry(smoke_failures)
    logger.info(f"\nActive models for evaluation: {len(model_registry)}")
    for m in model_registry:
        logger.info(f"  [{m['type']:6s}] {m['display']}")
    
    if len(model_registry) == 0:
        logger.error("No models available for evaluation. Exiting.")
        return
    
    # Step 3: Run evaluation
    all_responses, all_judge_results, ground_truth, model_times = run_evaluation(model_registry)
    
    # Step 4: Compute metrics
    metrics_df = compute_all_metrics(model_registry, all_judge_results, ground_truth)
    
    # Step 5: McNemar's test
    mcnemar_df = compute_mcnemar_matrix(model_registry, all_judge_results, ground_truth)
    
    # Step 6: Save everything
    save_results(model_registry, all_responses, all_judge_results, ground_truth,
                 metrics_df, mcnemar_df, model_times)
    
    # Step 7: Create visualizations
    create_visualizations(metrics_df, model_registry, all_judge_results, ground_truth,
                          mcnemar_df, model_times)
    
    # Step 8: Print final summary
    logger.info("\n" + "=" * 80)
    logger.info("EVALUATION COMPLETE")
    logger.info("=" * 80)
    logger.info(f"\nModels evaluated: {len(model_registry)}")
    logger.info(f"Samples per model: {len(eval_dataset)}")
    logger.info(f"Output directory: {OUTPUT_DIR}")
    logger.info(f"\nTop 5 models by F1-Score:")
    top5 = metrics_df.nlargest(5, 'F1-Score')
    for _, row in top5.iterrows():
        logger.info(f"  {row['Model']:40s} F1={row['F1-Score']:.4f}  Acc={row['Accuracy']:.4f}  NormScore={row['Mean_Normalized_Score']:.4f}")
    
    logger.info(f"\nSignificant pairwise differences (p < 0.05):")
    sig = mcnemar_df[mcnemar_df['Significant_0.05'] == True]
    if len(sig) > 0:
        for _, row in sig.iterrows():
            logger.info(f"  {row['Model_1']} vs {row['Model_2']}: χ²={row['Chi2']:.2f}, p={row['P_Value']:.4f}")
    else:
        logger.info("  None")
    
    logger.info(f"\nArtifacts:")
    logger.info(f"  {OUTPUT_DIR / 'evaluation_metrics.csv'}")
    logger.info(f"  {OUTPUT_DIR / 'mcnemar_test_results.csv'}")
    logger.info(f"  {RESPONSES_DIR / '*.jsonl'}")
    logger.info(f"  {PLOTS_DIR / '*.png'}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
