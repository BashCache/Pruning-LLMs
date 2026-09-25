"""
zero_shot.py — Zero-shot task evaluation using lm-evaluation-harness.

Tasks (matching SparseGPT/Wanda protocol, §6.2):
  - piqa
  - arc_easy
  - arc_challenge
  - boolq
  - hellaswag
  - winogrande
  - openbookqa

Reports per-task accuracy and MEAN across all 7 tasks (the primary summary
number used in SparseGPT/Wanda papers for comparability).

This wraps the lm-evaluation-harness (EleutherAI) CLI or Python API.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from typing import Optional


# Standard 7-task set matching SparseGPT/Wanda evaluation protocol
STANDARD_TASKS = [
    "piqa",
    "arc_easy",
    "arc_challenge",
    "boolq",
    "hellaswag",
    "winogrande",
    "openbookqa",
]


def run_zero_shot_eval(
    model: "nn.Module",
    model_name: str,
    tasks: list[str] = STANDARD_TASKS,
    batch_size: int = 4,
    device: str = "cuda",
    model_save_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    """
    Run zero-shot evaluation on the 7 standard tasks using lm-evaluation-harness.

    This function saves the model to a temp directory (if not already saved),
    then calls lm-eval as a subprocess for compatibility with all model types.

    Args:
        model:           Pruned (or original) LM model.
        model_name:      Original model name (for tokenizer).
        tasks:           List of task names. Default = 7 standard tasks.
        batch_size:      Batch size for eval.
        device:          Eval device.
        model_save_path: If provided, model is already saved here. If None,
                         saves to a temp directory.
        cache_dir:       Directory to cache downloaded HuggingFace tokenizers/models.
        verbose:         Logging.

    Returns:
        Dict with per-task accuracy and "mean_accuracy" (mean across all tasks).
    """
    start_time = time.time()

    # Save model if not already saved
    if model_save_path is None:
        tmpdir = tempfile.mkdtemp(prefix="eigendamage_eval_")
        if verbose:
            print(f"[zero_shot] Saving model to {tmpdir}...")
        model.save_pretrained(tmpdir)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=False, cache_dir=cache_dir)
        tok.save_pretrained(tmpdir)
        model_path = tmpdir
    else:
        model_path = model_save_path

    # Build task string
    task_str = ",".join(tasks)
    output_path = os.path.join(model_path, "lm_eval_results.json")

    # Run lm_eval via subprocess
    cmd = [
        "python", "-m", "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={model_path},dtype=float16",
        "--tasks", task_str,
        "--batch_size", str(batch_size),
        "--device", device,
        "--output_path", output_path,
        "--log_samples",
    ]

    if verbose:
        print(f"[zero_shot] Running lm-eval on tasks: {task_str}")
        print(f"[zero_shot] Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=not verbose, text=True)
    if result.returncode != 0:
        print(f"[zero_shot] WARNING: lm_eval exited with code {result.returncode}")
        if result.stderr:
            print(result.stderr[-2000:])

    # Parse results
    results = _parse_lm_eval_results(output_path, tasks, verbose)

    elapsed = time.time() - start_time
    results["eval_time_sec"] = elapsed

    if verbose:
        print(f"[zero_shot] Mean accuracy: {results.get('mean_accuracy', 'N/A'):.4f}")

    return results


def _parse_lm_eval_results(
    output_path: str,
    tasks: list[str],
    verbose: bool,
) -> dict:
    """
    Parse lm-eval output JSON and compute mean accuracy.
    Handles both the old and new lm-eval output formats.
    """
    if not os.path.exists(output_path):
        print(f"[zero_shot] Warning: lm-eval output not found at {output_path}")
        return {t: None for t in tasks}

    with open(output_path) as f:
        data = json.load(f)

    # lm-eval output format (v0.4+): data["results"][task]["acc,none"] or ["acc"]
    task_results = data.get("results", {})

    per_task = {}
    for task in tasks:
        # Try common key formats
        task_data = task_results.get(task, {})
        acc = (
            task_data.get("acc,none")
            or task_data.get("acc_norm,none")
            or task_data.get("acc")
            or task_data.get("acc_norm")
            or None
        )
        per_task[task] = acc

        if verbose and acc is not None:
            print(f"  {task:25s}: {acc:.4f}")

    valid_accs = [v for v in per_task.values() if v is not None]
    mean_acc = sum(valid_accs) / len(valid_accs) if valid_accs else None

    return {**per_task, "mean_accuracy": mean_acc}


def run_zero_shot_python_api(
    model: "nn.Module",
    model_name: str,
    tasks: list[str] = STANDARD_TASKS,
    batch_size: int = 4,
    device: str = "cuda",
    cache_dir: Optional[str] = None,
) -> dict:
    """
    Alternative: use lm-eval Python API directly (no subprocess, faster).
    Requires lm-eval >= 0.4.0.
    """
    try:
        import lm_eval
        from lm_eval import simple_evaluate
        from lm_eval.models.huggingface import HFLM
    except ImportError:
        raise ImportError(
            "lm-eval >= 0.4.0 is required. "
            "Install with: pip install lm-eval"
        )

    tokenizer_args = {"cache_dir": cache_dir} if cache_dir else {}
    lm = HFLM(
        pretrained=model,
        tokenizer=model_name,
        tokenizer_args=tokenizer_args if tokenizer_args else None,
        batch_size=batch_size,
        device=device,
        dtype="float16",
    )

    results = simple_evaluate(
        model=lm,
        tasks=tasks,
        batch_size=batch_size,
        device=device,
    )

    per_task = {}
    for task in tasks:
        task_data = results["results"].get(task, {})
        acc = task_data.get("acc,none") or task_data.get("acc") or None
        per_task[task] = acc

    valid_accs = [v for v in per_task.values() if v is not None]
    mean_acc = sum(valid_accs) / len(valid_accs) if valid_accs else None

    return {**per_task, "mean_accuracy": mean_acc}
