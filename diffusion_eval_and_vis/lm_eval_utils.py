"""
lm_eval_utils.py - flatten lm-eval results into {name: value}.
"""

import logging
import math
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Tasks that keep lm-eval's own built-in few-shot setting (gsm8k: 5 shots).  Everything else is zero-shot.
BUILTIN_FEWSHOT_TASKS = ("gsm8k",)

def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

def extract_task_metrics(task_results: dict) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for task, metrics in (task_results or {}).get("results", {}).items():
        for key, raw in metrics.items():
            val = _num(raw)
            if val is None or "," not in key:
                continue
            name, filt = key.split(",", 1)
            is_err = name.endswith("_stderr")
            base = name[: -len("_stderr")] if is_err else name
            if base == "acc" and filt == "none":
                label = f"acc_stderr_{task}" if is_err else f"acc_{task}"
            else:
                filt = filt.replace("-", "_")
                label = f"{base}_stderr_{filt}_{task}" if is_err else f"{base}_{filt}_{task}"
            out[label] = val
        if f"acc_{task}" not in out and "acc" in metrics and _num(metrics["acc"]) is not None:   # older lm-eval layout
            out[f"acc_{task}"] = float(metrics["acc"])
    return out

def headline(results: Dict[str, float], task: str) -> float:
    """The number to quote for a task: acc, else strict-match exact match, else flexible-extract, else NaN."""
    for key in (f"acc_{task}", f"exact_match_strict_match_{task}", f"exact_match_flexible_extract_{task}"):
        if key in results:
            return results[key]
    return math.nan

def _merge_results(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        elif k not in out:
            out[k] = v
    return out

def evaluate_tasks(model, tasks: List[str], limit: Optional[int] = None, model_args: Optional[str] = None,
                   log_samples: bool = False, simple_evaluate=None) -> dict:
    """
    lm-eval evaluation with the repo's few-shot policy: gsm8k keeps lm-eval's built-in 5 shots, every other task
    is evaluated zero-shot (num_fewshot=0 is passed explicitly, which would otherwise also override gsm8k's 5).

    The two groups are separate lm_eval.simple_evaluate calls and their result dicts are merged; with only one group
    present it is a single call, exactly as before.  `model` may be an LM object or a registered model name
    (then `model_args` is passed along).  The resulting "n-shot" entry records what was actually used.
    """
    if simple_evaluate is None:
        import lm_eval
        simple_evaluate = lm_eval.simple_evaluate
    tasks = list(tasks)
    groups = [
        ([t for t in tasks if t not in BUILTIN_FEWSHOT_TASKS], 0),
        ([t for t in tasks if t in BUILTIN_FEWSHOT_TASKS], None), 
    ]
    merged: Optional[dict] = None
    for group, shots in groups:
        if not group:
            continue
        kw = dict(model=model, tasks=group, num_fewshot=shots, limit=limit, log_samples=log_samples)
        if model_args is not None:
            kw["model_args"] = model_args
        res = simple_evaluate(**kw)
        merged = res if merged is None else _merge_results(merged, res)
    if merged is not None:
        logger.info(f"n-shot per task: {merged.get('n-shot', {})}")
    return merged
