"""
Downstream zero-shot accuracy for IN-MEMORY (possibly pruned) models, used by Exp 3.

The models here exist only in memory after pruning, so the repo's loaders (which call
from_pretrained) cannot be used. Instead:
  - Diffusion models: LLaDiffusionLM from evaluation/eval_diffusion.py, the repo's
    Monte-Carlo ELBO multiple-choice scorer, constructed around the already-loaded model
    (same pattern as the root-level _wrap_model_for_lm_eval, which cannot be imported here).
  - Autoregressive models: lm-eval's HFLM around the same model object.

Failures are returned as status "failed" with the reason. Nothing is filled in or estimated.
Requires lm-eval (pinned to 0.4.12 in requirements.txt) importable in the environment.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Dict

import torch

from kfac_vs_hessian.experiments.common import resolve_mask_token_id


class _LogitsView(torch.nn.Module):
    """Expose `.logits` on models that return a bare tensor (the scorer reads `.logits`).
    Shares the wrapped module's parameters; nothing is copied. Pass-through for HF models."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x):
        out = self.inner(x)
        return out if hasattr(out, "logits") else SimpleNamespace(logits=out)


def make_dream_lm(model, tokenizer, cfg: Dict[str, Any]):
    """
    DreamLM (evaluation/eval_dream.py) around an already-loaded model. Dream predicts token i
    from position i-1, so its scorer shifts logits by one and keeps BOS/EOS unmasked; the
    LLaDA scorer does neither and would score Dream from misaligned logits.
    """
    from evaluation.eval_dream import DreamLM

    dc = cfg.get("downstream", {}) or {}
    batch_size = int(dc.get("batch_size", 16))
    mc_num = int(dc.get("mc_num", 128))
    if mc_num % batch_size != 0:
        raise ValueError(f"downstream.mc_num ({mc_num}) must be divisible by batch_size ({batch_size})")
    # The same mask id the training/eval loss uses (set first: DreamLM otherwise falls back
    # to model.config, which wrapped or synthetic models may not have).
    mask_id = resolve_mask_token_id(cfg, model=model, tokenizer=tokenizer)
    tokenizer.mask_token_id = mask_id
    lm = DreamLM(
        model=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        mc_num=mc_num,
        device=str(next(model.parameters()).device),
        add_bos_token=True,
        max_length=int(dc.get("max_length", 2048)),
        # Same guidance convention as the LLaDA path: config cfg=0 means no guidance.
        # LLaDA: uncond + (cfg+1)(cond-uncond); Dream: uncond + w(cond-uncond), on when w > 1.
        classifier_free_guidance=1.0 + float(dc.get("cfg", 0.0)),
    )
    lm.mask_id = mask_id
    return lm


def make_diffusion_lm(model, tokenizer, cfg: Dict[str, Any]):
    """Diffusion scorer around an already-loaded model (no from_pretrained): DreamLM for
    shifted-logit models (model.shift_logits: true), else LLaDiffusionLM."""
    if bool(cfg.get("model", {}).get("shift_logits", False)):
        return make_dream_lm(model, tokenizer, cfg)

    from lm_eval.api.model import LM
    from evaluation.eval_diffusion import LLaDiffusionLM

    dc = cfg.get("downstream", {}) or {}
    batch_size = int(dc.get("batch_size", 16))
    mc_num = int(dc.get("mc_num", 128))
    if mc_num % batch_size != 0:
        raise ValueError(f"downstream.mc_num ({mc_num}) must be divisible by batch_size ({batch_size})")

    lm = LLaDiffusionLM.__new__(LLaDiffusionLM)  # skip __init__: it would load the model again
    LM.__init__(lm)
    lm.model = _LogitsView(model)
    lm.tokenizer = tokenizer
    lm.mask_id = resolve_mask_token_id(cfg, model=model, tokenizer=tokenizer)
    tokenizer.mask_token_id = lm.mask_id
    lm._device = next(model.parameters()).device
    lm.batch_size_per_gpu = batch_size
    lm.mc_num = mc_num
    lm.is_check_greedy = False
    lm.cfg = float(dc.get("cfg", 0.0))  # classifier-free guidance off unless configured
    lm.steps = int(dc.get("steps", 64))
    lm.gen_length = int(dc.get("gen_length", 256))
    lm.block_length = int(dc.get("block_length", 256))
    lm.remasking = str(dc.get("remasking", "low_confidence"))
    return lm


def run_downstream(model, tokenizer, cfg: Dict[str, Any], is_diffusion: bool) -> Dict[str, Any]:
    tasks = list(cfg["data"].get("downstream_tasks") or [])
    if not tasks:
        return {"status": "skipped", "reason": "no downstream_tasks configured"}
    if tokenizer is None:
        return {"status": "skipped", "reason": "no tokenizer (synthetic model)"}

    dc = cfg.get("downstream", {}) or {}
    limit = dc.get("limit")  # None = full task; set a limit only as a documented subsample
    try:
        from evaluation.lm_eval_utils import evaluate_tasks, extract_task_metrics, headline
    except ImportError as exc:
        return {"status": "failed", "reason": f"lm-eval not importable: {exc}"}

    try:
        if is_diffusion:
            lm = make_diffusion_lm(model, tokenizer, cfg)
        else:
            from lm_eval.models.huggingface import HFLM

            lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=int(dc.get("batch_size", 16)))
        raw = evaluate_tasks(lm, tasks, limit=limit)
        metrics = extract_task_metrics(raw)
        per_task = {t: float(headline(metrics, t)) for t in tasks}
        vals = [v for v in per_task.values() if not math.isnan(v)]
        return {
            "status": "ok",
            "accuracy": per_task,
            "mean_accuracy": (sum(vals) / len(vals)) if vals else math.nan,
            "n_tasks_scored": len(vals),
            "limit": limit,
            "scorer": type(lm).__name__,
            "mc_num": int(dc.get("mc_num", 128)) if is_diffusion else None,
            "cfg": float(dc.get("cfg", 0.0)) if is_diffusion else None,
        }
    except Exception as exc:  # reported, never silently filled in
        return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
