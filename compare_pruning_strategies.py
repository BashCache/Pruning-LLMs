"""
compare_pruning_strategies.py

Compare multiple score-aggregation strategies for Kronecker-OBD structural
pruning of LLaDA, using *pre-computed* KFAC statistics.

Inputs
------
  --kfac_store  : .pt file with raw {layer -> {timestep -> {diag_G, diag_WAW, ...}}}
  --scores_pkl  : optional .pkl PruningScoreStore with pre-computed raw per-timestep scores
  --model       : HuggingFace id or local path to LLaDA checkpoint

For each aggregation strategy, the script:
  1. Re-aggregates scores from raw per-timestep data
  2. Applies coupled structured pruning (same logic as KFACOBDDiffusionPruner)
  3. Evaluates perplexity on wikitext2 + c4
  4. Restores weights for the next strategy

Usage
-----
python compare_pruning_strategies.py \\
    --model           ./llada_pruned_2048_64timesteps \\
    --kfac_store      kfac_store_activations_gradients_backup_2048_64timesteps.pt \\
    --scores_pkl      llada_pruned_2048_64timesteps/pruning_scores.pkl \\
    --sparsity        0.3 \\
    --total_timesteps 1000 \\
    --output_dir      ./strategy_comparison_results \\
    --device          cuda
"""

import argparse
import copy
import json
import logging
import math
import os
import re
import sys
import time
import traceback
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from safetensors.torch import save_file

from lm_eval.api.model import LM as _LM_base
import lm_eval as _lm_eval_lib

# ── make project root importable ─────────────────────────────────────────── #
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.base_config import (
    SparsityConfig,
    SparsityScope,
    SparsityType,
)
from metrics.diffusion_pruning_score_store import PruningScoreStore
from metrics.efficiency import EfficiencyMetrics
from utils.model_utils import load_llada_model_and_tokenizer
from diffusion_eval_and_vis.eval_diffusion import (
    evaluate_perplexity,
    MASK_TOKEN_ID_DEFAULT,
    LLaDiffusionLM as _LLaDiffusionLM,
)


# ======================================================================== #
#  Thin factory: wrap an already-loaded model in LLaDiffusionLM             #
#  (bypasses from_pretrained so we evaluate the pruned in-memory model)     #
# ======================================================================== #

def _wrap_model_for_lm_eval(model, tokenizer, batch_size: int, mc_num: int, device: str, steps: int = 64):
    """
    Construct a LLaDiffusionLM instance around an *already-loaded* model
    without calling from_pretrained.  All scoring logic (MC diffusion
    log-likelihood, _forward_process, loglikelihood …) comes from
    LLaDiffusionLM in eval_diffusion.py — no duplication here.

    Note: Only tasks using loglikelihood / multiple_choice output types are
    supported (e.g. arc_easy, winogrande, piqa, boolq, openbookqa).
    Tasks that require generate_until (e.g. gsm8k) are not compatible with
    diffusion MC log-likelihood scoring and must be excluded.
    """
    lm = object.__new__(_LLaDiffusionLM)   # skip __init__ / from_pretrained

    # Properly initialise the lm-eval LM base class so the harness
    # internal state (cache_hook, etc.) is correctly wired up.
    if _LM_base is not None:
        _LM_base.__init__(lm)

    # Replicate the attribute layout set by LLaDiffusionLM.__init__
    lm._accelerator       = None
    lm._rank              = 0
    lm._world_size        = 1
    lm.model              = model
    lm.tokenizer          = tokenizer
    lm.mask_id            = (
        getattr(model.config, "mask_token_id", None)
        or getattr(tokenizer, "mask_token_id", None)
        or MASK_TOKEN_ID_DEFAULT
    )
    lm._device            = torch.device(device)
    lm.batch_size_per_gpu = int(batch_size)
    lm.mc_num             = int(mc_num)
    assert lm.mc_num % lm.batch_size_per_gpu == 0, (
        f"mc_num ({mc_num}) must be divisible by batch_size ({batch_size})"
    )
    lm.is_check_greedy    = False
    lm.cfg                = 0.0
    lm.steps              = int(steps)
    lm.gen_length         = 512
    lm.block_length       = 512
    lm.remasking          = "low_confidence"
    return lm

# Reuse the same row/col score functions and layer classification helpers
from methods.kfac_obd_diffusion import (
    _kfac_obd_row_scores,
    _kfac_obd_col_scores,
    UP_PROJ_KEYWORDS,
    DOWN_PROJ_KEYWORDS,
    ATTN_Q_KEYWORDS,
    ATTN_K_KEYWORDS,
    ATTN_V_KEYWORDS,
    ATTN_OUT_KEYWORDS,
    ALL_BLOCK_KEYWORDS,
    _is_up_proj_layer,
    _is_down_proj_layer,
    _is_q_proj_layer,
    _is_k_proj_layer,
    _is_v_proj_layer,
    _is_attn_out_layer,
    _get_block_prefix,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ======================================================================== #
#  Strategy registry                                                          #
# ======================================================================== #

def _make_strategies(total_timesteps: int = 1000) -> List[Dict]:
    """
    Return a list of strategy dicts, each with keys:
        name       : human-readable label
        method     : 'sum' | 'mean' | 'log_decay'
        kwargs     : extra kwargs forwarded to PruningScoreStore.aggregate()
        _custom    : optional tag for custom weight functions (injected below)
    """
    strategies = [
        # ── 1. Baseline: unweighted sum ───────────────────────────────── #
        {
            "name"  : "sum",
            "method": "sum",
            "kwargs": {},
        },
        # ── 2. Mean (uniform average) ─────────────────────────────────── #
        {
            "name"  : "mean",
            "method": "mean",
            "kwargs": {},
        },
        # ── 3. Log-decay (default alpha_min=0, alpha_max=1) ────────────── #
        {
            "name"  : "log_decay_a0_1",
            "method": "log_decay",
            "kwargs": {"alpha_min": 0.0, "alpha_max": 1.0},
        },
        # ── 5. Log-decay high emphasis on early (clean) timesteps ─────── #
        {
            "name"  : "log_decay_a1_0",
            "method": "log_decay",
            "kwargs": {"alpha_min": 1.0, "alpha_max": 0.0},
        },
        # ── 6. Log-decay reversed: emphasise noisy timesteps ──────────── #
        {
            "name"   : "log_decay_reversed",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "log_reversed",
        },
        # ── 7. Square-root decay (weight ∝ sqrt(T-t+1)) ──────────────── #
        {
            "name"   : "sqrt_decay",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "sqrt_decay",
        },
        # ── 8. Linear ramp (recency bias: weight ∝ t / T_max) ─────────── #
        {
            "name"   : "linear_ramp",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "linear_ramp",
        },
        # ── 9. Inverse linear (anti-recency: weight ∝ 1 - t/T_max) ──── #
        {
            "name"   : "inv_linear",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "inv_linear",
        },
        # ── 10. Inverse quadratic (sharp clean-step focus: weight ∝ (1 - t/T)^2) #
        {
            "name"   : "inv_quadratic",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "inv_quadratic",
        },
        # ── 11. Exponential decay (weight ∝ exp(-2t / T_max)) ───────── #
        {
            "name"   : "exp_decay",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "exp_decay",
        },
        # ── 12. Cosine annealed decay (smooth S-curve clean focus) ────── #
        {
            "name"   : "cosine_decay",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "cosine_decay",
        },
        # ── 13. Gaussian bandpass (mid-diffusion window focus, center=0.5T) #
        {
            "name"   : "gaussian_bandpass",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "gaussian_bandpass",
        },
        # ── 14. Triangular window (mid-diffusion linear tent focus) ────── #
        {
            "name"   : "triangular_window",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "triangular_window",
        },
        # ── 15. Binary Mask Entropy weighting (peaks at t=0.5T) ───────── #
        {
            "name"   : "mask_entropy",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "mask_entropy",
        },
        # ── 16. Discrete SNR weighting (w(t) ∝ (T - t) / (t + 10)) ─────── #
        {
            "name"   : "snr_weighted",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "snr_weighted",
        },
        # ── 17. Peak / Max-Pooling Saliency (score = max_t s_i(t)) ─────── #
        {
            "name"   : "max_pooling",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "max_pooling",
        },
        # ── 18. Softmax-Weighted Saliency across timesteps ────────────── #
        {
            "name"   : "softmax_weighted",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "softmax_weighted",
        },
        # ── 19. Top-25% Mean Saliency ─────────────────────────────────── #
        {
            "name"   : "topk_mean_25",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "topk_mean_25",
        },
        # ── 20. Mean + 1.0*std (rewards peak-sensitive neurons) ────────── #
        {
            "name"   : "mean_plus_1p0std",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "mean_var",
            "_mv_lambda": 1.0,
            "_mv_mode"  : "add",
        },
        # ── 21. Mean - 0.5*std (rewards consistently stable neurons) ───── #
        {
            "name"   : "mean_minus_0p5std",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "mean_var",
            "_mv_lambda": 0.5,
            "_mv_mode"  : "subtract",
        },
        # ── 22. Inv-Linear Weighted Mean + 1.0*std (Hybrid anti-recency + peak variance) #
        {
            "name"   : "inv_linear_mean_plus_1p0std",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "mean_var",
            "_mv_lambda": 1.0,
            "_mv_mode"  : "add",
            "_mv_weight_tag": "inv_linear",
        },
        # ── 23. Inv-Linear Weighted Mean - 0.5*std (Hybrid anti-recency + stability) #
        {
            "name"   : "inv_linear_mean_minus_0p5std",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "mean_var",
            "_mv_lambda": 0.5,
            "_mv_mode"  : "subtract",
            "_mv_weight_tag": "inv_linear",
        },
        # ── 24. Inv-Quadratic Weighted Mean + 1.0*std ──────────────────── #
        {
            "name"   : "inv_quadratic_mean_plus_1p0std",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "mean_var",
            "_mv_lambda": 1.0,
            "_mv_mode"  : "add",
            "_mv_weight_tag": "inv_quadratic",
        },
        # ── 25. Exponential Decay Weighted Mean + 1.0*std ──────────────── #
        {
            "name"   : "exp_decay_mean_plus_1p0std",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "mean_var",
            "_mv_lambda": 1.0,
            "_mv_mode"  : "add",
            "_mv_weight_tag": "exp_decay",
        },
        # ── 26. Inv-Linear Mean + 0.25*std (Moderate std bonus) ────────── #
        {
            "name"   : "inv_linear_mean_plus_0p25std",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "mean_var",
            "_mv_lambda": 0.25,
            "_mv_mode"  : "add",
            "_mv_weight_tag": "inv_linear",
        },
        # ── 27. Inv-Linear Mean + 0.5*std (Balanced std bonus) ─────────── #
        {
            "name"   : "inv_linear_mean_plus_0p5std",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "mean_var",
            "_mv_lambda": 0.5,
            "_mv_mode"  : "add",
            "_mv_weight_tag": "inv_linear",
        },
        # ── 28. Inv-Linear Mean + 0.75*std ─────────────────────────────── #
        {
            "name"   : "inv_linear_mean_plus_0p75std",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "mean_var",
            "_mv_lambda": 0.75,
            "_mv_mode"  : "add",
            "_mv_weight_tag": "inv_linear",
        },
        # ── 29. Inv-Linear Relative Volatility (Proportional Variance Bonus) #
        {
            "name"   : "inv_linear_relative_volatility",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "mean_var",
            "_mv_lambda": 0.5,
            "_mv_mode"  : "relative_volatility",
            "_mv_weight_tag": "inv_linear",
        },
        # ── 30. Inverse Sqrt Decay (w(t) = sqrt(1 - t/T)) ──────────────── #
        {
            "name"   : "inv_sqrt",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "inv_sqrt",
        },
        # ── 31. Inv-Sqrt Mean + 0.5*std ────────────────────────────────── #
        {
            "name"   : "inv_sqrt_mean_plus_0p5std",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "mean_var",
            "_mv_lambda": 0.5,
            "_mv_mode"  : "add",
            "_mv_weight_tag": "inv_sqrt",
        },
        # ── 32. Canonical Robust Fisher (S = 0.75*E + 0.25*R_0.90) ───────── #
        {
            "name"   : "robust_fisher",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "robust_fisher",
            "_robust_lambda": 0.25,
            "_robust_q"     : 0.90,
            "_robust_weight_tag": None,
        },
        # ── 33. Robust Fisher (λ=0.25, Q_0.90) ─────────────────────────── #
        {
            "name"   : "robust_fisher_lam0p25_q90",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "robust_fisher",
            "_robust_lambda": 0.25,
            "_robust_q"     : 0.90,
            "_robust_weight_tag": None,
        },
        # ── 34. Robust Fisher (λ=0.10, Q_0.90) ─────────────────────────── #
        {
            "name"   : "robust_fisher_lam0p1_q90",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "robust_fisher",
            "_robust_lambda": 0.10,
            "_robust_q"     : 0.90,
            "_robust_weight_tag": None,
        },
        # ── 35. Robust Fisher (λ=0.50, Q_0.90) ─────────────────────────── #
        {
            "name"   : "robust_fisher_lam0p5_q90",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "robust_fisher",
            "_robust_lambda": 0.50,
            "_robust_q"     : 0.90,
            "_robust_weight_tag": None,
        },
        # ── 36. Robust Fisher with SNR Weighting (λ=0.25, Q_0.90) ───────── #
        {
            "name"   : "robust_fisher_snr_lam0p25_q90",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "robust_fisher",
            "_robust_lambda": 0.25,
            "_robust_q"     : 0.90,
            "_robust_weight_tag": "snr_weighted",
        },
        # ── 37. Robust Fisher with Inv-Linear Weighting (λ=0.25, Q_0.90) ── #
        {
            "name"   : "robust_fisher_inv_linear_lam0p25_q90",
            "method" : "sum",
            "kwargs" : {},
            "_custom": "robust_fisher",
            "_robust_lambda": 0.25,
            "_robust_q"     : 0.90,
            "_robust_weight_tag": "inv_linear",
        },
    ]
    return strategies


def _build_custom_weights(
    tag           : str,
    timesteps     : List[int],
    total_timesteps: int,
) -> Dict[int, float]:
    """Build custom per-timestep weight dict for non-standard aggregations."""
    T = float(total_timesteps)
    weights: Dict[int, float] = {}

    if tag == "log_reversed":
        # Higher weight for larger (noisy) t:  w(t) = ln(t+1)
        for t in timesteps:
            weights[t] = math.log(float(t) + 1.0)

    elif tag == "sqrt_decay":
        # Heavier at small t (cleaner):  w(t) = sqrt(T - t + 1)
        for t in timesteps:
            weights[t] = math.sqrt(max(1.0, float(total_timesteps - t + 1)))

    elif tag == "linear_ramp":
        # Recency bias — heavier at noisy t:  w(t) = t / T_max
        T_max = float(max(timesteps)) if timesteps else T
        for t in timesteps:
            weights[t] = float(t) / T_max

    elif tag == "inv_linear":
        # Anti-recency — heavier at clean t:  w(t) = 1 - t / T_max
        T_max = float(max(timesteps)) if timesteps else T
        for t in timesteps:
            weights[t] = max(0.0, 1.0 - float(t) / T_max)

    elif tag == "inv_sqrt":
        # Anti-recency square root — smoother focus on clean t: w(t) = sqrt(1 - t / T_max)
        T_max = float(max(timesteps)) if timesteps else T
        for t in timesteps:
            weights[t] = math.sqrt(max(0.0, 1.0 - float(t) / T_max))

    elif tag == "inv_quadratic":
        # Anti-recency squared — sharper focus on clean t:  w(t) = (1 - t / T_max)^2
        T_max = float(max(timesteps)) if timesteps else T
        for t in timesteps:
            r = max(0.0, 1.0 - float(t) / T_max)
            weights[t] = r * r

    elif tag == "exp_decay":
        # Exponential clean-emphasis decay: w(t) = exp(-2 * t / T_max)
        T_max = float(max(timesteps)) if timesteps else T
        for t in timesteps:
            weights[t] = math.exp(-2.0 * float(t) / T_max)

    elif tag == "cosine_decay":
        # Cosine annealed decay: w(t) = 0.5 * (1 + cos(pi * t / T_max))
        T_max = float(max(timesteps)) if timesteps else T
        for t in timesteps:
            weights[t] = 0.5 * (1.0 + math.cos(math.pi * float(t) / T_max))

    elif tag == "gaussian_bandpass":
        # Mid-diffusion window focus: Gaussian centered at 0.5 * T_max, sigma = 0.2 * T_max
        T_max = float(max(timesteps)) if timesteps else T
        center = 0.5 * T_max
        sigma = 0.2 * T_max
        for t in timesteps:
            diff = float(t) - center
            weights[t] = math.exp(-0.5 * (diff / sigma) ** 2)

    elif tag == "triangular_window":
        # Mid-diffusion linear tent focus: w(t) = max(0, 1 - 2 * |t/T_max - 0.5|)
        T_max = float(max(timesteps)) if timesteps else T
        for t in timesteps:
            weights[t] = max(0.0, 1.0 - 2.0 * abs(float(t) / T_max - 0.5))

    elif tag == "mask_entropy":
        # Binary mask entropy: H(p) = -p log2(p) - (1-p) log2(1-p)
        T_max = float(max(timesteps)) if timesteps else T
        for t in timesteps:
            p = max(1e-4, min(1.0 - 1e-4, float(t) / T_max))
            weights[t] = -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

    elif tag == "snr_weighted":
        # Discrete signal-to-noise ratio: (T - t) / (t + 10)
        T_max = float(max(timesteps)) if timesteps else T
        for t in timesteps:
            weights[t] = max(0.0, float(T_max - t) / (float(t) + 10.0))

    else:
        for t in timesteps:
            weights[t] = 1.0

    return weights


# ======================================================================== #
#  Score computation from raw KFAC store                                     #
# ======================================================================== #

def _compute_raw_scores_from_kfac(
    kfac_store     : Dict,
    model          : nn.Module,
    prunable_layers: List[Tuple[str, nn.Module]],
    timestep_list  : List[int],
) -> PruningScoreStore:
    """
    Compute per-layer, per-timestep Kronecker-OBD row/column scores from the
    raw KFAC store and populate a fresh PruningScoreStore.
    """
    store = PruningScoreStore()

    for name, module in prunable_layers:
        W = module.weight.data.float()
        ts_store = kfac_store.get(name, {})

        if not ts_store:
            logger.warning(f"  No KFAC data for '{name}' – skipping.")
            continue

        is_col_score = _is_down_proj_layer(name) or _is_attn_out_layer(name)

        n_scored = 0
        for t in timestep_list:
            stats = ts_store.get(t)
            if not stats or stats.get("diag_G") is None:
                continue

            score = _kfac_obd_col_scores(W, stats) if is_col_score else _kfac_obd_row_scores(W, stats)
            store.add(name, t, score)
            n_scored += 1

        logger.debug(f"  {name}: scored at {n_scored}/{len(timestep_list)} timesteps")

    logger.info(f"  Raw scores computed for {len(store.layer_names)} layers.")
    return store


# ======================================================================== #
#  Mean-Variance aggregation                                                 #
# ======================================================================== #

def _aggregate_mean_variance(
    store          : PruningScoreStore,
    lam            : float = 1.0,
    mode           : str   = "subtract",
    weight_tag     : Optional[str] = None,
    total_timesteps: int = 1000,
) -> Dict[str, torch.Tensor]:
    """
    Aggregate per-timestep scores using a weighted mean ± λ·weighted_std combination.

    For each layer and each neuron/element i:
        s_i = mu_w(score_i)  ±  λ · std_w(score_i)
    where weights w(t) come from weight_tag (e.g. 'inv_linear').
    """
    aggregated: Dict[str, torch.Tensor] = {}

    for layer_name in store.layer_names:
        ts_scores = store._raw.get(layer_name, {})
        if not ts_scores:
            continue

        sorted_ts = sorted(ts_scores.keys())
        stacked = torch.stack(
            [ts_scores[t] for t in sorted_ts], dim=0
        ).float()  # (T, n_neurons)  or  (T, d_out, d_in)

        if weight_tag is not None:
            w_dict = _build_custom_weights(weight_tag, sorted_ts, total_timesteps)
            w_vec = torch.tensor(
                [w_dict.get(t, 1.0) for t in sorted_ts],
                device=stacked.device,
                dtype=stacked.dtype,
            )
            w_norm = w_vec / w_vec.sum().clamp(min=1e-8)
            # Reshape for broadcasting: (T, 1, 1...)
            w_bc = w_norm.view(-1, *([1] * (stacked.dim() - 1)))

            mu = (stacked * w_bc).sum(dim=0)
            diff_sq = (stacked - mu.unsqueeze(0)) ** 2
            std = torch.sqrt((diff_sq * w_bc).sum(dim=0).clamp(min=1e-8))
        else:
            mu  = stacked.mean(dim=0)
            std = stacked.std(dim=0)

        if mode == "subtract":
            agg = mu - lam * std
        elif mode == "add":
            agg = mu + lam * std
        elif mode == "relative_volatility":
            agg = mu * (1.0 + lam * (std / (mu.abs() + 1e-6)))
        else:
            raise ValueError(f"Unknown mode '{mode}'. Choose 'subtract', 'add', or 'relative_volatility'.")

        agg = agg - agg.min()
        aggregated[layer_name] = agg

    logger.info(
        f"[MeanVar] Aggregated {len(aggregated)} layers  "
        f"(λ={lam}, mode={mode}, weight_tag={weight_tag})"
    )
    return aggregated


def _aggregate_custom_non_linear(
    store: PruningScoreStore,
    tag  : str,
) -> Dict[str, torch.Tensor]:
    """Aggregate across timesteps using non-linear pooling (max-pooling, softmax-weighted, topk)."""
    aggregated: Dict[str, torch.Tensor] = {}

    for layer_name in store.layer_names:
        ts_scores = store._raw.get(layer_name, {})
        if not ts_scores:
            continue

        stacked = torch.stack(
            [ts_scores[t] for t in sorted(ts_scores.keys())], dim=0
        ).float()  # (T, n_neurons) or (T, d_out, d_in)

        if tag == "max_pooling":
            agg = stacked.max(dim=0).values
        elif tag == "softmax_weighted":
            tau = float(stacked.std().clamp(min=1e-6))
            probs = torch.softmax(stacked / tau, dim=0)
            agg = (probs * stacked).sum(dim=0)
        elif tag == "topk_mean_25":
            T_cnt = stacked.shape[0]
            k = max(1, int(math.ceil(0.25 * T_cnt)))
            topk_vals = stacked.topk(k, dim=0).values
            agg = topk_vals.mean(dim=0)
        else:
            agg = stacked.mean(dim=0)

        aggregated[layer_name] = agg

    logger.info(f"[NonLinearAgg] Aggregated {len(aggregated)} layers using '{tag}'")
    return aggregated


def _percentile_rank_tensor(t: torch.Tensor) -> torch.Tensor:
    """
    Compute percentile ranks in [0, 1] for elements of tensor `t`.
    Smallest element gets 0.0, largest element gets 1.0.
    """
    orig_shape = t.shape
    flat = t.reshape(-1)
    n = flat.numel()
    if n <= 1:
        return torch.ones_like(t)
    ranks = torch.argsort(torch.argsort(flat)).float()
    return (ranks / float(n - 1)).reshape(orig_shape)


def _aggregate_robust_rank_risk(
    store          : PruningScoreStore,
    lam            : float = 0.25,
    q              : float = 0.90,
    weight_tag     : Optional[str] = None,
    total_timesteps: int = 1000,
) -> Dict[str, torch.Tensor]:
    """
    Aggregate per-timestep scores using the Robust Fisher Score with Percentile-Rank Risk:
        S^robust_{l,ij} = (1 - λ) * E_{l,ij} + λ * R_{l,ij}

    where:
        r_{l,ij,t} = PercentileRank(d_{l,ij,t}) within pruning group at timestep t
        E_{l,ij}   = PercentileRank(∑_t π_t d_{l,ij,t})   [expected Fisher damage percentile]
        R_{l,ij}   = Quantile_q({r_{l,ij,t}}_{t=1}^T)      [high-timestep risk statistic]
    """
    aggregated: Dict[str, torch.Tensor] = {}

    for layer_name in store.layer_names:
        ts_scores = store._raw.get(layer_name, {})
        if not ts_scores:
            continue

        sorted_ts = sorted(ts_scores.keys())
        stacked = torch.stack(
            [ts_scores[t] for t in sorted_ts], dim=0
        ).float()  # (T, n_neurons) or (T, d_out, d_in)

        T_cnt = stacked.shape[0]
        if T_cnt == 0:
            continue

        # 1. Compute per-timestep percentile ranks r_{l,ij,t}
        stacked_2d = stacked.reshape(T_cnt, -1)
        num_elements = stacked_2d.shape[-1]
        if num_elements <= 1:
            r_stacked = torch.ones_like(stacked)
        else:
            ranks = torch.argsort(torch.argsort(stacked_2d, dim=-1), dim=-1).float()
            r_stacked = (ranks / float(num_elements - 1)).reshape(stacked.shape)

        # 2. Compute risk statistic R_{l,ij} = Quantile_q across timesteps
        if T_cnt == 1:
            R = r_stacked.squeeze(0)
        else:
            R = torch.quantile(r_stacked, q=q, dim=0)

        # 3. Compute expected damage and its percentile rank E_{l,ij}
        if weight_tag is not None:
            w_dict = _build_custom_weights(weight_tag, sorted_ts, total_timesteps)
            w_vec = torch.tensor(
                [w_dict.get(t, 1.0) for t in sorted_ts],
                device=stacked.device,
                dtype=stacked.dtype,
            )
            w_norm = w_vec / w_vec.sum().clamp(min=1e-8)
            w_bc = w_norm.view(-1, *([1] * (stacked.dim() - 1)))
            expected_damage = (stacked * w_bc).sum(dim=0)
        else:
            expected_damage = stacked.mean(dim=0)

        E = _percentile_rank_tensor(expected_damage)

        # 4. Robust combined score
        S_robust = (1.0 - lam) * E + lam * R
        aggregated[layer_name] = S_robust.clamp(min=0.0)

    logger.info(
        f"[RobustFisher] Aggregated {len(aggregated)} layers "
        f"(λ={lam}, q={q}, weight_tag={weight_tag})"
    )
    return aggregated


# ======================================================================== #
#  Aggregation (router)                                                      #
# ======================================================================== #

def _aggregate_store(
    store          : PruningScoreStore,
    strategy_cfg   : Dict,
    total_timesteps: int,
) -> Dict[str, torch.Tensor]:
    """Apply one aggregation strategy to a fresh score store copy."""
    method     = strategy_cfg["method"]
    extra      = strategy_cfg.get("kwargs", {})
    custom_tag = strategy_cfg.get("_custom")

    # ── Robust Fisher strategies get their own aggregator ─────────────── #
    if custom_tag == "robust_fisher":
        return _aggregate_robust_rank_risk(
            store,
            lam            = strategy_cfg.get("_robust_lambda", 0.25),
            q              = strategy_cfg.get("_robust_q",      0.90),
            weight_tag     = strategy_cfg.get("_robust_weight_tag", None),
            total_timesteps = total_timesteps,
        )

    # ── Mean-Variance strategies get their own aggregator ─────────────── #
    if custom_tag == "mean_var":
        return _aggregate_mean_variance(
            store,
            lam            = strategy_cfg.get("_mv_lambda", 1.0),
            mode           = strategy_cfg.get("_mv_mode",   "subtract"),
            weight_tag     = strategy_cfg.get("_mv_weight_tag", None),
            total_timesteps = total_timesteps,
        )

    # ── Non-linear aggregations get their own aggregator ──────────────── #
    if custom_tag in ("max_pooling", "softmax_weighted", "topk_mean_25"):
        return _aggregate_custom_non_linear(store, custom_tag)

    custom_weights: Optional[Dict[int, float]] = None
    if custom_tag is not None:
        custom_weights = _build_custom_weights(custom_tag, store.timesteps, total_timesteps)

    store.aggregate(
        method          = method,
        total_timesteps = total_timesteps,
        custom_weights  = custom_weights,
        **extra,
    )
    return store.all_aggregated()


# ======================================================================== #
#  Pruning application (mirrors KFACOBDDiffusionPruner.apply_pruning)        #
# ======================================================================== #

def _parse_layer_sparsity_arg(layer_sparsity_arg: Any) -> Dict[str, float]:
    """
    Parse layerwise / blockwise sparsity specifications.
    
    Supports:
    - Path to JSON file (e.g. --layer_sparsity ./layer_sparsities.json)
    - Inline JSON string (e.g. --layer_sparsity '{"layers.0": 0.2, "layers.1": 0.4}')
    - Key=Value pairs (e.g. --layer_sparsity 0=0.2 1=0.4 or up_proj=0.25)
    - Dict (if called programmatically)
    """
    if not layer_sparsity_arg:
        return {}

    def _convert_dict(data: Dict) -> Dict[str, float]:
        res: Dict[str, float] = {}
        for k, v in data.items():
            k_str = str(k).strip()
            if k_str.startswith("_"):
                continue
            try:
                res[k_str] = float(v)
            except (ValueError, TypeError):
                continue
        return res

    if isinstance(layer_sparsity_arg, dict):
        return _convert_dict(layer_sparsity_arg)

    if isinstance(layer_sparsity_arg, (list, tuple)):
        if len(layer_sparsity_arg) == 1:
            raw_str = str(layer_sparsity_arg[0]).strip()
        else:
            res_dict: Dict[str, float] = {}
            for item in layer_sparsity_arg:
                item_str = str(item).strip()
                if "=" in item_str:
                    k, v = item_str.split("=", 1)
                    if not k.strip().startswith("_"):
                        try:
                            res_dict[k.strip()] = float(v.strip())
                        except ValueError:
                            pass
                elif item_str.startswith("{") or os.path.isfile(item_str):
                    sub = _parse_layer_sparsity_arg(item_str)
                    res_dict.update(sub)
            if res_dict:
                return res_dict
            raw_str = " ".join(str(x) for x in layer_sparsity_arg).strip()
    else:
        raw_str = str(layer_sparsity_arg).strip()

    # Case 1: JSON file path
    if os.path.isfile(raw_str):
        try:
            with open(raw_str, "r") as f:
                data = json.load(f)
                return _convert_dict(data)
        except Exception as err:
            logger.error(f"Failed to read layer sparsity JSON file '{raw_str}': {err}")
            raise err

    # Case 2: Inline JSON string
    if raw_str.startswith("{") and raw_str.endswith("}"):
        try:
            data = json.loads(raw_str)
            return _convert_dict(data)
        except Exception as err:
            logger.error(f"Failed to parse inline JSON string for layer sparsity: {err}")
            raise err

    # Case 3: Space-separated key=value pairs
    res_dict = {}
    for token in raw_str.split():
        if "=" in token:
            k, v = token.split("=", 1)
            k_str = k.strip()
            if not k_str.startswith("_"):
                try:
                    res_dict[k_str] = float(v.strip())
                except ValueError:
                    pass

    if res_dict:
        return res_dict

    logger.warning(f"Could not parse --layer_sparsity argument: '{raw_str}'")
    return {}


def _resolve_layer_sparsity(
    name: str,
    block_prefix: str,
    layer_sparsity_map: Optional[Dict[str, float]],
    default_sparsity: float,
) -> float:
    """
    Resolve target sparsity for a layer or block prefix based on layer_sparsity_map.

    Priority order:
    1. Exact full layer name match (e.g. 'model.transformer.blocks.0.ffn.up_proj')
    2. Block container / prefix match (e.g. 'model.transformer.blocks.0' or 'blocks.0')
       Matches any layer whose full name starts with the block container key + '.' or contains '.key.'
    3. Block index match (e.g. key '0', 'block_0', 'layers.0', 'blocks.0')
    4. Submodule / pattern match (e.g. 'up_proj', 'q_proj', 'ffn')
    5. Fallback default_sparsity
    """
    if not layer_sparsity_map:
        return default_sparsity

    # 1. Exact full layer name match
    if name in layer_sparsity_map:
        return float(layer_sparsity_map[name])

    # 2. Block prefix / container match (e.g., 'model.transformer.blocks.0', 'model.layers.0')
    if block_prefix in layer_sparsity_map:
        return float(layer_sparsity_map[block_prefix])

    # Check if any key in layer_sparsity_map is a parent block container prefix of `name`
    # e.g., key 'model.transformer.blocks.0' matches 'model.transformer.blocks.0.attn.q_proj' or 'model.transformer.blocks.0.attn_out'
    for k, v in layer_sparsity_map.items():
        if name.startswith(k + ".") or f".{k}." in f".{name}":
            # Match if key contains a dot (e.g. 'model.transformer.blocks.0' or 'blocks.0')
            if "." in k or k.isdigit() or k.startswith("block") or k.startswith("layer"):
                return float(v)

    # 3. Numeric Block Index matching (e.g. extract '0' from 'model.transformer.blocks.0.attn_out')
    match = re.search(r'(?:layers|blocks|layer|block)\.?(\d+)', name, re.IGNORECASE) or re.search(r'\.(\d+)\.', name)
    if match:
        idx_str = match.group(1)
        for candidate in (
            idx_str,
            f"block_{idx_str}",
            f"layer_{idx_str}",
            f"blocks.{idx_str}",
            f"layers.{idx_str}",
            f"block.{idx_str}",
            f"layer.{idx_str}",
            f"blocks_{idx_str}",
            f"layers_{idx_str}",
        ):
            if candidate in layer_sparsity_map:
                return float(layer_sparsity_map[candidate])

    # 4. Pattern / Substring match in layer name
    for k, v in layer_sparsity_map.items():
        if k in name or k in block_prefix:
            return float(v)

    # 5. Default fallback
    return default_sparsity


def _apply_coupled_structured_pruning(
    model          : nn.Module,
    scores         : Dict[str, torch.Tensor],
    prunable_layers: List[Tuple[str, nn.Module]],
    target_sparsity: float,
    coupling_mode  : str = "geometric",
    layer_sparsity_map: Optional[Dict[str, float]] = None,
    attn_coupling_mode: str = "head",
) -> Dict[str, float]:
    """
    Apply coupled row/column structured pruning — same logic as
    KFACOBDDiffusionPruner.apply_pruning for the structured case.
    Supports arithmetic, geometric (default), harmonic, and sum coupling for MLP,
    and 'head', 'channel', or 'none' for Attention.
    Weights are zeroed in-place.

    Returns a dict mapping layer_name -> resolved_target_sparsity.
    """
    resolved_sparsities: Dict[str, float] = {}

    # Group by transformer block prefix
    blocks: Dict[str, List] = defaultdict(list)
    for name, module in prunable_layers:
        prefix = _get_block_prefix(name)
        blocks[prefix].append((name, module))

    processed: set = set()

    for prefix, block_layers in blocks.items():
        # ── 1. MLP Channels Coupling ───────────────────────────────────── #
        up_layers   = [(n, m) for n, m in block_layers if _is_up_proj_layer(n)]
        down_layers = [(n, m) for n, m in block_layers if _is_down_proj_layer(n)]

        if up_layers and down_layers:
            all_up   = [scores.get(n) for n, _ in up_layers   if scores.get(n) is not None]
            all_down = [scores.get(n) for n, _ in down_layers if scores.get(n) is not None]

            if all_up and all_down:
                u_1d = [s.mean(dim=1) if s.dim() == 2 else s for s in all_up]
                d_1d = [s.mean(dim=0) if s.dim() == 2 else s for s in all_down]

                if coupling_mode == "sum":
                    # Canonical OBD: exact un-normalized sum of damages across gate, up, and down projections
                    coupled = torch.stack(u_1d).sum(dim=0) + torch.stack(d_1d).sum(dim=0)
                else:
                    avg_up   = torch.stack(u_1d).mean(dim=0)
                    avg_down = torch.stack(d_1d).mean(dim=0)

                    if avg_up.shape == avg_down.shape:
                        if coupling_mode == "geometric":
                            # Geometric mean: sqrt(avg_up * avg_down)
                            coupled = torch.sqrt(torch.clamp(avg_up * avg_down, min=1e-12))
                        elif coupling_mode == "harmonic":
                            # Harmonic mean: 2 * avg_up * avg_down / (avg_up + avg_down + 1e-12)
                            coupled = (2.0 * avg_up * avg_down) / (avg_up + avg_down + 1e-12)
                        else:
                            # Arithmetic mean: 0.5 * (avg_up + avg_down)
                            coupled = 0.5 * (avg_up + avg_down)

                if 'coupled' in locals() and coupled is not None:
                    # Resolve target sparsity for this coupled block
                    first_up_name = up_layers[0][0]
                    block_sp = _resolve_layer_sparsity(
                        first_up_name, prefix, layer_sparsity_map, target_sparsity
                    )

                    d_ff       = coupled.numel()
                    k          = max(1, int(math.ceil(d_ff * block_sp)))
                    keep_count = max(1, d_ff - k)
                    top_idx    = torch.topk(coupled, k=keep_count, largest=True).indices
                    mask_1d    = torch.zeros(d_ff, dtype=torch.bool, device=coupled.device)
                    mask_1d[top_idx] = True  # True = keep

                    for u_name, u_module in up_layers:
                        _zero_rows(u_module, mask_1d)
                        processed.add(u_name)
                        resolved_sparsities[u_name] = block_sp
                    for d_name, d_module in down_layers:
                        _zero_cols(d_module, mask_1d)
                        processed.add(d_name)
                        resolved_sparsities[d_name] = block_sp

        # ── 2. Attention Coupling (Head vs Channel vs None) ────────────── #
        if attn_coupling_mode in ("head", "channel"):
            q_layers = [(n, m) for n, m in block_layers if _is_q_proj_layer(n)]
            k_layers = [(n, m) for n, m in block_layers if _is_k_proj_layer(n)]
            v_layers = [(n, m) for n, m in block_layers if _is_v_proj_layer(n)]
            o_layers = [(n, m) for n, m in block_layers if _is_attn_out_layer(n)]

            if q_layers and o_layers:
                q_name, q_module = q_layers[0]
                o_name, o_module = o_layers[0]
                q_score = scores.get(q_name)
                o_score = scores.get(o_name)

                if q_score is not None and o_score is not None:
                    q_score_1d = q_score.mean(dim=1) if q_score.dim() == 2 else q_score
                    o_score_1d = o_score.mean(dim=0) if o_score.dim() == 2 else o_score
                    d_model = q_score_1d.numel()

                    if attn_coupling_mode == "head":
                        # Head-wise coupled pruning
                        cfg = getattr(model, "config", None)
                        n_heads = getattr(cfg, "n_heads", getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 32)))
                        n_kv_heads = getattr(cfg, "n_kv_heads", getattr(cfg, "num_key_value_heads", n_heads))
                        if n_kv_heads is None:
                            n_kv_heads = n_heads

                        head_dim = d_model // n_heads
                        g = max(1, n_heads // n_kv_heads)

                        head_damages = torch.zeros(n_heads, device=q_score.device, dtype=q_score.dtype)

                        k_score_1d = None
                        if k_layers and scores.get(k_layers[0][0]) is not None:
                            ks = scores.get(k_layers[0][0])
                            k_score_1d = ks.mean(dim=1) if ks.dim() == 2 else ks

                        v_score_1d = None
                        if v_layers and scores.get(v_layers[0][0]) is not None:
                            vs = scores.get(v_layers[0][0])
                            v_score_1d = vs.mean(dim=1) if vs.dim() == 2 else vs

                        for h_idx in range(n_heads):
                            c_start = h_idx * head_dim
                            c_end = (h_idx + 1) * head_dim

                            dq = q_score_1d[c_start:c_end].sum()
                            do = o_score_1d[c_start:c_end].sum()

                            h_kv = h_idx // g
                            kv_start = h_kv * head_dim
                            kv_end = (h_kv + 1) * head_dim

                            dk = k_score_1d[kv_start:kv_end].sum() / float(g) if k_score_1d is not None else 0.0
                            dv = v_score_1d[kv_start:kv_end].sum() / float(g) if v_score_1d is not None else 0.0

                            head_damages[h_idx] = dq + dk + dv + do

                        block_sp = _resolve_layer_sparsity(
                            q_name, prefix, layer_sparsity_map, target_sparsity
                        )
                        k_prune = max(1, int(math.ceil(n_heads * block_sp)))
                        keep_count = max(1, n_heads - k_prune)
                        top_head_idx = torch.topk(head_damages, k=keep_count, largest=True).indices

                        head_keep_mask = torch.zeros(n_heads, dtype=torch.bool, device=q_score.device)
                        head_keep_mask[top_head_idx] = True

                        q_o_mask_1d = head_keep_mask.repeat_interleave(head_dim)

                        kv_head_keep_mask = torch.zeros(n_kv_heads, dtype=torch.bool, device=q_score.device)
                        for h_kv in range(n_kv_heads):
                            kv_head_keep_mask[h_kv] = head_keep_mask[h_kv * g : (h_kv + 1) * g].any()
                        kv_mask_1d = kv_head_keep_mask.repeat_interleave(head_dim)

                        for q_n, q_m in q_layers:
                            _zero_rows(q_m, q_o_mask_1d)
                            processed.add(q_n)
                            resolved_sparsities[q_n] = block_sp

                        for k_n, k_m in k_layers:
                            _zero_rows(k_m, kv_mask_1d)
                            processed.add(k_n)
                            resolved_sparsities[k_n] = block_sp

                        for v_n, v_m in v_layers:
                            _zero_rows(v_m, kv_mask_1d)
                            processed.add(v_n)
                            resolved_sparsities[v_n] = block_sp

                        for o_n, o_m in o_layers:
                            _zero_cols(o_m, q_o_mask_1d)
                            processed.add(o_n)
                            resolved_sparsities[o_n] = block_sp

                    elif attn_coupling_mode == "channel":
                        # Channel-wise coupled pruning across Q, K, V output rows and O input columns
                        k_score_1d = scores.get(k_layers[0][0]) if k_layers and scores.get(k_layers[0][0]) is not None else None
                        if k_score_1d is not None:
                            k_score_1d = k_score_1d.mean(dim=1) if k_score_1d.dim() == 2 else k_score_1d

                        v_score_1d = scores.get(v_layers[0][0]) if v_layers and scores.get(v_layers[0][0]) is not None else None
                        if v_score_1d is not None:
                            v_score_1d = v_score_1d.mean(dim=1) if v_score_1d.dim() == 2 else v_score_1d

                        channel_damages = q_score_1d + o_score_1d
                        if k_score_1d is not None and k_score_1d.shape == q_score_1d.shape:
                            channel_damages += k_score_1d
                        if v_score_1d is not None and v_score_1d.shape == q_score_1d.shape:
                            channel_damages += v_score_1d

                        block_sp = _resolve_layer_sparsity(
                            q_name, prefix, layer_sparsity_map, target_sparsity
                        )
                        k_prune = max(1, int(math.ceil(d_model * block_sp)))
                        keep_count = max(1, d_model - k_prune)
                        top_idx = torch.topk(channel_damages, k=keep_count, largest=True).indices

                        mask_1d = torch.zeros(d_model, dtype=torch.bool, device=q_score.device)
                        mask_1d[top_idx] = True

                        for q_n, q_m in q_layers:
                            _zero_rows(q_m, mask_1d)
                            processed.add(q_n)
                            resolved_sparsities[q_n] = block_sp
                        for k_n, k_m in k_layers:
                            _zero_rows(k_m, mask_1d[:k_m.weight.shape[0]])
                            processed.add(k_n)
                            resolved_sparsities[k_n] = block_sp
                        for v_n, v_m in v_layers:
                            _zero_rows(v_m, mask_1d[:v_m.weight.shape[0]])
                            processed.add(v_n)
                            resolved_sparsities[v_n] = block_sp
                        for o_n, o_m in o_layers:
                            _zero_cols(o_m, mask_1d)
                            processed.add(o_n)
                            resolved_sparsities[o_n] = block_sp

    # Fallback: attention and unpaired layers → row pruning
    for name, module in prunable_layers:
        if name in processed:
            continue
        agg = scores.get(name)
        if agg is None:
            continue
        score_1d   = agg.mean(dim=1) if agg.dim() == 2 else agg
        d_num      = score_1d.numel()

        layer_sp   = _resolve_layer_sparsity(
            name, _get_block_prefix(name), layer_sparsity_map, target_sparsity
        )
        k          = max(1, int(math.ceil(d_num * layer_sp)))
        keep_count = max(1, d_num - k)
        top_idx    = torch.topk(score_1d, k=keep_count, largest=True).indices
        mask_1d    = torch.zeros(d_num, dtype=torch.bool, device=score_1d.device)
        mask_1d[top_idx] = True
        _zero_rows(module, mask_1d)
        resolved_sparsities[name] = layer_sp

    return resolved_sparsities


def _zero_rows(module: nn.Module, keep_mask: torch.Tensor) -> None:
    """Zero out rows (output neurons) where keep_mask is False."""
    with torch.no_grad():
        prune = ~keep_mask.to(device=module.weight.device)
        module.weight.data[prune] = 0.0
        if module.bias is not None:
            module.bias.data[prune] = 0.0


def _zero_cols(module: nn.Module, keep_mask: torch.Tensor) -> None:
    """Zero out columns (input neurons) where keep_mask is False."""
    with torch.no_grad():
        prune = ~keep_mask.to(device=module.weight.device)
        module.weight.data[:, prune] = 0.0


# ======================================================================== #
#  Global sparsity pruning                                                   #
# ======================================================================== #

def _apply_global_sparsity_pruning(
    model          : nn.Module,
    scores         : Dict[str, torch.Tensor],
    prunable_layers: List[Tuple[str, nn.Module]],
    global_sparsity: float,
    coupling_mode  : str = "geometric",
    attn_coupling_mode: str = "head",
) -> Dict[str, float]:
    """
    Apply coupled structured pruning using a **single global score threshold**.

    Key design: the threshold is computed from the EFFECTIVE score of each
    pruning decision — the coupled MLP score (geometric mean of up/down),
    per-head aggregated attention score, or individual layer score for unpaired
    layers. Pooling these effective scores (not raw per-layer individual scores)
    ensures the threshold and the keep-mask live in the same numerical space,
    avoiding the bug where near-zero attention scores drag the threshold to ~0
    while positive MLP coupled scores all pass unchecked.

    Two-pass algorithm
    ──────────────────
    Pass 1: Walk every block, compute the effective score vector for each
            pruning group (coupled MLP / attention head / individual), and
            record (group_key → effective_score_1d).  Build a flat pool.
    Pass 2: kthvalue → global threshold.  Re-walk the groups, apply threshold
            to effective scores → keep-masks → zero weights.

    Returns a dict mapping layer_name → actual fraction of units pruned.
    """
    resolved_sparsities: Dict[str, float] = {}

    # ── Build 1-D score vectors for every layer ───────────────────────── #
    layer_scores_1d: Dict[str, torch.Tensor] = {}
    for name, _ in prunable_layers:
        agg = scores.get(name)
        if agg is None:
            continue
        is_col = _is_down_proj_layer(name) or _is_attn_out_layer(name)
        score_1d = agg.mean(dim=0).float() if (agg.dim() == 2 and is_col) \
               else agg.mean(dim=1).float() if agg.dim() == 2 \
               else agg.float()
        layer_scores_1d[name] = score_1d

    if not layer_scores_1d:
        logger.warning("[GlobalSparsity] No scores available — skipping pruning.")
        return resolved_sparsities

    # ── Model config (needed for attention head coupling) ─────────────── #
    cfg        = getattr(model, "config", None)
    n_heads    = getattr(cfg, "n_heads", getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 32)))
    n_kv_heads = getattr(cfg, "n_kv_heads", getattr(cfg, "num_key_value_heads", n_heads)) or n_heads
    g          = max(1, n_heads // n_kv_heads)

    # ── Build block groups (same logic as coupled pruning) ────────────── #
    blocks: Dict[str, List] = defaultdict(list)
    for name, module in prunable_layers:
        blocks[_get_block_prefix(name)].append((name, module))

    # ─────────────────────────────────────────────────────────────────── #
    #  PASS 1: Collect effective scores per pruning group                  #
    # ─────────────────────────────────────────────────────────────────── #
    # Each entry: (group_key, effective_score_1d, group_type)
    # group_type in {"mlp", "head", "channel", "individual"}
    group_records: List[Dict] = []
    accounted: set = set()

    for prefix, block_layers in blocks.items():
        up_layers   = [(n, m) for n, m in block_layers if _is_up_proj_layer(n)]
        down_layers = [(n, m) for n, m in block_layers if _is_down_proj_layer(n)]

        # ── MLP group ────────────────────────────────────────────────── #
        if up_layers and down_layers:
            all_up   = [layer_scores_1d[n] for n, _ in up_layers   if n in layer_scores_1d]
            all_down = [layer_scores_1d[n] for n, _ in down_layers if n in layer_scores_1d]

            if all_up and all_down:
                if coupling_mode == "sum":
                    eff = torch.stack(all_up).sum(dim=0) + torch.stack(all_down).sum(dim=0)
                else:
                    avg_up   = torch.stack(all_up).mean(dim=0)
                    avg_down = torch.stack(all_down).mean(dim=0)
                    if avg_up.shape == avg_down.shape:
                        if coupling_mode == "geometric":
                            eff = torch.sqrt(torch.clamp(avg_up * avg_down, min=1e-12))
                        elif coupling_mode == "harmonic":
                            eff = (2.0 * avg_up * avg_down) / (avg_up + avg_down + 1e-12)
                        else:
                            eff = 0.5 * (avg_up + avg_down)
                    else:
                        eff = torch.stack(all_up).mean(dim=0)

                group_records.append({
                    "type"       : "mlp",
                    "prefix"     : prefix,
                    "eff_score"  : eff,
                    "up_layers"  : up_layers,
                    "down_layers": down_layers,
                })
                for n, _ in up_layers + down_layers:
                    accounted.add(n)

        # ── Attention group ───────────────────────────────────────────── #
        if attn_coupling_mode in ("head", "channel"):
            q_layers = [(n, m) for n, m in block_layers if _is_q_proj_layer(n)]
            k_layers = [(n, m) for n, m in block_layers if _is_k_proj_layer(n)]
            v_layers = [(n, m) for n, m in block_layers if _is_v_proj_layer(n)]
            o_layers = [(n, m) for n, m in block_layers if _is_attn_out_layer(n)]

            if q_layers and o_layers:
                q_n = q_layers[0][0]
                o_n = o_layers[0][0]
                q_s = layer_scores_1d.get(q_n)
                o_s = layer_scores_1d.get(o_n)

                if q_s is not None and o_s is not None:
                    d_model  = q_s.numel()
                    head_dim = d_model // n_heads

                    if attn_coupling_mode == "head":
                        k_s = layer_scores_1d.get(k_layers[0][0]) if k_layers else None
                        v_s = layer_scores_1d.get(v_layers[0][0]) if v_layers else None

                        head_eff = torch.zeros(n_heads, device=q_s.device, dtype=q_s.dtype)
                        for h in range(n_heads):
                            c_s, c_e   = h * head_dim, (h + 1) * head_dim
                            h_kv       = h // g
                            kv_s, kv_e = h_kv * head_dim, (h_kv + 1) * head_dim
                            head_eff[h] = (
                                q_s[c_s:c_e].mean() + o_s[c_s:c_e].mean()
                                + (k_s[kv_s:kv_e].mean() / g if k_s is not None else 0.0)
                                + (v_s[kv_s:kv_e].mean() / g if v_s is not None else 0.0)
                            )

                        group_records.append({
                            "type"    : "head",
                            "prefix"  : prefix,
                            "eff_score": head_eff,
                            "head_dim": head_dim,
                            "q_layers": q_layers,
                            "k_layers": k_layers,
                            "v_layers": v_layers,
                            "o_layers": o_layers,
                        })

                    else:  # channel
                        k_s_c = layer_scores_1d.get(k_layers[0][0]) if k_layers else None
                        v_s_c = layer_scores_1d.get(v_layers[0][0]) if v_layers else None
                        ch_eff = q_s + o_s
                        if k_s_c is not None and k_s_c.shape == q_s.shape:
                            ch_eff = ch_eff + k_s_c
                        if v_s_c is not None and v_s_c.shape == q_s.shape:
                            ch_eff = ch_eff + v_s_c

                        group_records.append({
                            "type"    : "channel",
                            "prefix"  : prefix,
                            "eff_score": ch_eff,
                            "q_layers": q_layers,
                            "k_layers": k_layers,
                            "v_layers": v_layers,
                            "o_layers": o_layers,
                        })

                    for n, _ in q_layers + k_layers + v_layers + o_layers:
                        accounted.add(n)

    # ── Remaining / unpaired layers ──────────────────────────────────── #
    for name, module in prunable_layers:
        if name in accounted or name not in layer_scores_1d:
            continue
        group_records.append({
            "type"     : "individual",
            "name"     : name,
            "module"   : module,
            "eff_score": layer_scores_1d[name],
        })

    # ─────────────────────────────────────────────────────────────────── #
    #  Global threshold from effective-score pool                          #
    # ─────────────────────────────────────────────────────────────────── #
    all_eff_flat = torch.cat([rec["eff_score"].reshape(-1) for rec in group_records])
    total_units  = all_eff_flat.numel()
    n_prune      = max(0, int(math.floor(total_units * global_sparsity)))

    if n_prune == 0:
        logger.info("[GlobalSparsity] 0 units selected for pruning — nothing to do.")
        return resolved_sparsities

    threshold = torch.kthvalue(all_eff_flat, n_prune).values.item()
    logger.info(
        f"[GlobalSparsity] target={global_sparsity:.1%}  "
        f"total_effective_units={total_units}  n_prune={n_prune}  "
        f"global_threshold={threshold:.6g}"
    )

    # ─────────────────────────────────────────────────────────────────── #
    #  PASS 2: Apply threshold to effective scores → zero weights          #
    # ─────────────────────────────────────────────────────────────────── #
    total_kept = 0

    for rec in group_records:
        eff  = rec["eff_score"]
        mask = (eff > threshold)          # keep-mask on effective score
        total_kept += mask.float().sum().item()
        gtype = rec["type"]

        if gtype == "mlp":
            actual_sp = 1.0 - mask.float().mean().item()
            for u_name, u_module in rec["up_layers"]:
                _zero_rows(u_module, mask)
                resolved_sparsities[u_name] = actual_sp
            for d_name, d_module in rec["down_layers"]:
                _zero_cols(d_module, mask)
                resolved_sparsities[d_name] = actual_sp

        elif gtype == "head":
            hd       = rec["head_dim"]
            h_keep   = mask               # (n_heads,) bool
            actual_sp = 1.0 - h_keep.float().mean().item()

            q_o_mask = h_keep.repeat_interleave(hd)
            kv_keep  = torch.zeros(n_kv_heads, dtype=torch.bool, device=eff.device)
            for h_kv in range(n_kv_heads):
                kv_keep[h_kv] = h_keep[h_kv * g : (h_kv + 1) * g].any()
            kv_mask = kv_keep.repeat_interleave(hd)

            for q_n, q_m in rec["q_layers"]:
                _zero_rows(q_m, q_o_mask)
                resolved_sparsities[q_n] = actual_sp
            for k_n, k_m in rec["k_layers"]:
                _zero_rows(k_m, kv_mask)
                resolved_sparsities[k_n] = actual_sp
            for v_n, v_m in rec["v_layers"]:
                _zero_rows(v_m, kv_mask)
                resolved_sparsities[v_n] = actual_sp
            for o_n, o_m in rec["o_layers"]:
                _zero_cols(o_m, q_o_mask)
                resolved_sparsities[o_n] = actual_sp

        elif gtype == "channel":
            actual_sp = 1.0 - mask.float().mean().item()
            for q_n, q_m in rec["q_layers"]:
                _zero_rows(q_m, mask)
                resolved_sparsities[q_n] = actual_sp
            for k_n, k_m in rec["k_layers"]:
                _zero_rows(k_m, mask[:k_m.weight.shape[0]])
                resolved_sparsities[k_n] = actual_sp
            for v_n, v_m in rec["v_layers"]:
                _zero_rows(v_m, mask[:v_m.weight.shape[0]])
                resolved_sparsities[v_n] = actual_sp
            for o_n, o_m in rec["o_layers"]:
                _zero_cols(o_m, mask)
                resolved_sparsities[o_n] = actual_sp

        else:  # individual
            actual_sp = 1.0 - mask.float().mean().item()
            _zero_rows(rec["module"], mask)
            resolved_sparsities[rec["name"]] = actual_sp

    logger.info(
        f"[GlobalSparsity] done — kept {total_kept:.0f}/{total_units} effective units "
        f"({total_kept / total_units:.1%} kept, {1 - total_kept / total_units:.1%} pruned)"
    )
    return resolved_sparsities



# ======================================================================== #
#  Weight snapshot & restore                                                 #
# ======================================================================== #

def _snapshot_weights(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Deep-copy every parameter to CPU for later restore."""
    return {
        name: param.data.detach().cpu().clone()
        for name, param in model.named_parameters()
    }


def _restore_weights(model: nn.Module, snapshot: Dict[str, torch.Tensor]) -> None:
    """Restore weights from snapshot (CPU → device in-place)."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in snapshot:
                param.data.copy_(snapshot[name].to(param.device))


# ======================================================================== #
#  Shared helpers                                                             #
# ======================================================================== #

def _get_prunable_layers(
    model: nn.Module,
    layers_to_prune: Optional[List[str]] = None,
    layers_to_skip: Optional[List[str]] = None,
) -> List[Tuple[str, nn.Module]]:
    """Same filter logic as BasePruner._get_prunable_layers."""
    prunable = []
    for name, module in model.named_modules():
        if not isinstance(module, (nn.Linear, nn.Conv2d)):
            continue
        if "lm_head" in name or "embed" in name:
            continue
        if hasattr(module, "out_features") and module.out_features > 16384:
            continue
        if hasattr(module, "in_features") and module.in_features > 16384:
            continue
        if layers_to_skip and any(skip in name for skip in layers_to_skip):
            continue
        if layers_to_prune and not any(target in name for target in layers_to_prune):
            continue
        prunable.append((name, module))
    return prunable


def _measure_sparsity(model: nn.Module) -> float:
    total = zero = 0
    for _, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            w      = module.weight.data
            total += w.numel()
            zero  += (w == 0).sum().item()
    return zero / total if total > 0 else 0.0


def _measure_layer_sparsity(model: nn.Module) -> Dict[str, float]:
    """Measure per-layer sparsity for all linear/conv2d modules."""
    layer_sparsity = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            w = module.weight.data
            total = w.numel()
            zero = (w == 0).sum().item()
            if total > 0:
                layer_sparsity[name] = zero / total
    return layer_sparsity



def _clone_raw_store(store: PruningScoreStore) -> PruningScoreStore:
    """
    Return a new PruningScoreStore with the same raw scores but empty _aggregated,
    so each strategy can call aggregate() independently.
    """
    new = PruningScoreStore()
    new._raw        = defaultdict(dict, {
        ln: dict(ts_dict) for ln, ts_dict in store._raw.items()
    })
    new._timesteps  = list(store._timesteps)
    new._layer_order = list(store._layer_order)
    return new


def _json_default(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    return str(obj)


# ======================================================================== #
#  Summary & plotting                                                         #
# ======================================================================== #

def _print_summary(results: Dict, eval_datasets: List[str]) -> None:
    col_w   = 22
    ds_cols = [f"perplexity_{ds}" for ds in eval_datasets]
    header  = f"{'Strategy':<{col_w}}" + "".join(f"{d:>16}" for d in ds_cols) + f"{'Sparsity':>12}"
    logger.info("")
    logger.info("=" * 70)
    logger.info("  RESULTS SUMMARY")
    logger.info("=" * 70)
    logger.info(header)
    logger.info("-" * len(header))

    for name, res in results.items():
        row = f"{name:<{col_w}}"
        for ds in eval_datasets:
            val = res.get(f"perplexity_{ds}", float("nan"))
            row += f"{val:>16.4f}"
        sp = res.get("actual_sparsity_global", res.get("sparsity_global", float("nan")))
        row += f"{sp:>11.2%}"
        logger.info(row)
    logger.info("=" * 70)


def _plot_comparison(
    results       : Dict,
    eval_datasets : List[str],
    output_dir    : str,
) -> None:
    if not _HAS_MATPLOTLIB:
        logger.warning("  matplotlib not available – skipping plot.")
        return

    strategy_names = [n for n in results if n != "baseline"]
    n_strats = len(strategy_names)
    n_ds     = len(eval_datasets)
    if n_strats == 0:
        return

    x       = np.arange(n_strats)
    bar_w   = 0.8 / max(n_ds, 1)
    offsets = np.linspace(-0.4 + bar_w / 2, 0.4 - bar_w / 2, n_ds) if n_ds > 1 else [0.0]

    fig, ax = plt.subplots(figsize=(max(10, n_strats * 1.5), 6))
    colors  = plt.cm.tab10.colors

    for i, (ds, offset) in enumerate(zip(eval_datasets, offsets)):
        ppls = [results[n].get(f"perplexity_{ds}", float("nan")) for n in strategy_names]
        bars = ax.bar(x + offset, ppls, bar_w * 0.9,
                      label=f"PPL {ds}", color=colors[i % len(colors)], alpha=0.85)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)

    # Baseline dashed reference lines
    for i, ds in enumerate(eval_datasets):
        if "baseline" in results:
            bl = results["baseline"].get(f"perplexity_{ds}")
            if bl is not None and not math.isnan(bl):
                ax.axhline(
                    bl, color=colors[i % len(colors)],
                    linestyle="--", linewidth=1.2, alpha=0.7,
                    label=f"Baseline {ds} ({bl:.1f})",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(strategy_names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Perplexity ↓", fontsize=11)
    ax.set_title("Kronecker-OBD Aggregation Strategy Comparison", fontsize=13)
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    plot_path = os.path.join(output_dir, "strategy_comparison.png")
    fig.savefig(plot_path, dpi=150)
    logger.info(f"  Plot saved to: {plot_path}")
    plt.close(fig)


# ======================================================================== #
#  Model Checkpoint & Parameter Saving                                      #
# ======================================================================== #

def save_model(
    model: nn.Module,
    output_dir: str,
    tokenizer: Optional[Any] = None,
    save: bool = True,
) -> None:
    """
    Physically shrink and save the structured-pruned model checkpoint, config,
    and tokenizer to output_dir.

    Args:
        model: PyTorch / HuggingFace model with zeroed structured pruned weights.
        output_dir: Output directory to save the physically shrunk model.
        tokenizer: Optional tokenizer to save.
        save: If False, skips saving.
    """
    if not save:
        return

    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"  Saving and physically shrinking model to '{output_dir}' ...")

    # 1. Save standard model files (config, code, tokenizer, etc.) via HuggingFace
    if hasattr(model, "save_pretrained") and callable(model.save_pretrained):
        try:
            model.save_pretrained(output_dir, safe_serialization=True)
        except TypeError:
            model.save_pretrained(output_dir)

    tok = tokenizer if tokenizer is not None else getattr(model, "tokenizer", None)
    if tok is not None and hasattr(tok, "save_pretrained") and callable(tok.save_pretrained):
        tok.save_pretrained(output_dir)

    # 2. Physically shrink weights by removing pruned (zeroed) intermediate channels
    state_dict = model.state_dict()
    surviving_indices_per_layer: Dict[int, torch.Tensor] = {}

    # Identify surviving channels per layer
    for key, tensor in state_dict.items():
        parts = key.split(".")
        layer_idx = None
        proj_name = None

        if "blocks" in parts:
            b_idx = parts.index("blocks")
            if len(parts) > b_idx + 2 and parts[b_idx + 1].isdigit():
                layer_idx = int(parts[b_idx + 1])
                proj_name = parts[b_idx + 2]
        elif "layers" in parts:
            l_idx = parts.index("layers")
            if len(parts) > l_idx + 3 and parts[l_idx + 1].isdigit() and parts[l_idx + 2] == "mlp":
                layer_idx = int(parts[l_idx + 1])
                proj_name = parts[l_idx + 3]

        if layer_idx is not None and proj_name is not None:
            if proj_name in ("ff_proj", "up_proj", "gate_proj"):
                mag = tensor.abs().sum(dim=1)
                mask = (mag > 0)
                if layer_idx not in surviving_indices_per_layer:
                    surviving_indices_per_layer[layer_idx] = mask
                else:
                    surviving_indices_per_layer[layer_idx] = surviving_indices_per_layer[layer_idx] | mask
            elif proj_name in ("ff_out", "down_proj"):
                mag = tensor.abs().sum(dim=0)
                mask = (mag > 0)
                if layer_idx not in surviving_indices_per_layer:
                    surviving_indices_per_layer[layer_idx] = mask
                else:
                    surviving_indices_per_layer[layer_idx] = surviving_indices_per_layer[layer_idx] | mask

    # 3. Slice state dict and determine new intermediate size
    new_state_dict: Dict[str, torch.Tensor] = {}
    new_intermediate_size = None

    for layer_idx, mask in surviving_indices_per_layer.items():
        surv = torch.where(mask)[0]
        if new_intermediate_size is None:
            new_intermediate_size = len(surv)
        logger.info(f"    Layer {layer_idx} surviving intermediate size: {len(surv)}")

    for key, tensor in state_dict.items():
        parts = key.split(".")
        layer_idx = None
        proj_name = None

        if "blocks" in parts:
            b_idx = parts.index("blocks")
            if len(parts) > b_idx + 2 and parts[b_idx + 1].isdigit():
                layer_idx = int(parts[b_idx + 1])
                proj_name = parts[b_idx + 2]
        elif "layers" in parts:
            l_idx = parts.index("layers")
            if len(parts) > l_idx + 3 and parts[l_idx + 1].isdigit() and parts[l_idx + 2] == "mlp":
                layer_idx = int(parts[l_idx + 1])
                proj_name = parts[l_idx + 3]

        if layer_idx is not None and layer_idx in surviving_indices_per_layer:
            surv_idx = torch.where(surviving_indices_per_layer[layer_idx])[0].to(tensor.device)
            if proj_name in ("ff_proj", "up_proj", "gate_proj"):
                if key.endswith(".weight") or tensor.dim() == 2:
                    tensor = tensor[surv_idx, :]
                elif key.endswith(".bias") or tensor.dim() == 1:
                    tensor = tensor[surv_idx]
            elif proj_name in ("ff_out", "down_proj"):
                if key.endswith(".weight") or tensor.dim() == 2:
                    tensor = tensor[:, surv_idx]

        new_state_dict[key] = tensor.contiguous()

    # 4. Update config.json with shrunk intermediate size
    config_file = os.path.join(output_dir, "config.json")
    if new_intermediate_size is not None and os.path.exists(config_file):
        try:
            with open(config_file, "r") as f:
                cfg = json.load(f)
            if "mlp_hidden_size" in cfg or "blocks" in str(state_dict.keys()):
                cfg["mlp_hidden_size"] = new_intermediate_size
            if "intermediate_size" in cfg:
                cfg["intermediate_size"] = new_intermediate_size
            # Also store per-layer hidden sizes for heterogeneous global pruning
            layer_sizes = {str(l_idx): len(torch.where(m)[0]) for l_idx, m in surviving_indices_per_layer.items()}
            if layer_sizes:
                cfg["mlp_hidden_sizes"] = layer_sizes
            with open(config_file, "w") as f:
                json.dump(cfg, f, indent=2)
            logger.info(f"    Updated config mlp_hidden_size to {new_intermediate_size} (and saved mlp_hidden_sizes for {len(layer_sizes)} layers)")
        except Exception as exc:
            logger.warning(f"    Could not update config.json: {exc}")

    # 5. Clean up old safetensor shards and any bin files, then save physically shrunk safetensors
    for fname in os.listdir(output_dir):
        if (fname.startswith("model-") and fname.endswith(".safetensors")) or fname in (
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        ):
            try:
                os.remove(os.path.join(output_dir, fname))
            except OSError:
                pass

    safetensors_path = os.path.join(output_dir, "model.safetensors")
    save_file(new_state_dict, safetensors_path, metadata={"format": "pt"})
    logger.info(f"    Physically shrunk model.safetensors saved to {output_dir}")
    logger.info(f"  Physically shrunk model successfully saved to '{output_dir}'.")


# Alias for backward compatibility
save_model_with_params = save_model



# ======================================================================== #
#  CLI                                                                       #
# ======================================================================== #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare pruning aggregation strategies on LLaDA "
                    "using pre-computed KFAC stores.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model",      required=True,
                   help="HF model id or local path (e.g. ./llada_pruned_2048_64timesteps).")
    p.add_argument("--kfac_store", required=True,
                   help="Path to .pt file with raw KFAC activations/gradients.")
    p.add_argument("--scores_pkl", default=None,
                   help="Optional path to pre-computed PruningScoreStore .pkl  "
                        "(if provided, raw score computation is skipped).")
    p.add_argument("--sparsity",        type=float, default=0.3,
                   help="Default per-layer target pruning ratio (fraction of neurons to prune per layer).")
    p.add_argument("--global_sparsity",  type=float, default=None,
                   help="When set, compute scores across ALL layers jointly and remove the bottom X%% "
                        "globally (e.g. --global_sparsity 0.3 removes the least-important 30%% of "
                        "structured units across the whole model). Overrides --sparsity for the "
                        "threshold calculation while still respecting coupled MLP/Attention pruning.")
    p.add_argument("--layer_sparsity",  nargs="*", default=None,
                   help="Layerwise or blockwise target sparsity specifications. "
                        "Can be a path to a JSON file, an inline JSON string "
                        "(e.g. '{\"layers.0\": 0.2, \"layers.1\": 0.4}'), "
                        "or key=value pairs (e.g. 0=0.2 1=0.4 or up_proj=0.25). "
                        "Overrides --sparsity for matching layers/blocks. Ignored when --global_sparsity is set.")
    p.add_argument("--total_timesteps", type=int,   default=1000,
                   help="Total diffusion timesteps T (for weight schedules).")
    p.add_argument("--eval_datasets",   nargs="+",  default=["wikitext2", "c4"],
                   help="Perplexity evaluation datasets.")
    p.add_argument("--eval_seq_len",    type=int,   default=128,
                   help="Sequence length for perplexity evaluation.")
    p.add_argument("--output_dir",      default="./strategy_comparison_results",
                   help="Directory for JSON results and plots.")
    p.add_argument("--device",  default="cuda",   choices=["cuda", "cpu"])
    p.add_argument("--dtype",   default="bfloat16",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--seed",    type=int, default=42)
    p.add_argument("--strategies", nargs="*", default=None,
                   help="Subset of strategy names to run (default: all registered).")
    p.add_argument("--coupling_mode", default="geometric", choices=["arithmetic", "geometric", "harmonic", "sum"],
                   help="Coupling function for structured MLP pruning (up_proj and down_proj channels). 'sum' is canonical OBD sum damage.")
    p.add_argument("--attn_coupling_mode", default="head", choices=["head", "channel", "none"],
                   help="Coupling mode for Attention layers: 'head' (head-wise pruning), 'channel' (coupled channel-wise pruning across Q,K,V,O), or 'none' (independent per-layer row pruning).")
    p.add_argument("--robust_lambda", type=float, default=0.25,
                   help="Lambda weight for high-timestep risk statistic R in Robust Fisher score (S = (1-λ)*E + λ*R). Default: 0.25.")
    p.add_argument("--robust_q", type=float, default=0.90,
                   help="Quantile q for high-timestep risk statistic R in Robust Fisher score (default: 0.90 for Q_0.90).")

    # ── Layer selection ───────────────────────────────────────────────── #
    p.add_argument("--layers_to_prune", nargs="*", default=[],
                   metavar="NAME",
                   help="Substring patterns of layer names to prune. "
                        "Empty = prune all prunable Linear layers.")
    p.add_argument("--layers_to_skip",  nargs="*", default=[],
                   metavar="NAME",
                   help="Substring patterns of layer names to SKIP (never prune, "
                        "e.g. --layers_to_skip attn or q_proj k_proj v_proj attn_out).")

    # ── Evaluation options ────────────────────────────────────────────── #
    p.add_argument("--mc_num", type=int, default=32,
                   help="Monte Carlo masking iterations for diffusion perplexity. Must be divisible by --lm_eval_batch_size.")
    p.add_argument("--mc_batch_size", type=int, default=4,
                   help="MC mini-batch size (mc_num must be divisible by this).")
    p.add_argument("--lm_eval_tasks", nargs="+",
                   default=["arc_easy", "winogrande", "piqa", "arc_challenge", "boolq", "openbookqa"],
                   help="lm-eval tasks to run after each strategy (empty list to skip). "
                        "Only multiple_choice / loglikelihood tasks are supported; "
                        "generation tasks like gsm8k require generate_until and are incompatible "
                        "with diffusion MC log-likelihood scoring.")
    p.add_argument("--lm_eval_limit", type=lambda x: None if x.lower() == "none" else int(x), default=100,
                   help="Max samples per lm-eval task (None = all).")
    p.add_argument("--lm_eval_batch_size", type=int, default=32,
                   help="Batch size for lm-eval MC log-likelihood scoring. Must divide --mc_num.")
    p.add_argument("--lm_eval_steps", type=int, default=256,
                   help="Number of denoising steps for LLaDiffusionLM evaluation.")

    # ── Checkpoint saving ────────────────────────────────────────────── #
    p.add_argument("--save_model", action="store_true", default=False,
                   help="Physically shrink and save the pruned model checkpoint and tokenizer for each strategy.")
    return p.parse_args()


# ======================================================================== #
#  Main                                                                      #
# ======================================================================== #

def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    torch.manual_seed(args.seed)

    # ── 1. Load model + tokenizer ─────────────────────────────────────── #
    logger.info("=" * 65)
    logger.info("  [1/8] Loading model …")
    model, tokenizer = load_llada_model_and_tokenizer(
        model_path_or_config=args.model,
        dtype=args.dtype,
        device=args.device,
    )
    model.tokenizer = tokenizer

    # ── 2. Build evaluation helper ────────────────────────────────────── #
    def _run_eval(model) -> Dict[str, Any]:
        """Run perplexity + lm-eval task benchmarks using eval_diffusion."""
        res: Dict[str, Any] = {}

        # Perplexity evaluation (commented out as requested)
        # for ds in args.eval_datasets:
        #     try:
        #         ppl = evaluate_perplexity(
        #             model       = model,
        #             tokenizer   = tokenizer,
        #             dataset     = ds,
        #             seq_len     = args.eval_seq_len,
        #             device      = args.device,
        #             mc_num      = args.mc_num,
        #             mc_batch_size = args.mc_batch_size,
        #         )
        #     except Exception as exc:
        #         logger.warning(f"  Perplexity({ds}) failed: {exc}")
        #         ppl = float("nan")
        #     res[f"perplexity_{ds}"] = ppl
        #     logger.info(f"  Perplexity on {ds}: {ppl:.3f}")

        # lm-eval downstream tasks  (uses MC diffusion scoring via LLaDiffusionLM)
        if args.lm_eval_tasks:
            try:
                lm = _wrap_model_for_lm_eval(
                    model      = model,
                    tokenizer  = tokenizer,
                    batch_size = args.lm_eval_batch_size,
                    mc_num     = args.mc_num,
                    device     = args.device,
                    steps      = args.lm_eval_steps,
                )
                task_results = _lm_eval_lib.simple_evaluate(
                    model       = lm,
                    tasks       = args.lm_eval_tasks,
                    num_fewshot = 0,
                    limit       = args.lm_eval_limit,
                    log_samples = False,
                )
                if task_results is None:
                    logger.warning("  lm_eval returned None (non-rank-0 process or silent failure) – skipping.")
                else:
                    for task, metrics in task_results.get("results", {}).items():
                        acc = metrics.get("acc,none", metrics.get("acc", float("nan")))
                        res[f"acc_{task}"] = acc
                        logger.info(f"  {task}: acc={acc:.4f}")
            except Exception as exc:
                logger.error(f"  lm_eval error: {exc}\n{traceback.format_exc()}")

        return res

    # ── 3. Snapshot clean weights for restore between strategies ──────── #
    logger.info("  [2/8] Snapshotting clean model weights …")
    clean_snapshot = _snapshot_weights(model)

    # ── 4. Strategy results container ───────────────────────────────────── #
    results: Dict[str, Dict] = {}

    # ── 5. Load KFAC store ─────────────────────────────────────────────── #
    logger.info(f"  [4/8] Loading KFAC store from '{args.kfac_store}' …")
    kfac_store: Dict = torch.load(args.kfac_store, map_location="cpu", weights_only=False)
    logger.info(f"    Layers in KFAC store: {len(kfac_store)}")

    # ── 5b. Load optional pre-computed score store ────────────────────── #
    precomputed_store: Optional[PruningScoreStore] = None
    if args.scores_pkl and os.path.isfile(args.scores_pkl):
        logger.info(f"  [4b] Loading pre-computed scores from '{args.scores_pkl}' …")
        precomputed_store = PruningScoreStore.load(args.scores_pkl)
        logger.info(
            f"    Layers: {len(precomputed_store.layer_names)}  |  "
            f"Timesteps: {precomputed_store.timesteps}"
        )

    # ── 6. Prunable layers & timestep list ────────────────────────────── #
    prunable_layers = _get_prunable_layers(
        model,
        layers_to_prune=args.layers_to_prune,
        layers_to_skip=args.layers_to_skip,
    )
    logger.info(f"  [5/8] Prunable layers selected ({len(prunable_layers)}):")
    mlp_layers = [n for n, _ in prunable_layers if _is_up_proj_layer(n) or _is_down_proj_layer(n)]
    other_layers = [n for n, _ in prunable_layers if n not in mlp_layers]
    logger.info(f"    MLP layers ({len(mlp_layers)}): {mlp_layers[:4]}{'…' if len(mlp_layers) > 4 else ''}")
    logger.info(f"    Other / Attention layers ({len(other_layers)}): {other_layers[:4]}{'…' if len(other_layers) > 4 else ''}")
    for n, _ in prunable_layers:
        logger.debug(f"      - {n}")

    # Infer timestep list from KFAC store
    all_ts: set = set()
    for ts_dict in kfac_store.values():
        all_ts.update(ts_dict.keys())
    timestep_list = sorted(all_ts)
    logger.info(
        f"    Timesteps detected ({len(timestep_list)}): "
        f"{timestep_list[:10]}{'…' if len(timestep_list) > 10 else ''}"
    )

    # ── 7. Compute (or reuse) raw per-timestep scores ─────────────────── #
    if precomputed_store is not None:
        raw_store = precomputed_store
        logger.info("  [6/8] Reusing pre-computed raw score store.")
    else:
        logger.info("  [6/8] Computing per-timestep OBD scores …")
        t0 = time.time()
        raw_store = _compute_raw_scores_from_kfac(
            kfac_store, model, prunable_layers, timestep_list
        )
        logger.info(f"    Done in {time.time() - t0:.1f}s")

    # ── 8. Strategy loop ──────────────────────────────────────────────── #
    all_strategies  = _make_strategies(args.total_timesteps)
    requested_names = set(args.strategies) if args.strategies else None
    if requested_names:
        all_strategies = [s for s in all_strategies if s["name"] in requested_names]

    # Apply CLI robust parameters override for generic robust_fisher strategy
    for strat_cfg in all_strategies:
        if strat_cfg.get("name") == "robust_fisher":
            strat_cfg["_robust_lambda"] = args.robust_lambda
            strat_cfg["_robust_q"] = args.robust_q

    logger.info(f"  [7/8] Running {len(all_strategies)} strategies …")

    for strat_cfg in all_strategies:
        name = strat_cfg["name"]
        logger.info("")
        logger.info("-" * 65)
        logger.info(f"  Strategy: {name}")
        logger.info("-" * 65)

        # Re-aggregate from a fresh copy so strategies don't pollute each other
        fresh_store = _clone_raw_store(raw_store)

        t0 = time.time()
        aggregated = _aggregate_store(fresh_store, strat_cfg, args.total_timesteps)
        logger.info(
            f"    Aggregation: {time.time() - t0:.2f}s  |  "
            f"layers: {len(aggregated)}"
        )

        # Apply pruning in-place
        t0 = time.time()
        if args.global_sparsity is not None:
            # ── Global-threshold pruning: pool scores across ALL layers ── #
            logger.info(
                f"    [global_sparsity={args.global_sparsity:.1%}] "
                "Computing single threshold across all layers …"
            )
            resolved_target_sp = _apply_global_sparsity_pruning(
                model,
                aggregated,
                prunable_layers,
                global_sparsity=args.global_sparsity,
                coupling_mode=args.coupling_mode,
                attn_coupling_mode=args.attn_coupling_mode,
            )
        else:
            # ── Per-layer pruning (original behaviour) ────────────────── #
            layer_sparsity_map = _parse_layer_sparsity_arg(args.layer_sparsity)
            resolved_target_sp = _apply_coupled_structured_pruning(
                model,
                aggregated,
                prunable_layers,
                args.sparsity,
                coupling_mode=args.coupling_mode,
                layer_sparsity_map=layer_sparsity_map,
                attn_coupling_mode=args.attn_coupling_mode,
            )
        actual_sp = _measure_sparsity(model)
        layer_sp = _measure_layer_sparsity(model)
        pruned_layer_names = [ln for ln, sp in layer_sp.items() if sp > 0.0]
        logger.info(
            f"    Pruning: {time.time() - t0:.2f}s  |  "
            f"actual global sparsity: {actual_sp:.2%}  |  "
            f"pruned layers: {len(pruned_layer_names)}"
        )

        # ── Save physically shrunk pruned model if requested ─────────── #
        if args.save_model:
            strat_out_dir = os.path.join(args.output_dir, f"model_{name}")
            save_model(model, strat_out_dir, tokenizer=tokenizer, save=args.save_model)

        # Evaluate using eval_diffusion
        logger.info("    Evaluating …")
        t0      = time.time()
        ppl_res = _run_eval(model)
        eval_t  = time.time() - t0

        for ds in args.eval_datasets:
            logger.info(
                f"      PPL {ds}: {ppl_res.get('perplexity_' + ds, float('nan')):.4f}"
            )

        results[name] = {
            **ppl_res,
            "actual_sparsity_global" : actual_sp,
            "pruned_layers"          : pruned_layer_names,
            "target_layer_sparsity"  : {ln: round(sp, 6) for ln, sp in resolved_target_sp.items()},
            "layer_sparsity"         : {ln: round(sp, 6) for ln, sp in layer_sp.items() if sp > 0.0},
            "eval_time_s"            : round(eval_t, 2),
            "strategy_method"        : strat_cfg["method"],
            "strategy_kwargs"        : strat_cfg.get("kwargs", {}),
        }

        # Restore weights before the next strategy
        logger.info("    Restoring clean weights …")
        _restore_weights(model, clean_snapshot)

    # ── 9. Summary table ──────────────────────────────────────────────── #
    _print_summary(results, args.eval_datasets)

    # ── 10. Save JSON ─────────────────────────────────────────────────── #
    logger.info("  [8/8] Saving results …")
    out_path = os.path.join(args.output_dir, "strategy_comparison.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=_json_default)
    logger.info(f"    JSON saved: {out_path}")

    # ── 11. Plot ─────────────────────────────────────────────────────── #
    try:
        _plot_comparison(results, args.eval_datasets, args.output_dir)
    except Exception as exc:
        logger.warning(f"  Could not generate plot: {exc}")


if __name__ == "__main__":
    main()
