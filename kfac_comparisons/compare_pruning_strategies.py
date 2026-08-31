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
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MATPLOTLIB = True
except ImportError:
    _HAS_MATPLOTLIB = False

try:
    import lm_eval as _lm_eval_lib
except ImportError:
    _lm_eval_lib = None  # type: ignore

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
    _HAS_LM_EVAL,
    MASK_TOKEN_ID_DEFAULT,
)

try:
    from diffusion_eval_and_vis.eval_diffusion import LLaDiffusionLM as _LLaDiffusionLM
except Exception:
    _LLaDiffusionLM = None  # type: ignore


# ======================================================================== #
#  Thin factory: wrap an already-loaded model in LLaDiffusionLM             #
#  (bypasses from_pretrained so we evaluate the pruned in-memory model)     #
# ======================================================================== #

def _wrap_model_for_lm_eval(model, tokenizer, batch_size: int, mc_num: int, device: str):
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
    if _LLaDiffusionLM is None:
        raise RuntimeError("LLaDiffusionLM not available (lm_eval or eval_diffusion import failed).")

    # Import the lm-eval LM base class so we can call its __init__
    try:
        from lm_eval.api.model import LM as _LM_base
    except ImportError:
        _LM_base = None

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
    lm.steps              = 256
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
    _is_up_proj_layer,
    _is_down_proj_layer,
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

        is_down = _is_down_proj_layer(name)

        n_scored = 0
        for t in timestep_list:
            stats = ts_store.get(t)
            if not stats or stats.get("diag_G") is None:
                continue

            score = _kfac_obd_col_scores(W, stats) if is_down else _kfac_obd_row_scores(W, stats)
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

def _apply_coupled_structured_pruning(
    model          : nn.Module,
    scores         : Dict[str, torch.Tensor],
    prunable_layers: List[Tuple[str, nn.Module]],
    target_sparsity: float,
    coupling_mode  : str = "geometric",
) -> None:
    """
    Apply coupled row/column structured pruning — same logic as
    KFACOBDDiffusionPruner.apply_pruning for the structured case.
    Supports arithmetic, geometric (default), and harmonic coupling.
    Weights are zeroed in-place.
    """
    # Group by transformer block prefix
    blocks: Dict[str, List] = defaultdict(list)
    for name, module in prunable_layers:
        prefix = _get_block_prefix(name)
        blocks[prefix].append((name, module))

    processed: set = set()

    for prefix, block_layers in blocks.items():
        up_layers   = [(n, m) for n, m in block_layers if _is_up_proj_layer(n)]
        down_layers = [(n, m) for n, m in block_layers if _is_down_proj_layer(n)]

        if up_layers and down_layers:
            all_up   = [scores.get(n) for n, _ in up_layers   if scores.get(n) is not None]
            all_down = [scores.get(n) for n, _ in down_layers if scores.get(n) is not None]

            if all_up and all_down:
                u_1d = [s.mean(dim=1) if s.dim() == 2 else s for s in all_up]
                d_1d = [s.mean(dim=0) if s.dim() == 2 else s for s in all_down]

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

                    d_ff       = coupled.numel()
                    k          = max(1, int(math.ceil(d_ff * target_sparsity)))
                    keep_count = max(1, d_ff - k)
                    top_idx    = torch.topk(coupled, k=keep_count, largest=True).indices
                    mask_1d    = torch.zeros(d_ff, dtype=torch.bool, device=coupled.device)
                    mask_1d[top_idx] = True  # True = keep

                    for u_name, u_module in up_layers:
                        _zero_rows(u_module, mask_1d)
                        processed.add(u_name)
                    for d_name, d_module in down_layers:
                        _zero_cols(d_module, mask_1d)
                        processed.add(d_name)

    # Fallback: attention and unpaired layers → row pruning
    for name, module in prunable_layers:
        if name in processed:
            continue
        agg = scores.get(name)
        if agg is None:
            continue
        score_1d   = agg.mean(dim=1) if agg.dim() == 2 else agg
        d_num      = score_1d.numel()
        k          = max(1, int(math.ceil(d_num * target_sparsity)))
        keep_count = max(1, d_num - k)
        top_idx    = torch.topk(score_1d, k=keep_count, largest=True).indices
        mask_1d    = torch.zeros(d_num, dtype=torch.bool, device=score_1d.device)
        mask_1d[top_idx] = True
        _zero_rows(module, mask_1d)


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
                   help="Target pruning ratio (fraction of neurons to prune).")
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
    p.add_argument("--coupling_mode", default="geometric", choices=["arithmetic", "geometric", "harmonic"],
                   help="Coupling function for structured MLP pruning (up_proj and down_proj channels).")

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
            if not _HAS_LM_EVAL or _lm_eval_lib is None or _LLaDiffusionLM is None:
                logger.warning("lm_eval / LLaDiffusionLM not available – skipping task evaluation.")
            else:
                try:
                    lm = _wrap_model_for_lm_eval(
                        model      = model,
                        tokenizer  = tokenizer,
                        batch_size = args.lm_eval_batch_size,
                        mc_num     = args.mc_num,
                        device     = args.device,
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
                    import traceback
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
        _apply_coupled_structured_pruning(
            model, aggregated, prunable_layers, args.sparsity, coupling_mode=args.coupling_mode
        )
        actual_sp = _measure_sparsity(model)
        layer_sp = _measure_layer_sparsity(model)
        pruned_layer_names = [ln for ln, sp in layer_sp.items() if sp > 0.0]
        logger.info(
            f"    Pruning: {time.time() - t0:.2f}s  |  "
            f"actual global sparsity: {actual_sp:.2%}  |  "
            f"pruned layers: {len(pruned_layer_names)}"
        )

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
            "actual_sparsity_global": actual_sp,
            "pruned_layers"         : pruned_layer_names,
            "layer_sparsity"        : {ln: round(sp, 6) for ln, sp in layer_sp.items() if sp > 0.0},
            "eval_time_s"           : round(eval_t, 2),
            "strategy_method"       : strat_cfg["method"],
            "strategy_kwargs"       : strat_cfg.get("kwargs", {}),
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
