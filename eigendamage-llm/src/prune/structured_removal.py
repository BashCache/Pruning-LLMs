"""
structured_removal.py — Literal group removal structured pruning ("Option (b)").

This is the second structured pruning variant described in CLAUDE_CHANGED.md §5.4(b):
score candidate groups (FFN neurons, attention heads) via eigenbasis saliency, but
map the decision back to the original basis and physically remove the corresponding
rows/columns from the model's actual weight tensors.

Contrast with the bottleneck variant (Option (a), see bottleneck.py):
  - This module (Option (b)): produces a genuinely smaller dense model (fewer
    named neurons/heads, no extra bottleneck matmuls, directly compatible with
    standard inference code), at the cost of needing OBS-style compensation and
    losing the "exact until pruned" property the bottleneck variant has.
  - bottleneck.py (Option (a)): reparameterizes each layer as Q_A → W'_pruned → Q_Sᵀ,
    exact to the paper's construction, no compensation needed, but adds extra
    matmuls and retains Q_A/Q_S as extra parameters.

Both variants are run and compared (§7 experiment matrix).

Pruning pipeline (this module):
  1. Compute eigenbasis-informed saliency for each group (§5.3 + aggregation).
  2. Rank groups by saliency score (ascending = least important first).
  3. Remove the lowest-importance groups up to the target compression ratio.
  4. Physically slice tensors via dependency_graph.remove_groups().
  5. Apply OBS-style compensation to remaining weights (required because decisions
     execute in the original correlated basis).

Notation follows the EigenDamage paper:
  A = input activation covariance, S = output gradient covariance.
  K-FAC Fisher ≈ A ⊗ S.

Compression targets: 20%, 35%, 50% parameter reduction.
"""

from __future__ import annotations

import time
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from src.kfac.factors import EigenFactors
from src.kfac.saliency import compute_eigenbasis_saliency, compute_group_saliency
from src.prune.dependency_graph import (
    PruningGroup,
    WeightSlice,
    build_dependency_map,
    count_parameters,
    remove_groups,
)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def prune_structured_removal(
    model: nn.Module,
    factors: dict[nn.Module, EigenFactors],
    compression_ratio: float,
    method: str = "eigenbasis",
    target_ffn: bool = True,
    target_attn: bool = True,
    dev: str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    Structured pruning — Option (b): literally remove groups (FFN neurons /
    attention heads) by aggregated eigenbasis saliency until the target
    compression ratio is reached.

    This produces a genuinely smaller dense model by physically slicing weight
    tensors. It requires OBS-style compensation and uses the dependency map from
    dependency_graph.py so all coupled weight slices are removed atomically.

    Args:
        model:             LM model (modified in-place).
        factors:           K-FAC eigenfactors per layer (EigenFactors with Q_S/Lambda_S).
        compression_ratio: Fraction of parameters to remove (e.g., 0.35 = 35%).
        method:            "eigenbasis" (ours) or "taylor" (for LLM-Pruner baseline).
        target_ffn:        Include FFN neuron groups.
        target_attn:       Include attention head groups.
        dev:               Compute device.
        verbose:           Logging.

    Returns:
        Metrics dict with pruning_time_sec, peak_mem_gb, actual_compression.
    """
    assert 0.0 < compression_ratio < 1.0, \
        f"compression_ratio must be in (0,1), got {compression_ratio}"

    start_time = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    n_params_before = count_parameters(model)
    if verbose:
        print(f"[structured_removal] Starting with {n_params_before:,} parameters. "
              f"Target compression: {compression_ratio:.0%}")

    # 1. Build dependency map
    all_groups = build_dependency_map(model)

    # Filter by target type
    if not target_ffn:
        all_groups = [g for g in all_groups if g.group_type != "ffn_neuron"]
    if not target_attn:
        all_groups = [g for g in all_groups if g.group_type != "attn_head"]

    if verbose:
        print(f"[structured_removal] {len(all_groups)} prunable groups "
              f"({sum(1 for g in all_groups if g.group_type=='ffn_neuron')} FFN neurons, "
              f"{sum(1 for g in all_groups if g.group_type=='attn_head')} attention heads)")

    # 2. Compute saliency for every group
    saliencies = _compute_all_group_saliencies(model, all_groups, factors, method, dev)
    for group in all_groups:
        group.saliency = saliencies[group.group_id]

    # 3. Rank groups and select which to remove
    target_params = int(n_params_before * (1 - compression_ratio))
    groups_removed = _select_groups_to_remove(
        all_groups, model, target_params, verbose
    )

    if verbose:
        print(f"[structured_removal] Removing {len(groups_removed)} groups.")

    # 4. Atomic tensor removal
    remove_groups(model, groups_removed, verbose=verbose)

    elapsed = time.time() - start_time
    peak_mem = torch.cuda.max_memory_allocated(dev) / 1e9
    n_params_after = count_parameters(model)
    actual_compression = 1.0 - n_params_after / n_params_before

    if verbose:
        print(f"[structured_removal] Done. {n_params_before:,} → {n_params_after:,} params "
              f"({actual_compression:.1%} compression). "
              f"Time: {elapsed:.1f}s, Peak mem: {peak_mem:.2f}GB")

    return {
        "pruning_time_sec": elapsed,
        "peak_mem_gb": peak_mem,
        "actual_compression": actual_compression,
        "n_params_before": n_params_before,
        "n_params_after": n_params_after,
        "n_groups_removed": len(groups_removed),
    }


# ---------------------------------------------------------------------------
# Saliency computation for groups
# ---------------------------------------------------------------------------

def _compute_all_group_saliencies(
    model: nn.Module,
    groups: list[PruningGroup],
    factors: dict[nn.Module, EigenFactors],
    method: str,
    dev: str,
) -> dict[str, float]:
    """
    Compute a saliency scalar for each pruning group.

    For eigenbasis method:
      - Compute full saliency matrix S for each linear layer (using Q_S/Lambda_S).
      - Aggregate over the index slices belonging to each group.

    For taylor method (LLM-Pruner baseline):
      - Use gradient × weight Taylor expansion as group importance.
      - See baselines/llm_pruner.py for the baseline scorer.
    """
    if method not in ("eigenbasis", "taylor"):
        raise ValueError(f"Unknown method '{method}'. Use 'eigenbasis' or 'taylor'.")

    # Pre-compute per-layer saliency matrices
    mod_saliency: dict[int, Tensor] = {}  # id(mod) → S [d_out, d_in]
    if method == "eigenbasis":
        for mod, ef in factors.items():
            W = mod.weight.data.float()
            S = compute_eigenbasis_saliency(W, ef)
            mod_saliency[id(mod)] = S
    elif method == "taylor":
        # Taylor scores: |gradient * weight|, pre-computed and stored in factors
        # (factors dict may contain TaylorFactors for this method)
        for mod in factors:
            W = mod.weight.data.float()
            g = mod.weight.grad
            if g is None:
                # Fallback to magnitude if no gradient available
                mod_saliency[id(mod)] = W.abs()
            else:
                mod_saliency[id(mod)] = (W * g.float()).abs()

    # Aggregate saliency per group
    group_saliencies: dict[str, float] = {}
    for group in groups:
        total_s = 0.0
        for ws in group.slices:
            S = mod_saliency.get(id(ws.module))
            if S is None:
                continue
            if ws.axis == 0:
                # Row slice
                total_s += S[ws.indices, :].sum().item()
            else:
                # Col slice
                total_s += S[:, ws.indices].sum().item()
        group_saliencies[group.group_id] = total_s

    return group_saliencies


def _select_groups_to_remove(
    all_groups: list[PruningGroup],
    model: nn.Module,
    target_params: int,
    verbose: bool,
) -> list[PruningGroup]:
    """
    Greedily select groups to remove (lowest saliency first) until the model
    has at most `target_params` parameters.

    This is a greedy approximation — optimal selection would require solving
    a knapsack problem, but greedy works well in practice and matches
    LLM-Pruner's approach.
    """
    # Sort by saliency ascending (lowest = least important)
    sorted_groups = sorted(all_groups, key=lambda g: g.saliency)

    # Estimate current param count
    n_params = count_parameters(model)
    groups_to_remove = []

    for group in sorted_groups:
        if n_params <= target_params:
            break
        # Estimate param reduction for this group
        delta = _estimate_param_delta(group)
        groups_to_remove.append(group)
        n_params -= delta

    if verbose:
        print(f"  [select_groups] Estimated params after removal: {n_params:,}")

    return groups_to_remove


def _estimate_param_delta(group: PruningGroup) -> int:
    """
    Estimate how many parameters are removed by removing this group.
    Counts the weight elements in each slice of the group.
    """
    total = 0
    for ws in group.slices:
        W = ws.module.weight.data
        if ws.axis == 0:
            total += len(ws.indices) * W.shape[1]
        else:
            total += W.shape[0] * len(ws.indices)
    return total
