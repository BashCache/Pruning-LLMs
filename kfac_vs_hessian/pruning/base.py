"""
Shared pruning utilities: weight snapshot/restore, mask application,
quadratic importance scoring, and OBS-style single-weight scoring.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from kfac_vs_hessian.curvature.base import BlockSpec, CurvatureEstimator


def snapshot_weights(blocks: List[BlockSpec]) -> Dict[str, torch.Tensor]:
    """Snapshot block parameter tensors on CPU to avoid GPU memory bloat."""
    return {b.name: b.param.detach().clone() for b in blocks}


def restore_weights(blocks: List[BlockSpec], snap: Dict[str, torch.Tensor]) -> None:
    """Restore block parameter tensors in place from a snapshot."""
    with torch.no_grad():
        for b in blocks:
            if b.name in snap:
                b.param.copy_(snap[b.name].to(device=b.param.device, dtype=b.param.dtype))


def apply_unstructured_masks(
    blocks: List[BlockSpec],
    masks: Dict[str, torch.Tensor],
) -> None:
    """Apply boolean keep-masks (True = keep, False = prune to zero) in place."""
    with torch.no_grad():
        for b in blocks:
            if b.name in masks:
                b.param.mul_(masks[b.name].to(device=b.param.device, dtype=b.param.dtype))


def quadratic_set_score(
    estimator: CurvatureEstimator,
    w: torch.Tensor,
    prune_mask: torch.Tensor,
    grad: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    """
    Compute predicted loss change for zeroing weights selected by `prune_mask` (True = zeroed):
        d = -w * prune_mask
        second_order = 0.5 * d^T H~ d
        with_first_order = g^T d + 0.5 * d^T H~ d
    Returns (second_order, with_first_order).
    """
    m = prune_mask.to(device=w.device, dtype=w.dtype)
    d = -w * m
    hd = estimator.mvp(d).to(w.dtype)
    second_order = float(0.5 * (d * hd).sum().item())
    if grad is not None:
        first_order = float((grad.to(w.device, w.dtype) * d).sum().item())
        return second_order, first_order + second_order
    return second_order, second_order


def obs_single_weight_scores(
    estimator: CurvatureEstimator,
    w: torch.Tensor,
    damping: float,
) -> torch.Tensor:
    """
    OBS-style single-weight score:
        s_i = w_i^2 / (2 * [(H~ + lambda I)^{-1}]_{ii})
    Uses estimator.inv_diag(damping) if available, else probes basis vectors on small blocks.
    """
    if hasattr(estimator, "inv_diag"):
        inv_d = estimator.inv_diag(damping=damping).to(w.device, w.dtype)
    else:
        p = w.numel()
        inv_cols = []
        eye = torch.eye(p, dtype=w.dtype, device=w.device)
        for i in range(p):
            e_i = eye[i].reshape(w.shape)
            inv_e_i = estimator.inv_mvp(e_i, damping=damping).reshape(-1)[i]
            inv_cols.append(inv_e_i)
        inv_d = torch.stack(inv_cols).reshape(w.shape)
    denom = 2.0 * inv_d.clamp(min=1e-12)
    return (w * w) / denom


def compute_sparsity_stats(blocks: List[BlockSpec]) -> Dict[str, float]:
    """Compute per-block and overall sparsity across target blocks."""
    total = 0
    zeros = 0
    per_block: Dict[str, float] = {}
    for b in blocks:
        n = b.numel
        z = int((b.param.detach() == 0).sum().item())
        total += n
        zeros += z
        per_block[b.name] = float(z) / max(n, 1)
    return {
        "overall_block_sparsity": float(zeros) / max(total, 1),
        "total_params": float(total),
        "zero_params": float(zeros),
        "per_block": per_block,  # type: ignore[dict-item]
    }


def obs_compensate_block(
    weight: torch.Tensor,
    keep_mask: torch.Tensor,
    H_dense: torch.Tensor,
    damping: float,
) -> torch.Tensor:
    """
    Optimal Brain Surgeon update for a set of pruned weights, over the whole (small) block.

    Minimises delta^T H delta subject to delta_M = -w_M, where M is the set of pruned
    entries of the flattened block and H = H_dense + damping * I:
        delta = -H^{-1}[:, M] (H^{-1}[M, M])^{-1} w_M
    Returns the compensated weight with pruned entries exactly zero.
    Dense and O(P^3) in the block size P, so only for small blocks.
    """
    wf = weight.reshape(-1).double()
    keep = keep_mask.reshape(-1).to(torch.bool)
    pruned = ~keep
    if int(pruned.sum().item()) == 0:
        return weight
    P = wf.numel()
    H = H_dense.double() + float(damping) * torch.eye(P, dtype=torch.float64, device=H_dense.device)
    H_inv = torch.linalg.inv(H)
    H_inv_MM = H_inv[pruned][:, pruned]
    delta = -H_inv[:, pruned] @ torch.linalg.solve(H_inv_MM, wf[pruned])
    new = wf + delta
    new[pruned] = 0.0  # exact zeros; the solve already gives this up to rounding
    return new.reshape(weight.shape).to(weight.dtype)
