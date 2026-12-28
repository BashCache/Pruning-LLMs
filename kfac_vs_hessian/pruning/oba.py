"""
OBA (Optimal Brain Apoptosis, Sun et al., ICLR 2025, arXiv:2502.17941, NEU-REAL/OBA).

Computes second-order Taylor pruning importance directly via Hessian-vector products (HVPs):
    Delta L^{(2)} = 0.5 * delta_theta^T H delta_theta
                  = 0.5 * sum_i delta_theta_i * (H delta_theta)_i

With delta_theta = -theta (zeroing parameters), the per-parameter OBA second-order score is:
    I_i = 0.5 * |w_i * (H w)_i|
(and we also expose the signed score 0.5 * w_i * (H w)_i for correlation analysis).

For structured pruning (rows or columns), group scores sum the exact HVP score
or compute the exact group-perturbation HVP 0.5 * |d_group^T H d_group|.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn

from kfac_vs_hessian.curvature.base import BlockSpec, LossFn, block_hvp


def compute_oba_scores(
    model: nn.Module,
    blocks: List[BlockSpec],
    batches: List[Any],
    loss_fn: LossFn,
    reduction: str = "mean",
    use_abs: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Compute OBA per-parameter Hessian-vector-product importance scores:
        I_i = 0.5 * |w_i * (H_block w)_i|   (if use_abs=True)
        I_i = 0.5 *  w_i * (H_block w)_i    (if use_abs=False)
    """
    scores: Dict[str, torch.Tensor] = {}
    for b in blocks:
        w = b.param.detach()
        hw = block_hvp(
            loss_fn=loss_fn,
            model=model,
            batches=batches,
            param=b.param,
            v=w,
            reduction=reduction,
        )
        s = 0.5 * w * hw
        if use_abs:
            s = s.abs()
        scores[b.name] = s.detach()
    return scores


def oba_unstructured_masks(
    model: nn.Module,
    blocks: List[BlockSpec],
    batches: List[Any],
    loss_fn: LossFn,
    sparsity: float,
    reduction: str = "mean",
    global_pruning: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute unstructured keep-masks (True = keep) using OBA HVP scores."""
    scores_map = compute_oba_scores(
        model=model,
        blocks=blocks,
        batches=batches,
        loss_fn=loss_fn,
        reduction=reduction,
        use_abs=True,
    )
    if not global_pruning:
        masks = {}
        for b in blocks:
            s = scores_map[b.name].reshape(-1)
            k = int(round(sparsity * s.numel()))
            keep = torch.ones_like(s, dtype=torch.bool)
            if k > 0:
                order = torch.argsort(s, descending=False)
                keep[order[:k]] = False
            masks[b.name] = keep.reshape(b.shape)
        return masks

    all_scores = torch.cat([scores_map[b.name].reshape(-1).cpu() for b in blocks])
    k = int(round(sparsity * all_scores.numel()))
    keep_flat = torch.ones_like(all_scores, dtype=torch.bool)
    if k > 0:
        order = torch.argsort(all_scores, descending=False)
        keep_flat[order[:k]] = False
    masks = {}
    offset = 0
    for b in blocks:
        n = b.numel
        masks[b.name] = keep_flat[offset : offset + n].reshape(b.shape).to(b.param.device)
        offset += n
    return masks


def oba_structured_masks(
    model: nn.Module,
    blocks: List[BlockSpec],
    batches: List[Any],
    loss_fn: LossFn,
    sparsity: float,
    dim: int = 0,
    reduction: str = "mean",
) -> Dict[str, torch.Tensor]:
    """Compute structured row (dim=0) or column (dim=1) masks using OBA HVP scores."""
    scores_map = compute_oba_scores(
        model=model,
        blocks=blocks,
        batches=batches,
        loss_fn=loss_fn,
        reduction=reduction,
        use_abs=True,
    )
    masks = {}
    for b in blocks:
        unit_scores = scores_map[b.name].sum(dim=1 if dim == 0 else 0)
        n_units = unit_scores.numel()
        k = int(round(sparsity * n_units))
        keep_units = torch.ones(n_units, dtype=torch.bool, device=b.param.device)
        if k > 0:
            order = torch.argsort(unit_scores, descending=False)
            keep_units[order[:k]] = False
        if dim == 0:
            masks[b.name] = keep_units.unsqueeze(1).expand(b.shape)
        else:
            masks[b.name] = keep_units.unsqueeze(0).expand(b.shape)
    return masks
