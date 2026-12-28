"""
Magnitude and Random pruning baselines (unstructured and structured).
"""

from __future__ import annotations

from typing import Dict, List

import torch

from kfac_vs_hessian.curvature.base import BlockSpec


def magnitude_unstructured_masks(
    blocks: List[BlockSpec],
    sparsity: float,
    global_pruning: bool = False,
) -> Dict[str, torch.Tensor]:
    """Return keep-masks (True = keep) pruning smallest |W| elements."""
    if sparsity <= 0.0:
        return {b.name: torch.ones(b.shape, dtype=torch.bool, device=b.param.device) for b in blocks}
    if sparsity >= 1.0:
        return {b.name: torch.zeros(b.shape, dtype=torch.bool, device=b.param.device) for b in blocks}

    if not global_pruning:
        masks = {}
        for b in blocks:
            scores = b.param.detach().abs().reshape(-1)
            k = int(round(sparsity * scores.numel()))
            if k <= 0:
                masks[b.name] = torch.ones(b.shape, dtype=torch.bool, device=b.param.device)
            elif k >= scores.numel():
                masks[b.name] = torch.zeros(b.shape, dtype=torch.bool, device=b.param.device)
            else:
                thresh = torch.kthvalue(scores, k).values
                keep = scores > thresh
                # Tie-break exact threshold hits if needed
                if keep.sum().item() > scores.numel() - k:
                    order = torch.argsort(scores, descending=True)
                    keep = torch.zeros_like(scores, dtype=torch.bool)
                    keep[order[: scores.numel() - k]] = True
                masks[b.name] = keep.reshape(b.shape)
        return masks

    all_scores = torch.cat([b.param.detach().abs().reshape(-1).cpu() for b in blocks])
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


def random_unstructured_masks(
    blocks: List[BlockSpec],
    sparsity: float,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Return random unstructured keep-masks."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    masks = {}
    for b in blocks:
        n = b.numel
        k = int(round(sparsity * n))
        perm = torch.randperm(n, generator=gen)
        keep = torch.ones(n, dtype=torch.bool)
        if k > 0:
            keep[perm[:k]] = False
        masks[b.name] = keep.reshape(b.shape).to(b.param.device)
    return masks


def magnitude_structured_masks(
    blocks: List[BlockSpec],
    sparsity: float,
    dim: int = 0,
) -> Dict[str, torch.Tensor]:
    """Structured L2-norm pruning along rows (dim=0) or columns (dim=1)."""
    masks = {}
    for b in blocks:
        w = b.param.detach()
        reduce_dim = 1 if dim == 0 else 0
        norms = w.pow(2).sum(dim=reduce_dim)
        n_units = norms.numel()
        k = int(round(sparsity * n_units))
        keep_units = torch.ones(n_units, dtype=torch.bool, device=w.device)
        if k > 0:
            order = torch.argsort(norms, descending=False)
            keep_units[order[:k]] = False
        if dim == 0:
            masks[b.name] = keep_units.unsqueeze(1).expand(b.shape)
        else:
            masks[b.name] = keep_units.unsqueeze(0).expand(b.shape)
    return masks


def random_structured_masks(
    blocks: List[BlockSpec],
    sparsity: float,
    dim: int = 0,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Random structured row (dim=0) or column (dim=1) pruning."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    masks = {}
    for b in blocks:
        n_units = b.shape[dim]
        k = int(round(sparsity * n_units))
        perm = torch.randperm(n_units, generator=gen)
        keep_units = torch.ones(n_units, dtype=torch.bool)
        if k > 0:
            keep_units[perm[:k]] = False
        keep_units = keep_units.to(b.param.device)
        if dim == 0:
            masks[b.name] = keep_units.unsqueeze(1).expand(b.shape)
        else:
            masks[b.name] = keep_units.unsqueeze(0).expand(b.shape)
    return masks
