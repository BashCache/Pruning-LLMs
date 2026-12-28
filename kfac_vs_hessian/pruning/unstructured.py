"""
Curvature-based unstructured and structured (row/column) pruning using any
CurvatureEstimator (OBD, Diagonal Fisher, OBS, WoodFisher, KFAC, EKFAC, SparseGPT).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from kfac_vs_hessian.curvature.base import BlockSpec, CurvatureEstimator
from .base import obs_single_weight_scores


def score_unstructured_weights(
    block: BlockSpec,
    estimator: CurvatureEstimator,
    mode: str = "auto",
    damping: float = 1e-2,
) -> torch.Tensor:
    """
    Compute per-weight saliency scores (higher = more important, keep).

    Modes:
      - 'obd':  0.5 * w^2 * diag(H~)
      - 'obs':  0.5 * w^2 / [(H~ + lam I)^{-1}]_{ii}
      - 'auto': uses 'obs' when estimator provides inv_diag (OBS, WoodFisher, KFAC,
                EKFAC, SparseGPT, timestep-weighted KFAC), else 'obd' (OBD, DiagFisher).
                Dispatch is by capability, not by name: a name list silently sent the
                timestep-weighted variants to diagonal scoring.
    """
    w = block.param.detach()
    if mode == "auto":
        use_obs = hasattr(estimator, "inv_diag")
    else:
        use_obs = mode == "obs"

    if use_obs:
        return obs_single_weight_scores(estimator, w=w, damping=damping)

    d = estimator.diag().to(w.device, w.dtype).abs()
    return 0.5 * (w * w) * d


def curvature_unstructured_masks(
    blocks: List[BlockSpec],
    estimators: Dict[str, CurvatureEstimator],
    sparsity: float,
    dampings: Optional[Dict[str, float]] = None,
    mode: str = "auto",
    global_pruning: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute keep-masks (True = keep) from curvature saliency scores."""
    dampings = dampings or {}
    if sparsity <= 0.0:
        return {b.name: torch.ones(b.shape, dtype=torch.bool, device=b.param.device) for b in blocks}
    if sparsity >= 1.0:
        return {b.name: torch.zeros(b.shape, dtype=torch.bool, device=b.param.device) for b in blocks}

    scores_map: Dict[str, torch.Tensor] = {}
    for b in blocks:
        est = estimators[b.name]
        lam = dampings.get(b.name, 1e-2)
        scores_map[b.name] = score_unstructured_weights(b, est, mode=mode, damping=lam)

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


def kfac_unit_scores(estimator, w: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """
    Exact 0.5 * d_u^T (G kron A) d_u for removing a whole row/column of W, any block size:
      row u    (d = -w_u e_u^T):  0.5 * G_uu * w_u^T A w_u
      column v (d = -W[:, v]):    0.5 * A_vv * W[:, v]^T G W[:, v]
    One matrix product, so the off-diagonal Kronecker structure is kept even for blocks far
    too large for per-unit mvps (the diagonal fallback used to drop it on every LLaDA block).
    """
    A = estimator.A.to(w.device, w.dtype)
    G = estimator.G.to(w.device, w.dtype)
    if dim == 0:
        return 0.5 * G.diagonal() * ((w @ A) * w).sum(dim=1)
    return 0.5 * A.diagonal() * ((G @ w) * w).sum(dim=0)


def curvature_structured_masks(
    blocks: List[BlockSpec],
    estimators: Dict[str, CurvatureEstimator],
    sparsity: float,
    dim: int = 0,
    explicit_max_params: int = 5000,
) -> Dict[str, torch.Tensor]:
    """
    Structured row (dim=0) or column (dim=1) pruning using quadratic curvature
    saliency 0.5 * d_unit^T H~ d_unit.
      - KFAC: exact closed form at any size (kfac_unit_scores).
      - Others on blocks <= explicit_max_params: one mvp per unit (exact).
      - Others on larger blocks: diagonal approximation (logged in the docstring only; no
        such method is run structured at scale in Exp 3).
    """
    from kfac_vs_hessian.curvature.kfac import KFACEstimator

    masks = {}
    for b in blocks:
        w = b.param.detach()
        est = estimators[b.name]
        n_units = b.shape[dim]
        unit_scores = torch.zeros(n_units, dtype=w.dtype, device=w.device)
        if isinstance(est, KFACEstimator) and est.A is not None and est.G is not None:
            unit_scores = kfac_unit_scores(est, w, dim=dim)
        elif b.numel <= explicit_max_params:
            for u in range(n_units):
                d = torch.zeros_like(w)
                if dim == 0:
                    d[u, :] = -w[u, :]
                else:
                    d[:, u] = -w[:, u]
                hd = est.mvp(d).to(w.dtype)
                unit_scores[u] = 0.5 * (d * hd).sum()
        else:
            s_mat = 0.5 * (w * w) * est.diag().to(w.device, w.dtype).abs()
            unit_scores = s_mat.sum(dim=1 if dim == 0 else 0)

        k = int(round(sparsity * n_units))
        keep_units = torch.ones(n_units, dtype=torch.bool, device=w.device)
        if k > 0:
            order = torch.argsort(unit_scores, descending=False)
            keep_units[order[:k]] = False
        if dim == 0:
            masks[b.name] = keep_units.unsqueeze(1).expand(b.shape)
        else:
            masks[b.name] = keep_units.unsqueeze(0).expand(b.shape)
    return masks
