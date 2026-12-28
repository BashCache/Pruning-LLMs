"""
EigenDamage: Structured pruning in the KFAC eigenbasis (Wang et al. ICML 2019).

For each Linear layer W in R^{d_out x d_in} with KFAC factors A, G:
  1. Eigendecompose A = Q_A diag(lam_A) Q_A^T,  G = Q_G diag(lam_G) Q_G^T.
  2. Rotate weights into eigenbasis: W' = Q_G^T W Q_A.
  3. Score each eigen-direction using Algorithm 2 / eigenbasis OBD saliency.
  4. Prune bottom `sparsity` fraction of eigen-directions (zeroing in eigenbasis,
     then projecting back W_pruned = Q_G W'_pruned Q_A^T for in-place evaluation
     or deploying bottleneck factors).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch

from kfac_vs_hessian.curvature.base import BlockSpec
from kfac_vs_hessian.curvature.kfac import KFACEstimator


def eigendamage_structured_prune(
    blocks: List[BlockSpec],
    kfac_estimators: Dict[str, KFACEstimator],
    sparsity: float,
    mode: str = "bottleneck",
    return_projectors: bool = False,
):
    """
    Apply EigenDamage structured pruning in the KFAC eigenbasis in place on each block.

    mode == 'bottleneck':
      Keeps rank k = max(1, round((1 - sparsity) * min(d_out, d_in))) eigen-pairs
      scored by sum of eigenbasis Fisher saliency along both axes (Algorithm 2).
      Reconstructs W_pruned = Q_G[:, keep_g] @ W'[keep_g][:, keep_a] @ Q_A[:, keep_a]^T
      so original Linear shapes are preserved seamlessly during evaluation, while
      reporting the true bottleneck parameter reduction ratio.
    mode == 'eigenbasis_row':
      Prunes rows in the output eigenbasis Q_G using Theta_r = lam_G[r] * ||W'[r, :]||^2
      (scaled by lam_A).
    """
    stats: Dict[str, Dict[str, float]] = {}
    projectors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for b in blocks:
            est = kfac_estimators[b.name]
            Q_A, lam_A, Q_G, lam_G = est.eigendecomposition()
            W = b.param.detach()
            dtype = W.dtype
            device = W.device

            Q_A = Q_A.to(device=device, dtype=dtype)
            Q_G = Q_G.to(device=device, dtype=dtype)
            lam_A = lam_A.to(device=device, dtype=dtype)
            lam_G = lam_G.to(device=device, dtype=dtype)

            # Rotate to eigenbasis
            W_prime = Q_G.t() @ W @ Q_A  # (d_out, d_in)
            lam_outer = torch.outer(lam_G, lam_A)
            # Eigenbasis OBD saliency matrix S'_{ij} = 0.5 * lam_G[i] * lam_A[j] * W'_{ij}^2
            S_prime = 0.5 * lam_outer * (W_prime * W_prime)

            d_out, d_in = W.shape
            if mode == "eigenbasis_row":
                row_scores = S_prime.sum(dim=1)
                n_keep = max(1, int(round((1.0 - sparsity) * d_out)))
                keep_idx = torch.argsort(row_scores, descending=True)[:n_keep]
                W_p = torch.zeros_like(W_prime)
                W_p[keep_idx, :] = W_prime[keep_idx, :]
                W_new = Q_G @ W_p @ Q_A.t()
                kept_params = n_keep * d_in
                Q_G_k = Q_G[:, keep_idx]
                Q_A_k = Q_A
            else:
                # Truncate both eigenbases symmetrically to rank k (bottleneck).
                # Match the parameter budget, not the rank. W_new = Q_G_k W_core Q_A_k^T has
                # no nonlinearity inside, so (Q_G_k W_core) folds into one d_out x k factor:
                # storage is k*(d_out + d_in) (the k*k core is not extra). k is rounded DOWN so
                # the budget (1 - sparsity) * d_out * d_in is never exceeded; the achieved
                # compression is reported in net_compression and used as Exp 3's x-axis.
                max_rank = min(d_out, d_in)
                k_real = (1.0 - sparsity) * d_out * d_in / float(d_in + d_out)
                k = max(1, min(max_rank, int(math.floor(k_real + 1e-9))))
                row_scores = S_prime.sum(dim=1)
                col_scores = S_prime.sum(dim=0)
                keep_g = torch.argsort(row_scores, descending=True)[: min(k, d_out)]
                keep_a = torch.argsort(col_scores, descending=True)[: min(k, d_in)]
                Q_G_k = Q_G[:, keep_g]
                Q_A_k = Q_A[:, keep_a]
                W_core = W_prime[keep_g][:, keep_a]
                W_new = Q_G_k @ W_core @ Q_A_k.t()
                kept_params = k * (d_in + d_out)

            b.param.copy_(W_new)
            orig_params = d_out * d_in
            stats[b.name] = {
                "orig_params": float(orig_params),
                "effective_params": float(kept_params),
                "net_compression": float(1.0 - kept_params / max(orig_params, 1)),
            }
            if return_projectors:
                projectors[b.name] = (Q_G_k.detach(), Q_A_k.detach())
    if return_projectors:
        return stats, projectors
    return stats
