"""
unstructured.py — Unstructured and N:M semi-structured pruning with OBS-style compensation.

Pruning pipeline:
  1. Rank weights by eigenbasis-informed saliency (§5.3):
       score in eigenbasis → map decision back to original basis (see saliency.py).
  2. Zero out lowest-saliency weights up to target sparsity.
  3. Apply OBS-style sequential compensation: after zeroing each column's
     pruned weights, update remaining weights using the OBS closed-form
     correction. This closely follows SparseGPT's per-column update loop.

OBS compensation is needed here because pruning decisions are executed in the
original (correlated) weight basis. The eigenbasis saliency uses the diagonal
approximation (OBD), but compensation corrects for the off-diagonal terms.

OBS compensation math (per-column):
  Given the Hessian H = 2 XXᵀ (or our K-FAC proxy) and a set of pruned
  weights in column c, the optimal update to the remaining weights is:
      δw = -(w_p / H_pp) * H_:p
  where w_p is the pruned weight and H_pp is the diagonal element.
  This is the standard second-order weight update from Optimal Brain Surgeon
  (Hassibi & Stork 1993), applied column-by-column in SparseGPT's style.

The key difference from SparseGPT: we use our eigenbasis-informed saliency
scores to decide WHICH weights to prune, rather than SparseGPT's |W|²/H_ii
criterion. The compensation mechanism is identical.

Notation follows the EigenDamage paper:
  A = input activation covariance, S = output gradient covariance.
  K-FAC Fisher ≈ A ⊗ S, eigenbasis factors stored as EigenFactors.
"""

from __future__ import annotations

import math
import time
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from src.kfac.factors import EigenFactors
from src.kfac.saliency import compute_eigenbasis_saliency


# ---------------------------------------------------------------------------
# Main pruning entry points
# ---------------------------------------------------------------------------

def prune_unstructured(
    model: nn.Module,
    factors: dict[nn.Module, EigenFactors],
    sparsity: float,
    method: str = "eigenbasis",
    dev: str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    Prune all target layers to a global sparsity level using unstructured pruning.

    Args:
        model:    The LM model (pruned in-place).
        factors:  K-FAC eigenfactors per layer (from factors.py).
        sparsity: Fraction of weights to zero out (e.g., 0.5 for 50%).
        method:   "eigenbasis" (ours) or "sparsegpt" (OBS with H=2XXᵀ saliency).
        dev:      Compute device.
        verbose:  Print per-layer stats.

    Returns:
        Metrics dict with pruning_time_sec, peak_mem_gb, actual_sparsity.
    """
    assert 0.0 < sparsity < 1.0, f"Sparsity must be in (0, 1), got {sparsity}"
    start_time = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    n_pruned_total = 0
    n_total = 0

    for mod, ef in factors.items():
        W = mod.weight.data.float()
        S = _compute_saliency(W, ef, method)

        # Determine pruning mask: zero out lowest-saliency weights
        n_weights = W.numel()
        k_prune = int(n_weights * sparsity)
        flat_S = S.view(-1)
        threshold_val, _ = torch.kthvalue(flat_S, k_prune)
        prune_mask = flat_S <= threshold_val  # True = prune
        prune_mask = prune_mask.view(W.shape)

        if verbose:
            actual_sp = prune_mask.float().mean().item()
            print(f"  [{_mname(mod)}] sparsity={actual_sp:.3f} "
                  f"S_range=[{S.min():.3e}, {S.max():.3e}]")

        # Apply OBS-style compensation column by column
        W_pruned = _obs_compensation(W, prune_mask, ef, dev=dev)

        # Write back to model
        mod.weight.data = W_pruned.to(mod.weight.dtype)

        n_pruned_total += prune_mask.sum().item()
        n_total += n_weights

    elapsed = time.time() - start_time
    peak_mem = torch.cuda.max_memory_allocated(dev) / 1e9

    return {
        "pruning_time_sec": elapsed,
        "peak_mem_gb": peak_mem,
        "actual_sparsity": n_pruned_total / max(n_total, 1),
    }


def prune_nm_structured(
    model: nn.Module,
    factors: dict[nn.Module, EigenFactors],
    n: int = 2,
    m: int = 4,
    method: str = "eigenbasis",
    dev: str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    N:M semi-structured pruning (e.g., 2:4 for NVIDIA Ampere sparse tensor cores).

    For each contiguous block of M weights along a row, keep only the N
    with the highest saliency scores.

    Args:
        model:   LM model (pruned in-place).
        factors: K-FAC eigenfactors.
        n, m:    N:M ratio (default 2:4).
        method:  Saliency method.
        dev:     Device.
        verbose: Logging.

    Returns:
        Metrics dict.
    """
    start_time = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    for mod, ef in factors.items():
        W = mod.weight.data.float()  # [d_out, d_in]
        S = _compute_saliency(W, ef, method)  # [d_out, d_in]

        d_out, d_in = W.shape
        assert d_in % m == 0, (
            f"Input dim {d_in} must be divisible by M={m} for N:M pruning. "
            f"Module: {type(mod).__name__}"
        )

        # Reshape into blocks of size M along the input dimension
        W_blocks = W.view(d_out, d_in // m, m)     # [d_out, d_in/m, m]
        S_blocks = S.view(d_out, d_in // m, m)

        # Within each block, keep the N highest-saliency weights
        _, topn_idx = S_blocks.topk(n, dim=-1)     # [d_out, d_in/m, n]
        mask_blocks = torch.zeros_like(W_blocks, dtype=torch.bool)
        mask_blocks.scatter_(-1, topn_idx, True)   # True = keep

        # Apply mask
        W_pruned = W_blocks * mask_blocks.float()
        W_pruned = W_pruned.view(d_out, d_in)

        # OBS compensation on the N:M masked weights
        prune_mask = ~mask_blocks.view(d_out, d_in)  # True = pruned
        W_pruned_compensated = _obs_compensation(W_pruned, prune_mask, ef, dev=dev)

        mod.weight.data = W_pruned_compensated.to(mod.weight.dtype)
        if verbose:
            sp = prune_mask.float().mean().item()
            print(f"  [{_mname(mod)}] N:M={n}:{m} sparsity={sp:.3f}")

    elapsed = time.time() - start_time
    peak_mem = torch.cuda.max_memory_allocated(dev) / 1e9
    return {"pruning_time_sec": elapsed, "peak_mem_gb": peak_mem}


# ---------------------------------------------------------------------------
# OBS-style sequential weight compensation
# ---------------------------------------------------------------------------

def _obs_compensation(
    W: Tensor,
    prune_mask: Tensor,
    ef: EigenFactors,
    dev: str = "cuda",
    block_size: int = 128,
) -> Tensor:
    """
    Apply OBS-style sequential weight compensation after pruning.

    Implements the per-column update loop from SparseGPT (Frantar & Alistarh 2023),
    adapted to use our K-FAC-based Hessian proxy instead of H = 2XXᵀ.

    Algorithm (per-column, left to right):
      For each column c:
        1. Prune: zero out W[prune_mask[:, c], c].
        2. Compute the OBS correction for remaining columns c' > c:
           δW[:, c'] -= (W_pruned[:, c] / H_cc) * H_c_remaining
        3. Update the Cholesky factor of H for numerical stability.

    Hessian proxy: we use the diagonal K-FAC Hessian approximation
    H_diag[i,j] ≈ Lambda_S[i] * Lambda_A[j] as a per-weight damped Hessian
    (stored in EigenFactors.H_diag_approx). For the full OBS sequential update,
    we use the input-activation covariance A (scaled by 2) as the column-space
    Hessian: H ≈ 2 * A (matches SparseGPT for the column update, since the
    output Hessian S factors out per-row).

    Args:
        W:          Weight matrix [d_out, d_in] (already with pruned positions zeroed).
        prune_mask: Boolean mask [d_out, d_in], True = pruned.
        ef:         EigenFactors for this layer.
        dev:        Device for computation.
        block_size: Column block size for batched Cholesky updates.

    Returns:
        W_compensated: Updated weight matrix [d_out, d_in] with OBS corrections.
    """
    W = W.to(dev).float()
    prune_mask = prune_mask.to(dev)

    d_out, d_in = W.shape

    # Build H from K-FAC factor A: H ≈ 2 * A_full (SparseGPT approach)
    # Q_A @ diag(Lambda_A) @ Q_Aᵀ reconstructs the approximate full A
    Q_A = ef.Q_A.to(dev).float()          # [d_in, k]
    Lam_A = ef.Lambda_A.to(dev).float()   # [k]

    # Reconstruct approximate A (low-rank + damping)
    H = 2.0 * (Q_A * Lam_A.unsqueeze(0)) @ Q_A.T   # [d_in, d_in]

    # Ensure positive diagonal (add small damping for numerical stability)
    diag_mean = H.diagonal().mean().item()
    H.diagonal().add_(1e-6 * diag_mean)

    # Cholesky factorization for efficient sequential updates
    try:
        L = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(L)  # [d_in, d_in]
    except torch.linalg.LinAlgError:
        # H is not PD — add more damping and retry
        H.diagonal().add_(diag_mean * 0.1)
        try:
            L = torch.linalg.cholesky(H)
            H_inv = torch.cholesky_inverse(L)
        except torch.linalg.LinAlgError:
            # Fallback: skip compensation for this layer
            print(f"  [obs_compensation] WARNING: Hessian not PD, skipping compensation.")
            return W

    W_out = W.clone()

    # Process columns left to right, in blocks for efficiency
    for block_start in range(0, d_in, block_size):
        block_end = min(block_start + block_size, d_in)

        for c in range(block_start, block_end):
            # Get pruned indices in this column
            pruned_rows = prune_mask[:, c]
            if not pruned_rows.any():
                continue

            # OBS correction: δW[:, c+1:] -= (w_pruned / h_cc) * H_inv[c, c+1:]
            h_cc = H_inv[c, c].clamp(min=1e-10)
            w_pruned = W_out[:, c].clone()
            w_pruned[~pruned_rows] = 0.0  # only pruned positions contribute

            # Correction vector [d_in - c - 1]
            corr_cols = H_inv[c, c + 1:] / h_cc  # [d_in - c - 1]

            # Update all remaining columns
            # δW[:, c+1:] -= w_pruned.unsqueeze(1) * corr_cols.unsqueeze(0)
            W_out[:, c + 1:].sub_(
                torch.outer(w_pruned, corr_cols)
            )

        # Apply pruning mask for this block
        W_out[:, block_start:block_end] *= (~prune_mask[:, block_start:block_end]).float()

    return W_out


# ---------------------------------------------------------------------------
# Saliency dispatch
# ---------------------------------------------------------------------------

def _compute_saliency(
    W: Tensor,
    ef: EigenFactors,
    method: str,
) -> Tensor:
    """
    Compute saliency scores based on the specified method.

    Args:
        W:      Weight matrix [d_out, d_in].
        ef:     EigenFactors for this layer.
        method: "eigenbasis" | "magnitude" | "wanda_proxy".

    Returns:
        S: Saliency matrix [d_out, d_in].
    """
    if method == "eigenbasis":
        return compute_eigenbasis_saliency(W, ef)
    elif method == "magnitude":
        return W.abs()
    else:
        raise ValueError(f"Unknown saliency method '{method}'. "
                         "Use 'eigenbasis' or 'magnitude'.")


def _mname(mod: nn.Module) -> str:
    return type(mod).__name__
