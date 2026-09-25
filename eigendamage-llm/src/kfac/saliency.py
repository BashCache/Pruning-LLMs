"""
saliency.py — Eigenbasis saliency scoring for unstructured and literal-removal structured pruning.

Notation follows the EigenDamage paper (Wang et al. ICML 2019):
  - A = input activation covariance, eigendecomposed as A ≈ Q_A Λ_A Q_Aᵀ
  - S = output gradient covariance,  eigendecomposed as S ≈ Q_S Λ_S Q_Sᵀ
  - Reparameterization: W = Q_A W' Q_Sᵀ  (exact identity for orthogonal Q_A, Q_S)
  - In the eigenbasis, the Kronecker-factored Fisher is ~diagonal:
      F ≈ diag(λ_S ⊗ λ_A)   (in the W' basis)

This module implements saliency for the TWO paths that prune in the original basis:

1. UNSTRUCTURED / N:M pruning (§5.3): score individual weights in the eigenbasis
   (where OBD's diagonal approximation is accurate), then map the decision back to
   the original weight basis. OBS-style compensation is applied after pruning
   because the correlated-basis pruning is no longer optimal without it.

2. LITERAL-REMOVAL STRUCTURED pruning / "Option (b)" (§5.4b): same scoring,
   but saliency is aggregated over a group (neuron/head) and the decision to
   remove a whole group is mapped back to the original basis, again requiring
   OBS-style compensation.

NOTE: The BOTTLENECK STRUCTURED pruning / "Option (a)" (§5.4a) uses a DIFFERENT
saliency (Algorithm 2 of the EigenDamage paper, Θ_r = S_ii (θ_r)ᵀ A θ_r) and
does NOT map back to the original basis — see prune/bottleneck.py for that path.

Key steps (unstructured / literal-removal):
1. Rotate weight matrix into eigenbasis:  W' = Q_Sᵀ W Q_A   (for scoring only)
2. Compute OBD saliency in eigenbasis:    s'_{ij} = ½ λ_S[i] λ_A[j] (W'_{ij})²
   (justified because the Kronecker-factored Fisher is ~diagonal in this basis)
3. Map saliency back to original basis:   S = Q_S S' Q_Aᵀ
   (distributes eigenbasis saliency contributions back to original-basis weights)

Correctness of step 3 is unit-tested in tests/test_basis_mapping.py.
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.kfac.factors import EigenFactors


# ---------------------------------------------------------------------------
# Core: eigenbasis saliency computation
# ---------------------------------------------------------------------------

def compute_eigenbasis_saliency(
    W: Tensor,
    factors: EigenFactors,
) -> Tensor:
    """
    Compute per-weight saliency scores using the K-FAC eigenbasis.

    Used for: unstructured pruning and literal-removal structured pruning
    (both of which must make decisions in the original weight basis).
    NOT used for the bottleneck structured variant — see bottleneck.py.

    Steps:
      1. W' = Q_Sᵀ W Q_A   — rotate to eigenbasis (for scoring only)
      2. S'_{ij} = ½ λ_S[i] λ_A[j] (W'_{ij})²  — OBD saliency in eigenbasis
      3. S = Q_S S' Q_Aᵀ   — map back to original basis

    Args:
        W:       Weight matrix of shape [d_out, d_in]. float32.
        factors: EigenFactors for this layer.

    Returns:
        S: Saliency matrix of shape [d_out, d_in], same shape as W.
           Higher values = more important, should NOT be pruned.

    NOTE on the pullback (step 3):
      The mapping S = Q_S S' Q_Aᵀ is a linear map of the saliency scores.
      It is NOT the inverse of the weight rotation — rather, it distributes
      the eigenbasis saliency contributions back to the original-basis weights
      in a consistent way. The unit test in test_basis_mapping.py verifies
      that this mapping is basis-consistent (i.e., pruning decisions are the
      same regardless of whether we work in the original or eigenbasis).
    """
    W = W.float()
    Q_A = factors.Q_A.to(W.device).float()        # [d_in,  k_A]
    Lambda_A = factors.Lambda_A.to(W.device).float()  # [k_A]
    Q_S = factors.Q_S.to(W.device).float()        # [d_out, k_S]
    Lambda_S = factors.Lambda_S.to(W.device).float()  # [k_S]

    # Step 1: Rotate W into eigenbasis
    # W' = Q_Sᵀ W Q_A,   shape [k_S, k_A]
    W_prime = Q_S.T @ W @ Q_A  # [k_S, k_A]

    # Step 2: Per-element OBD saliency in eigenbasis
    # s'_{ij} = ½ λ_S[i] λ_A[j] (W'_{ij})²
    # Build the outer product of eigenvalues: λ_S[:,None] * λ_A[None,:]
    Lambda_outer = Lambda_S.unsqueeze(1) * Lambda_A.unsqueeze(0)  # [k_S, k_A]
    S_prime = 0.5 * Lambda_outer * W_prime.pow(2)  # [k_S, k_A]

    # Step 3: Map saliency back to original basis
    # S = Q_S S' Q_Aᵀ,   shape [d_out, d_in]
    # This distributes the eigenbasis saliency into the original basis.
    # The result has the same shape as W and can be used directly for
    # weight-level pruning decisions.
    S = Q_S @ S_prime @ Q_A.T  # [d_out, d_in]

    # Saliency should be non-negative; small negatives can arise from
    # numerical issues in the rotation — clamp to 0.
    S = S.clamp(min=0.0)

    return S


# ---------------------------------------------------------------------------
# Structured saliency: aggregate over a neuron/head group
# ---------------------------------------------------------------------------

def compute_group_saliency(
    S: Tensor,
    row_slice: slice | None = None,
    col_slice: slice | None = None,
) -> float:
    """
    Aggregate saliency for a structured pruning group (neuron or attention head).
    Used only for the literal-removal structured variant (Option (b)).

    For FFN:
      - One unit = one intermediate neuron = one column of gate/up_proj
        (col_slice) or one row of down_proj (row_slice).
    For attention:
      - One unit = one head = a contiguous slice of rows/cols in Q/K/V/O proj.

    Args:
        S:          Full saliency matrix [d_out, d_in].
        row_slice:  Row indices for this group (or None to use all rows).
        col_slice:  Col indices for this group (or None to use all cols).

    Returns:
        Scalar saliency score for the group.
    """
    if row_slice is not None and col_slice is not None:
        return S[row_slice, col_slice].sum().item()
    elif row_slice is not None:
        return S[row_slice, :].sum().item()
    elif col_slice is not None:
        return S[:, col_slice].sum().item()
    else:
        return S.sum().item()


# ---------------------------------------------------------------------------
# Convenience: compute saliency for all target layers at once
# ---------------------------------------------------------------------------

def compute_all_saliencies(
    model: "nn.Module",
    factors: dict["nn.Module", EigenFactors],
) -> dict["nn.Module", Tensor]:
    """
    Compute per-weight saliency tensors for all layers with K-FAC factors.
    Used for unstructured and literal-removal structured pruning paths.

    Args:
        model:   The LM (in original-basis parameterization).
        factors: Dict mapping nn.Linear → EigenFactors.

    Returns:
        Dict mapping nn.Linear → saliency Tensor of shape [d_out, d_in].
    """
    saliencies = {}
    for mod, ef in factors.items():
        W = mod.weight.data.float()
        S = compute_eigenbasis_saliency(W, ef)
        saliencies[mod] = S
    return saliencies
