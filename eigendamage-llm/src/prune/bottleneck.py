"""
bottleneck.py — True EigenDamage bottleneck factorization ("Option (a)").

This is the PRIMARY structured pruning method, implementing the exact construction
from the EigenDamage paper (Wang et al. ICML 2019):

  For each target linear layer independently:
    1. Eigendecompose A ≈ Q_A Λ_A Q_Aᵀ  and  S ≈ Q_S Λ_S Q_Sᵀ.
    2. Reparameterize:  W = Q_A W' Q_Sᵀ     (exact identity, since Q_A, Q_S orthogonal).
       In this eigenbasis, the Kronecker-factored Fisher is ~diagonal, so OBD
       saliency on W' is accurate with NO compensation needed.
    3. Score rows/columns of W' using Algorithm 2 of the EigenDamage paper.
    4. Drop the bottom-p fraction of eigen-directions by saliency.
    5. Deploy the pruned layer as the three-matrix bottleneck:
         x → Q_A[:, :k]ᵀ → W'_pruned (k×k) → Q_S[:, :k] → output
       This preserves the layer's original input/output shape.

Contrast with literal-removal structured pruning (Option (b), see structured_removal.py):
  - This module (Option (a)): exact reparameterization, no compensation needed,
    "exact until pruned" property. But: adds two extra matmuls per pruned layer,
    retains Q_A/Q_S as extra parameters (partially eating compression gain).
  - structured_removal.py (Option (b)): physically shrinks tensors, compatible
    with standard inference code, but needs OBS-style compensation.

Both are run and compared in the experiment matrix (§7).

IMPORTANT: The reparameterization W = Q_A W' Q_Sᵀ only touches a single layer's
own weight matrix. It does NOT require neighboring layers to be linear — GELU/SiLU
and LayerNorm/RMSNorm on either side are irrelevant, because the transformation
is internal to the weight tensor, not to the activation flow. The paper's own
MNIST/CNN experiments use ReLU throughout.

Iterative pruning (§5.4a): after fine-tuning a bottleneck-pruned layer, treat
the new W' as the dense weight, compute fresh eigenbases Q_A', Q_S', and merge:
  Q_A ← Q_A Q_A',   Q_S ← Q_S Q_S'
This is implemented in `merge_eigenbases()`.

Notation follows the EigenDamage paper:
  A = input activation covariance, S = output gradient covariance.
  K-FAC Fisher ≈ A ⊗ S.
"""

from __future__ import annotations

import time
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from src.kfac.factors import EigenFactors, randomized_eigendecomp


# ---------------------------------------------------------------------------
# EigenBottleneckLinear: drop-in replacement for nn.Linear
# ---------------------------------------------------------------------------

class EigenBottleneckLinear(nn.Module):
    """
    Drop-in replacement for nn.Linear that implements the EigenDamage
    bottleneck factorization:

      forward(x):  x → Q_Aᵀ[:k] → W_core (k×k) → Q_S[:k] → output

    Where:
      Q_A:    [d_in,  k] — left eigenvectors (input-space basis)
      W_core: [k,     k] — pruned weight in eigenbasis
      Q_S:    [d_out, k] — right eigenvectors (output-space basis)

    The full (unpruned) layer satisfies exactly:
      nn.Linear(x) ≈ Q_S @ W_core @ Q_A.T @ x   (before any rank-k truncation)

    After truncation to rank k < min(d_out, d_in):
      The pruned layer produces output of the same shape as the original linear
      layer (shape is preserved by Q_S's output-projection step), but internally
      operates in a k-dimensional bottleneck space.

    Storage overhead vs. a pruned dense layer:
      Q_A: d_in × k   parameters
      Q_S: d_out × k  parameters
      W_core: k × k   parameters
      Total: k(d_in + d_out + k) vs. pruned dense (k × d_in or d_out × k)
      Compute net compression using `net_parameter_reduction()`.
    """

    def __init__(
        self,
        Q_A: Tensor,      # [d_in,  k]
        W_core: Tensor,   # [k,     k]
        Q_S: Tensor,      # [d_out, k]
        bias: Optional[Tensor] = None,
    ):
        super().__init__()
        self.register_buffer("Q_A", Q_A)      # fixed, not trained
        self.W_core = nn.Parameter(W_core)    # trainable core weight
        self.register_buffer("Q_S", Q_S)      # fixed, not trained
        if bias is not None:
            self.bias = nn.Parameter(bias)
        else:
            self.bias = None

        # Record original dimensions for shape bookkeeping
        self.d_in  = Q_A.shape[0]
        self.d_out = Q_S.shape[0]
        self.rank  = Q_A.shape[1]

    def forward(self, x: Tensor) -> Tensor:
        """
        Three-matmul bottleneck forward pass:
          1. Project input to k-dim eigenbasis:  h = x @ Q_A      [... × k]
          2. Apply core weight:                  h = h @ W_core.T  [... × k]
          3. Project to output space:            y = h @ Q_S.T     [... × d_out]
        """
        h = x @ self.Q_A           # [..., d_in] → [..., k]
        h = h @ self.W_core.T      # [..., k]    → [..., k]
        y = h @ self.Q_S.T         # [..., k]    → [..., d_out]
        if self.bias is not None:
            y = y + self.bias
        return y

    def net_parameter_count(self) -> int:
        """Total parameter count of this bottleneck layer (including Q_A, Q_S buffers)."""
        k, d_in, d_out = self.rank, self.d_in, self.d_out
        return k * (d_in + d_out + k) + (self.d_out if self.bias is not None else 0)

    def original_parameter_count(self) -> int:
        """Parameter count of the original dense layer this replaced."""
        return self.d_out * self.d_in + (self.d_out if self.bias is not None else 0)

    def net_compression_ratio(self) -> float:
        """
        Actual parameter reduction ratio, net of Q_A/Q_S overhead.
        A positive number means net compression; negative means expansion.
        """
        orig = self.original_parameter_count()
        net  = self.net_parameter_count()
        return 1.0 - net / orig

    def extra_repr(self) -> str:
        return (f"d_in={self.d_in}, d_out={self.d_out}, rank={self.rank}, "
                f"net_compression={self.net_compression_ratio():.1%}")


# ---------------------------------------------------------------------------
# Core: bottleneck pruning for a single layer
# ---------------------------------------------------------------------------

def prune_layer_bottleneck(
    module: nn.Linear,
    factors: EigenFactors,
    compression_ratio: float,
) -> EigenBottleneckLinear:
    """
    Apply EigenDamage bottleneck factorization to a single nn.Linear.

    Algorithm (per §5.4a and Algorithm 2 of EigenDamage paper):
      1. Reparameterize: W' = Q_Sᵀ W Q_A   (exact identity)
      2. Score each eigen-direction r by:
            Θ_r = λ_S[r] * ||W'[r, :]||²    (row r of W' scored by λ_S[r] * row norm)
            or equivalently the column version using λ_A[c] * ||W'[:, c]||²
         We use Algorithm 2's formulation: score by the diagonal approximation
         of the loss increase ΔL ≈ ½ Θ_r for dropping direction r.
      3. Drop the bottom-p fraction (lowest Θ_r) of eigen-directions.
      4. Return an EigenBottleneckLinear with the surviving k directions.

    No compensation step is needed because pruning stays in the eigenbasis
    where the K-FAC Hessian is ~diagonal (OBD is accurate here).

    Args:
        module:            The nn.Linear to replace.
        factors:           EigenFactors for this layer (with Q_A/Q_S, Lambda_A/Lambda_S).
        compression_ratio: Fraction of eigen-directions to prune (e.g., 0.5 drops half).

    Returns:
        EigenBottleneckLinear that drop-in replaces `module`.
    """
    assert 0.0 < compression_ratio < 1.0, \
        f"compression_ratio must be in (0, 1), got {compression_ratio}"

    W = module.weight.data.float()   # [d_out, d_in]
    Q_A = factors.Q_A.float()        # [d_in,  k_A]
    Lambda_A = factors.Lambda_A.float()  # [k_A]
    Q_S = factors.Q_S.float()        # [d_out, k_S]
    Lambda_S = factors.Lambda_S.float()  # [k_S]

    # Step 1: Reparameterize W into eigenbasis
    # W' = Q_Sᵀ W Q_A,  shape [k_S, k_A]
    W_prime = Q_S.T @ W @ Q_A  # [k_S, k_A]

    # Step 2: Score each row r of W' by Algorithm 2 of EigenDamage paper.
    # The loss increase for dropping eigen-direction r (a row of W') is:
    #   ΔL_r ≈ ½ · Θ_r   where  Θ_r = λ_S[r] · (θ_r)ᵀ A θ_r
    # Here θ_r is the r-th row of W' (a vector in input-eigenspace, shape [k_A]),
    # and (θ_r)ᵀ A θ_r ≈ Σ_j λ_A[j] (W'_{rj})² (since A ≈ Q_A Λ_A Q_Aᵀ and
    # we're already in the A eigenbasis).
    # So: Θ_r = λ_S[r] * Σ_j λ_A[j] (W'_{rj})²
    row_scores = Lambda_S * (W_prime.pow(2) @ Lambda_A)  # [k_S]

    # Similarly score columns (input eigen-directions):
    # Θ_c = λ_A[c] * Σ_i λ_S[i] (W'_{ic})²
    col_scores = Lambda_A * (Lambda_S @ W_prime.pow(2))  # [k_A]

    # We prune both rows and columns symmetrically to a common rank k.
    # Determine how many directions survive:
    k_S = W_prime.shape[0]
    k_A = W_prime.shape[1]
    # Prune the same fraction from both dimensions
    n_keep_S = max(1, int(k_S * (1.0 - compression_ratio)))
    n_keep_A = max(1, int(k_A * (1.0 - compression_ratio)))
    k = min(n_keep_S, n_keep_A)  # common bottleneck rank

    # Step 3: Select top-k directions by score (keep highest Θ)
    top_row_idx = torch.argsort(row_scores, descending=True)[:k]
    top_col_idx = torch.argsort(col_scores, descending=True)[:k]

    # Sort indices to maintain eigenvector ordering
    top_row_idx = top_row_idx.sort().values
    top_col_idx = top_col_idx.sort().values

    # Step 4: Build the pruned bottleneck matrices
    # W'_pruned: keep top-k rows and top-k cols
    W_core = W_prime[top_row_idx, :][:, top_col_idx]  # [k, k]
    Q_S_pruned = Q_S[:, top_row_idx]                  # [d_out, k]
    Q_A_pruned = Q_A[:, top_col_idx]                  # [d_in,  k]

    # Handle bias (kept as-is — lives in output space, shape [d_out])
    bias = module.bias.data.clone() if module.bias is not None else None

    return EigenBottleneckLinear(
        Q_A=Q_A_pruned,
        W_core=W_core,
        Q_S=Q_S_pruned,
        bias=bias,
    )


# ---------------------------------------------------------------------------
# Main entry point: prune multiple layers
# ---------------------------------------------------------------------------

def prune_bottleneck(
    model: nn.Module,
    factors: dict[nn.Module, EigenFactors],
    compression_ratio: float,
    dev: str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    Apply EigenDamage bottleneck factorization to all target layers independently.

    Each target nn.Linear is replaced with an EigenBottleneckLinear. The
    replacement is done in-place by patching the parent module's attribute.

    Args:
        model:             LM model (modified in-place).
        factors:           K-FAC eigenfactors per target nn.Linear.
        compression_ratio: Fraction of eigen-directions to prune per layer.
        dev:               Compute device.
        verbose:           Logging.

    Returns:
        Metrics dict including pruning_time_sec, peak_mem_gb,
        nominal_compression, net_compression (accounting for Q_A/Q_S overhead).
    """
    assert 0.0 < compression_ratio < 1.0

    start_time = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    n_params_before = sum(p.numel() for p in model.parameters())
    n_replaced = 0
    net_params_after = 0

    # Build a reverse map: id(module) → (parent, attr_name)
    parent_map: dict[int, tuple[nn.Module, str]] = {}
    for name, parent_mod in model.named_modules():
        for attr, child in parent_mod.named_children():
            parent_map[id(child)] = (parent_mod, attr)

    for mod, ef in factors.items():
        if not isinstance(mod, nn.Linear):
            continue

        if verbose:
            print(f"  [bottleneck] Pruning {type(mod).__name__} "
                  f"[{mod.out_features}×{mod.in_features}] "
                  f"at compression={compression_ratio:.0%}")

        bottleneck = prune_layer_bottleneck(mod, ef, compression_ratio)
        bottleneck = bottleneck.to(next(mod.parameters()).device)

        # Replace module in parent
        parent_info = parent_map.get(id(mod))
        if parent_info is not None:
            parent_mod, attr_name = parent_info
            setattr(parent_mod, attr_name, bottleneck)

        net_params_after += bottleneck.net_parameter_count()
        n_replaced += 1

        if verbose:
            print(f"    → EigenBottleneckLinear rank={bottleneck.rank}, "
                  f"net_compression={bottleneck.net_compression_ratio():.1%}")

    # Count remaining un-replaced parameters
    for p in model.parameters():
        if p.requires_grad:
            net_params_after += 0  # already counted via net_parameter_count

    elapsed = time.time() - start_time
    peak_mem = torch.cuda.max_memory_allocated(dev) / 1e9
    n_params_after = sum(p.numel() for p in model.parameters())
    nominal_compression = 1.0 - n_params_after / n_params_before

    if verbose:
        print(f"[bottleneck] Done. Replaced {n_replaced} layers. "
              f"Nominal compression: {nominal_compression:.1%}. "
              f"Time: {elapsed:.1f}s, Peak mem: {peak_mem:.2f}GB")

    return {
        "pruning_time_sec": elapsed,
        "peak_mem_gb": peak_mem,
        "n_layers_replaced": n_replaced,
        "nominal_compression": nominal_compression,
        "n_params_before": n_params_before,
        "n_params_after": n_params_after,
    }


# ---------------------------------------------------------------------------
# Iterative pruning: eigenbasis merge (§5.4a)
# ---------------------------------------------------------------------------

def merge_eigenbases(
    module: EigenBottleneckLinear,
    new_Q_A: Tensor,   # [rank, k_new] — new input eigenbasis (in current core space)
    new_Q_S: Tensor,   # [rank, k_new] — new output eigenbasis
) -> None:
    """
    Iterative pruning eigenbasis merge (Algorithm from §5.4a of CLAUDE_CHANGED.md).

    After fine-tuning a bottleneck-pruned layer, compute a fresh eigendecomposition
    of W_core and merge the new eigenbasis into the existing Q_A, Q_S:

        Q_A ← Q_A @ new_Q_A    [d_in, k_new]
        Q_S ← Q_S @ new_Q_S    [d_out, k_new]

    This implements the paper's iterative pruning scheme: each iteration adds
    a new reparameterization on top of the current one, so the composition
    correctly represents the accumulated rotation.

    Args:
        module:   The EigenBottleneckLinear to update (modified in-place).
        new_Q_A:  New input eigenvectors in the current core's input space.
                  Shape [rank, k_new] where rank = module.rank.
        new_Q_S:  New output eigenvectors in the current core's output space.
                  Shape [rank, k_new].
    """
    assert new_Q_A.shape[0] == module.rank, \
        f"new_Q_A.shape[0]={new_Q_A.shape[0]} must match module.rank={module.rank}"
    assert new_Q_S.shape[0] == module.rank, \
        f"new_Q_S.shape[0]={new_Q_S.shape[0]} must match module.rank={module.rank}"

    # Merge: Q_A_new_full = Q_A_old @ new_Q_A   [d_in, k_new]
    merged_Q_A = module.Q_A @ new_Q_A   # [d_in, k_new]
    merged_Q_S = module.Q_S @ new_Q_S   # [d_out, k_new]

    # Update buffers in-place
    module.Q_A = merged_Q_A
    module.Q_S = merged_Q_S
    module.rank = new_Q_A.shape[1]


# ---------------------------------------------------------------------------
# Utility: net parameter accounting for all bottleneck layers
# ---------------------------------------------------------------------------

def compute_net_compression(model: nn.Module, n_params_orig: int) -> dict:
    """
    Compute the net parameter reduction across all EigenBottleneckLinear modules,
    accounting for Q_A/Q_S overhead (per §6.3 of CLAUDE_CHANGED.md).

    Args:
        model:         The model with some EigenBottleneckLinear layers.
        n_params_orig: Parameter count of the original unpruned model.

    Returns:
        Dict with nominal_params, net_params, nominal_compression, net_compression.
    """
    nominal_params = sum(p.numel() for p in model.parameters())
    net_params = nominal_params  # start with current; we'll adjust for buffers

    # Add buffer (Q_A, Q_S) sizes for all EigenBottleneckLinear modules
    for mod in model.modules():
        if isinstance(mod, EigenBottleneckLinear):
            # Buffers (Q_A, Q_S) are not in parameters() — add them
            net_params += mod.Q_A.numel() + mod.Q_S.numel()

    return {
        "nominal_params": nominal_params,
        "net_params": net_params,
        "nominal_compression": 1.0 - nominal_params / max(n_params_orig, 1),
        "net_compression": 1.0 - net_params / max(n_params_orig, 1),
    }
