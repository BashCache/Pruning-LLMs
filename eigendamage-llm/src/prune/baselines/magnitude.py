"""
magnitude.py — Magnitude-based pruning baseline.

Saliency: S_{mn} = |W_{mn}|
Simple, fast, no calibration data needed.
"""

from __future__ import annotations

import time
import torch
import torch.nn as nn


def prune_magnitude(
    model: nn.Module,
    sparsity: float,
    target_modules: list[nn.Module] | None = None,
    verbose: bool = True,
) -> dict:
    """
    Prune weights globally by magnitude (|W|), zeroing lowest-magnitude weights.

    No Hessian, no calibration data. Pure magnitude threshold.

    Args:
        model:          LM model (pruned in-place).
        sparsity:       Fraction of weights to zero out.
        target_modules: If given, only prune these modules. If None, all
                        nn.Linear modules in the model (excluding embed / head).
        verbose:        Logging.

    Returns:
        Metrics dict.
    """
    assert 0.0 < sparsity < 1.0

    start_time = time.time()

    if target_modules is None:
        target_modules = [m for m in model.modules() if isinstance(m, nn.Linear)]

    n_pruned_total = 0
    n_total = 0

    for mod in target_modules:
        W = mod.weight.data.float()
        S = W.abs()

        n_weights = W.numel()
        k_prune = int(n_weights * sparsity)
        flat_S = S.view(-1)
        threshold_val, _ = torch.kthvalue(flat_S, k_prune)
        prune_mask = flat_S <= threshold_val
        prune_mask = prune_mask.view(W.shape)

        W[prune_mask] = 0.0
        mod.weight.data = W.to(mod.weight.dtype)

        n_pruned_total += prune_mask.sum().item()
        n_total += n_weights

        if verbose:
            print(f"  [magnitude] {type(mod).__name__}: "
                  f"sparsity={prune_mask.float().mean().item():.3f}")

    elapsed = time.time() - start_time
    return {
        "method": "magnitude",
        "pruning_time_sec": elapsed,
        "peak_mem_gb": 0.0,
        "actual_sparsity": n_pruned_total / max(n_total, 1),
    }
