"""
wanda.py — Wanda pruning baseline (Sun et al. 2023).

Saliency: S_{mn} = |W_{mn}| * ||a_n||
where a_n is the n-th input activation vector across calibration data.
No Hessian or backward pass needed — activations only.

Reference: Sun, Liu, Bair, Kolter. "A Simple and Effective Pruning Approach
for Large Language Models." 2023.
"""

from __future__ import annotations

import math
import time
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


def prune_wanda(
    model: nn.Module,
    calib_data: list[Tensor],
    sparsity: float,
    dev: str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    Wanda pruning: saliency = |W| * ||activation||.

    Collects input activation norms for each target linear layer using
    forward hooks over the calibration data, then applies |W| * ||a||
    saliency thresholding.

    Args:
        model:      LM model (pruned in-place).
        calib_data: Calibration sequences (list of [1, seqlen] LongTensors).
        sparsity:   Target sparsity.
        dev:        Device.
        verbose:    Logging.

    Returns:
        Metrics dict.
    """
    assert 0.0 < sparsity < 1.0

    start_time = time.time()
    torch.cuda.reset_peak_memory_stats(dev)
    model.eval()

    from src.kfac.hooks import get_decoder_layers, get_target_linears

    # Collect all target modules
    target_mods: list[nn.Module] = []
    for layer in get_decoder_layers(model):
        target_mods.extend(get_target_linears(layer))

    # Accumulate activation norms: ||a_n||_2 per input feature
    # Shape: [n_samples * seqlen, d_in] → we want [d_in] norms
    act_norms: dict[int, Tensor] = {id(m): None for m in target_mods}

    hooks = []
    def make_hook(mod_id, d_in):
        def hook(module, inputs, output):
            inp = inputs[0].detach().float()
            inp = inp.view(-1, inp.shape[-1])  # [N, d_in]
            # Accumulate squared norms per input column
            norm_sq = (inp ** 2).sum(dim=0)   # [d_in]
            if act_norms[mod_id] is None:
                act_norms[mod_id] = norm_sq
            else:
                act_norms[mod_id] += norm_sq
        return hook

    for mod in target_mods:
        h = mod.register_forward_hook(make_hook(id(mod), mod.in_features))
        hooks.append(h)

    # Forward passes over calibration data (no backward needed)
    model = model.to(dev)
    with torch.no_grad():
        for inp in calib_data:
            model(inp.to(dev))

    for h in hooks:
        h.remove()

    # Convert accumulated squared norms to norms
    for mod_id in act_norms:
        if act_norms[mod_id] is not None:
            act_norms[mod_id] = act_norms[mod_id].sqrt()

    # Apply Wanda pruning
    n_pruned_total = 0
    n_total = 0

    for mod in target_mods:
        W = mod.weight.data.float()  # [d_out, d_in]
        a_norm = act_norms[id(mod)]  # [d_in]
        if a_norm is None:
            a_norm = torch.ones(W.shape[1], device=W.device)
        a_norm = a_norm.to(W.device)

        # Wanda saliency: |W_{mn}| * ||a_n||
        S = W.abs() * a_norm.unsqueeze(0)  # broadcast to [d_out, d_in]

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
            print(f"  [wanda] {type(mod).__name__}: "
                  f"sparsity={prune_mask.float().mean().item():.3f}")

    elapsed = time.time() - start_time
    peak_mem = torch.cuda.max_memory_allocated(dev) / 1e9

    return {
        "method": "wanda",
        "pruning_time_sec": elapsed,
        "peak_mem_gb": peak_mem,
        "actual_sparsity": n_pruned_total / max(n_total, 1),
    }
