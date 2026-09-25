"""
sparsegpt.py — SparseGPT baseline (Frantar & Alistarh 2023).

Reimplemented from scratch (not vendoring the original repo) to share the
same infrastructure as our method and isolate the saliency criterion as
the only variable.

Key differences from our method:
  - Saliency criterion: |W|² / H_ii  where H = 2 XXᵀ (input cross-correlation).
    Our method uses eigenbasis-informed saliency S_{mn} from K-FAC factors.
  - OBS compensation mechanism is IDENTICAL — this is an apples-to-apples
    comparison of saliency criteria only.

Reference: Frantar, Alistarh. "SparseGPT: Massive Language Models Can Be
Accurately Pruned in One-Shot." 2023. https://arxiv.org/abs/2301.00774
"""

from __future__ import annotations

import time
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


def prune_sparsegpt(
    model: nn.Module,
    calib_data: list[Tensor],
    sparsity: float,
    nm_n: Optional[int] = None,
    nm_m: Optional[int] = None,
    dev: str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    SparseGPT pruning: OBS with H = 2 XXᵀ saliency criterion.

    If nm_n and nm_m are provided, applies N:M semi-structured pruning.
    Otherwise, applies unstructured sparsity.

    Args:
        model:     LM model (pruned in-place).
        calib_data: List of [1, seqlen] calibration tensors.
        sparsity:  Target sparsity (for unstructured).
        nm_n, nm_m: N and M for N:M pruning (optional).
        dev:       Device.
        verbose:   Logging.

    Returns:
        Metrics dict.
    """
    start_time = time.time()
    torch.cuda.reset_peak_memory_stats(dev)
    model.eval()

    from src.kfac.hooks import get_decoder_layers, get_target_linears, _collect_layer0_inputs

    decoder_layers = get_decoder_layers(model)
    inps, kwargs_cache = _collect_layer0_inputs(model, calib_data, dev)

    n_pruned_total = 0
    n_total = 0

    for layer_idx, layer in enumerate(decoder_layers):
        if verbose:
            print(f"[sparsegpt] Layer {layer_idx+1}/{len(decoder_layers)}", flush=True)

        layer = layer.to(dev)
        target_mods = get_target_linears(layer)

        # Collect H = 2 XXᵀ for each module using forward hooks
        H_dict: dict[int, Tensor] = {id(m): None for m in target_mods}

        hooks = []
        def make_hook(mod_id, d_in):
            def hook(module, inputs, output):
                inp = inputs[0].detach().float()
                inp = inp.view(-1, inp.shape[-1])  # [N, d_in]
                H = 2.0 * inp.T @ inp              # [d_in, d_in]
                if H_dict[mod_id] is None:
                    H_dict[mod_id] = H
                else:
                    H_dict[mod_id] += H
            return hook
        for mod in target_mods:
            h = mod.register_forward_hook(make_hook(id(mod), mod.in_features))
            hooks.append(h)

        # Forward pass to collect H
        with torch.no_grad():
            for inp in inps:
                inp_dev = inp.to(dev)
                lkw = {k_: (v.to(dev) if isinstance(v, Tensor) else v)
                       for k_, v in kwargs_cache.items()}
                out = layer(inp_dev, **lkw)

        for h in hooks:
            h.remove()

        # Now prune each module using OBS with H = 2 XXᵀ
        for mod in target_mods:
            W = mod.weight.data.float()  # [d_out, d_in]
            H = H_dict.get(id(mod))

            if H is None or not H.isfinite().all():
                print(f"  [sparsegpt] WARNING: invalid H for {type(mod).__name__}, skipping.")
                continue

            # Normalise H by n_calibration_samples (already divided implicitly)
            H = H / len(calib_data)

            # Compute SparseGPT saliency: S_{mn} = W_{mn}² / H_nn
            H_diag = H.diagonal().clamp(min=1e-8)  # [d_in]
            S = W.pow(2) / H_diag.unsqueeze(0)     # [d_out, d_in]

            if nm_n is not None and nm_m is not None:
                prune_mask = _nm_mask(S, nm_n, nm_m)
            else:
                k_prune = int(W.numel() * sparsity)
                flat_S = S.view(-1)
                threshold_val, _ = torch.kthvalue(flat_S, k_prune)
                prune_mask = (flat_S <= threshold_val).view(W.shape)

            # OBS compensation using H = 2 XXᵀ Hessian
            W_pruned = _obs_sparsegpt(W, prune_mask, H, dev=dev)
            mod.weight.data = W_pruned.to(mod.weight.dtype)

            n_pruned_total += prune_mask.sum().item()
            n_total += W.numel()

            if verbose:
                print(f"  [{type(mod).__name__}] sparsity={prune_mask.float().mean():.3f}")

        # Feed actual outputs to next layer
        with torch.no_grad():
            new_inps = []
            for inp in inps:
                lkw = {k_: (v.to(dev) if isinstance(v, Tensor) else v)
                       for k_, v in kwargs_cache.items()}
                out = layer(inp.to(dev), **lkw)
                new_inps.append(out[0].cpu())
            inps = new_inps

        layer.cpu()
        torch.cuda.empty_cache()

    elapsed = time.time() - start_time
    peak_mem = torch.cuda.max_memory_allocated(dev) / 1e9

    return {
        "method": "sparsegpt",
        "pruning_time_sec": elapsed,
        "peak_mem_gb": peak_mem,
        "actual_sparsity": n_pruned_total / max(n_total, 1),
    }


# ---------------------------------------------------------------------------
# OBS compensation (SparseGPT-style, using H = 2 XXᵀ Hessian)
# ---------------------------------------------------------------------------

def _obs_sparsegpt(
    W: Tensor,
    prune_mask: Tensor,
    H: Tensor,
    dev: str = "cuda",
    block_size: int = 128,
) -> Tensor:
    """
    OBS sequential weight compensation using the full H = 2 XXᵀ Hessian.
    Identical algorithm to our _obs_compensation in unstructured.py, but
    uses H directly instead of the K-FAC reconstruction.
    """
    W = W.to(dev).float()
    H = H.to(dev).float()
    prune_mask = prune_mask.to(dev)

    # Add damping
    diag_mean = H.diagonal().mean().item()
    H.diagonal().add_(1e-6 * max(diag_mean, 1.0))

    try:
        L = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(L)
    except torch.linalg.LinAlgError:
        H.diagonal().add_(diag_mean * 0.1)
        try:
            L = torch.linalg.cholesky(H)
            H_inv = torch.cholesky_inverse(L)
        except torch.linalg.LinAlgError:
            return W

    W_out = W.clone()

    for block_start in range(0, W.shape[1], block_size):
        block_end = min(block_start + block_size, W.shape[1])

        for c in range(block_start, block_end):
            pruned_rows = prune_mask[:, c]
            if not pruned_rows.any():
                continue

            h_cc = H_inv[c, c].clamp(min=1e-10)
            w_pruned = W_out[:, c].clone()
            w_pruned[~pruned_rows] = 0.0

            corr_cols = H_inv[c, c + 1:] / h_cc
            W_out[:, c + 1:].sub_(torch.outer(w_pruned, corr_cols))

        W_out[:, block_start:block_end] *= (~prune_mask[:, block_start:block_end]).float()

    return W_out


def _nm_mask(S: Tensor, n: int, m: int) -> Tensor:
    """Create N:M pruning mask from saliency S."""
    d_out, d_in = S.shape
    S_blocks = S.view(d_out, d_in // m, m)
    _, topn_idx = S_blocks.topk(n, dim=-1)
    mask_blocks = torch.zeros_like(S_blocks, dtype=torch.bool)
    mask_blocks.scatter_(-1, topn_idx, True)
    return ~mask_blocks.view(d_out, d_in)  # True = pruned
