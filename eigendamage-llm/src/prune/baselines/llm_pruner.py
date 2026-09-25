"""
llm_pruner.py — LLM-Pruner structured baseline (Ma et al. NeurIPS 2023).

Implements Taylor-based grouped importance scoring using the SAME dependency
graph as our eigenbasis-grouped structured pruner. This isolates the saliency
criterion as the only variable between the two methods.

Saliency per group: Taylor expansion of loss w.r.t. group weights.
  s_g = Σ_{(m,n) ∈ g} |∂L/∂W_{mn}| * |W_{mn}|   (first-order Taylor)

Reference: Ma, Fang, Wang. "LLM-Pruner: On the Structural Pruning of Large
Language Models." NeurIPS 2023.

NOTE: We reimplement the Taylor scorer (not the original repo) to share the
dependency_graph.py infrastructure. The grouped importance formula is
equivalent to LLM-Pruner's per-group Taylor score.
"""

from __future__ import annotations

import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def prune_llm_pruner(
    model: nn.Module,
    calib_data: list[Tensor],
    compression_ratio: float,
    target_ffn: bool = True,
    target_attn: bool = True,
    dev: str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    LLM-Pruner baseline: structured pruning via Taylor-based group importance.

    Uses the shared dependency_graph.py for group definition and removal,
    so this is comparable to our eigenbasis-grouped method on the same groups.

    Args:
        model:             LM model (pruned in-place).
        calib_data:        List of [1, seqlen] calibration tensors.
        compression_ratio: Target fraction of parameters to remove.
        target_ffn:        Include FFN neuron groups.
        target_attn:       Include attention head groups.
        dev:               Device.
        verbose:           Logging.

    Returns:
        Metrics dict.
    """
    start_time = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    from src.prune.dependency_graph import (
        build_dependency_map, count_parameters, remove_groups
    )
    from src.prune.structured import _select_groups_to_remove

    # 1. Compute gradients for Taylor importance
    if verbose:
        print("[llm_pruner] Computing Taylor gradients over calibration data...")
    _accumulate_taylor_gradients(model, calib_data, dev)

    # 2. Build dependency map
    all_groups = build_dependency_map(model)
    if not target_ffn:
        all_groups = [g for g in all_groups if g.group_type != "ffn_neuron"]
    if not target_attn:
        all_groups = [g for g in all_groups if g.group_type != "attn_head"]

    # 3. Score groups by Taylor importance
    for group in all_groups:
        group.saliency = _taylor_group_saliency(group)

    # 4. Select and remove groups
    n_params_before = count_parameters(model)
    target_params = int(n_params_before * (1 - compression_ratio))
    groups_to_remove = _select_groups_to_remove(all_groups, model, target_params, verbose)

    remove_groups(model, groups_to_remove, verbose=verbose)

    # 5. Zero out gradients to free memory
    for p in model.parameters():
        p.grad = None

    elapsed = time.time() - start_time
    peak_mem = torch.cuda.max_memory_allocated(dev) / 1e9
    n_params_after = count_parameters(model)
    actual_compression = 1.0 - n_params_after / n_params_before

    if verbose:
        print(f"[llm_pruner] Done. Compression: {actual_compression:.1%}, "
              f"Time: {elapsed:.1f}s, Peak mem: {peak_mem:.2f}GB")

    return {
        "method": "llm_pruner",
        "pruning_time_sec": elapsed,
        "peak_mem_gb": peak_mem,
        "actual_compression": actual_compression,
        "n_params_before": n_params_before,
        "n_params_after": n_params_after,
    }


# ---------------------------------------------------------------------------
# Taylor gradient accumulation
# ---------------------------------------------------------------------------

def _accumulate_taylor_gradients(
    model: nn.Module,
    calib_data: list[Tensor],
    dev: str,
) -> None:
    """
    Backprop through the model over calibration data to accumulate gradients
    for Taylor importance estimation.

    Uses cross-entropy loss with pseudo-labels sampled from the model's own
    softmax (empirical Fisher, consistent with our K-FAC approach).
    Gradients are accumulated in param.grad fields.
    """
    model = model.to(dev)
    model.eval()

    # Ensure grads are zeroed
    for p in model.parameters():
        p.grad = None

    for seq_idx, inp in enumerate(calib_data):
        inp = inp.to(dev)

        with torch.enable_grad():
            out = model(inp)
            logits = out.logits  # [1, seq, vocab]

            # Empirical Fisher: sample pseudo-label from softmax
            probs = torch.softmax(logits[:, :-1, :].detach(), dim=-1)
            pseudo_labels = torch.multinomial(
                probs.view(-1, probs.shape[-1]), num_samples=1
            ).view(1, -1)

            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                pseudo_labels.reshape(-1),
            )
            loss.backward()

    # Normalise gradients by number of samples
    for p in model.parameters():
        if p.grad is not None:
            p.grad.div_(len(calib_data))


def _taylor_group_saliency(group) -> float:
    """
    First-order Taylor importance for a group:
      s_g = Σ |g_{mn}| * |W_{mn}|  for (m,n) in group.

    Uses the accumulated .grad attribute on each module's weight.
    """
    total = 0.0
    for ws in group.slices:
        W = ws.module.weight.data.float()
        g = ws.module.weight.grad
        if g is None:
            continue
        g = g.float()
        if ws.axis == 0:
            total += (W[ws.indices, :].abs() * g[ws.indices, :].abs()).sum().item()
        else:
            total += (W[:, ws.indices].abs() * g[:, ws.indices].abs()).sum().item()
    return total
