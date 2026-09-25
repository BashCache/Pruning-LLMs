"""
perplexity.py — Perplexity evaluation matching SparseGPT's eval.py protocol.

Protocol (sliding-window / non-overlapping stride, as in SparseGPT):
  - Tokenize the full eval set into a single flat tensor.
  - Split into non-overlapping chunks of `seqlen` tokens.
  - For each chunk, compute NLL of predicting each token given all preceding
    tokens in that chunk (standard LM evaluation).
  - Perplexity = exp(mean NLL).

This matches the protocol in SparseGPT/Wanda papers so numbers are
directly comparable.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
from torch import Tensor


@torch.no_grad()
def eval_perplexity(
    model: nn.Module,
    token_ids: Tensor,
    seqlen: int = 2048,
    dev: str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    Evaluate perplexity on a flat token-ID tensor.

    Args:
        model:     Pruned (or original) LM model.
        token_ids: LongTensor [1, total_tokens] (from eval_data.py loaders).
        seqlen:    Chunk size for non-overlapping evaluation.
        dev:       Device.
        verbose:   Print progress.

    Returns:
        Dict with "ppl" (float) and "nll" (float) keys.
    """
    model.eval()
    model = model.to(dev)

    use_cache = model.config.use_cache
    model.config.use_cache = False

    token_ids = token_ids.to(dev)
    n_tokens = token_ids.shape[1]
    n_chunks = n_tokens // seqlen

    if verbose:
        print(f"[perplexity] {n_chunks} chunks × {seqlen} tokens = {n_chunks * seqlen} total")

    loss_fn = nn.CrossEntropyLoss(reduction="mean")
    total_nll = 0.0
    start_time = time.time()

    for i in range(n_chunks):
        if verbose and i % 20 == 0:
            print(f"  Chunk {i+1}/{n_chunks}", flush=True)

        chunk = token_ids[:, i * seqlen : (i + 1) * seqlen]  # [1, seqlen]

        out = model(chunk)
        logits = out.logits  # [1, seqlen, vocab]

        # Predict token t from tokens 0..t-1
        # Shift: logits[:, :-1, :] predicts labels[:, 1:]
        shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.shape[-1])
        shift_labels = chunk[:, 1:].contiguous().view(-1)

        nll = loss_fn(shift_logits, shift_labels)
        total_nll += nll.item()

    avg_nll = total_nll / n_chunks
    ppl = math.exp(avg_nll)

    elapsed = time.time() - start_time
    model.config.use_cache = use_cache

    if verbose:
        print(f"[perplexity] PPL={ppl:.3f}, NLL={avg_nll:.4f}, Time={elapsed:.1f}s")

    return {"ppl": ppl, "nll": avg_nll, "eval_time_sec": elapsed}


def eval_perplexity_all_datasets(
    model: nn.Module,
    model_name: str,
    seqlen: int = 2048,
    dev: str = "cuda",
    cache_dir: str | None = None,
) -> dict:
    """
    Evaluate perplexity on all three standard datasets in one call.

    Returns dict with keys "wikitext2", "ptb", "c4" each mapping to
    {"ppl": float, "nll": float}.
    """
    from src.data.eval_data import get_wikitext2_eval, get_ptb_eval, get_c4_eval

    results = {}

    print("[perplexity] Evaluating on WikiText2...")
    wt2_ids = get_wikitext2_eval(model_name, seqlen=seqlen, cache_dir=cache_dir)
    results["wikitext2"] = eval_perplexity(model, wt2_ids, seqlen=seqlen, dev=dev)

    print("[perplexity] Evaluating on PTB...")
    ptb_ids = get_ptb_eval(model_name, seqlen=seqlen, cache_dir=cache_dir)
    results["ptb"] = eval_perplexity(model, ptb_ids, seqlen=seqlen, dev=dev)

    print("[perplexity] Evaluating on C4 (held-out)...")
    c4_ids = get_c4_eval(model_name, seqlen=seqlen, cache_dir=cache_dir)
    results["c4"] = eval_perplexity(model, c4_ids, seqlen=seqlen, dev=dev)

    return results
