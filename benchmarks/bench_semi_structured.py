"""
benchmarks/bench_semi_structured.py
====================================
Benchmark latency of Linear layers under three regimes:

  1. Dense          – original fp16 dense weights
  2. Semi-structured CUTLASS  – 2:4 sparsity via SparseSemiStructuredTensorCUTLASS
  3. Semi-structured cuSPARSELt – 2:4 sparsity via SparseSemiStructuredTensorCUSPARSELT
     (falls back gracefully if cuSPARSELt is not available)

The script can load:
  (a) A HuggingFace model directly (--model)
  (b) A model saved by the pruning pipeline in dense format (--model_dir)
      whose weights are then re-pruned to strict 2:4 pattern before benchmarking.

Usage
-----
# Benchmark LLaMA-2-7B from HF hub:
python benchmarks/bench_semi_structured.py \\
    --model meta-llama/Llama-2-7b-hf \\
    --dtype float16 --seq_len 512 --batch_size 1 \\
    --warmup 10 --repeats 50

# Benchmark a locally saved pruned model:
python benchmarks/bench_semi_structured.py \\
    --model_dir ./wanda_pruned \\
    --dtype float16 --seq_len 512
"""

import argparse
import copy
import gc
import logging
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

# Suppress the prototype UserWarning from PyTorch's semi-structured API
warnings.filterwarnings("ignore", category=UserWarning, module="torch.sparse")

from torch.sparse import (
    SparseSemiStructuredTensor,
    SparseSemiStructuredTensorCUTLASS,
    to_sparse_semi_structured,
)

try:
    from torch.sparse import SparseSemiStructuredTensorCUSPARSELT
    _CUSPARSELT_OK = True
except ImportError:
    _CUSPARSELT_OK = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LayerResult:
    name:       str
    shape:      Tuple[int, int]
    dense_ms:   float
    cutlass_ms: float
    cusparselt_ms: Optional[float]

    @property
    def cutlass_speedup(self) -> float:
        return self.dense_ms / self.cutlass_ms

    @property
    def cusparselt_speedup(self) -> Optional[float]:
        if self.cusparselt_ms is None:
            return None
        return self.dense_ms / self.cusparselt_ms


@dataclass
class BenchmarkConfig:
    seq_len:    int   = 512
    batch_size: int   = 1
    warmup:     int   = 10
    repeats:    int   = 50
    dtype:      str   = "float16"
    device:     str   = "cuda"


# ─────────────────────────────────────────────────────────────────────────────
# 2:4 sparsity enforcement
# ─────────────────────────────────────────────────────────────────────────────

def enforce_2_4_sparsity(weight: torch.Tensor) -> torch.Tensor:
    """
    Enforce strict 2:4 sparsity on a 2-D weight matrix by zeroing the two
    smallest-magnitude values in every consecutive group of 4 elements along
    the *column* (input-feature) dimension.

    This is the same pruning criterion used by NVIDIA's 2:4 sparse training.
    """
    assert weight.dim() == 2, "Only 2-D weight matrices supported."
    out_f, in_f = weight.shape
    w = weight.clone()

    # Pad in_f to a multiple of 4
    pad = (4 - in_f % 4) % 4
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))

    out_f, in_f_pad = w.shape
    w_4 = w.reshape(out_f, in_f_pad // 4, 4)          # (out, in/4, 4)
    magnitudes = w_4.abs()
    _, keep_idx = magnitudes.topk(2, dim=-1, largest=True, sorted=False)
    mask = torch.zeros_like(w_4, dtype=torch.bool)
    mask.scatter_(dim=-1, index=keep_idx, value=True)
    w_4 = w_4 * mask
    w = w_4.reshape(out_f, in_f_pad)

    if pad:
        w = w[:, :weight.shape[1]]
    return w


# ─────────────────────────────────────────────────────────────────────────────
# Latency measurement helpers
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _time_linear(
    weight: torch.Tensor,
    x:      torch.Tensor,
    warmup: int,
    repeats: int,
) -> float:
    """Run F.linear(x, weight) and return average latency in ms."""
    # warmup
    for _ in range(warmup):
        torch.nn.functional.linear(x, weight)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(repeats):
        torch.nn.functional.linear(x, weight)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeats * 1000.0


def benchmark_layer(
    name:   str,
    module: nn.Linear,
    cfg:    BenchmarkConfig,
) -> Optional[LayerResult]:
    """
    Benchmark one Linear layer in dense and semi-structured modes.
    Returns None if the layer cannot be converted (shape not multiple of 16/8).
    """
    dtype  = getattr(torch, cfg.dtype)
    device = cfg.device

    out_f, in_f = module.weight.shape
    # cuSPARSELt / CUTLASS require rows & cols to be multiples of 8/16
    if in_f % 16 != 0 or out_f % 16 != 0:
        logger.debug(f"  Skipping {name} ({out_f}×{in_f}) – not multiple of 16")
        return None

    # Input activation: (batch*seq, in_features)
    tokens = cfg.batch_size * cfg.seq_len
    x = torch.randn(tokens, in_f, dtype=dtype, device=device)

    # ── Dense ────────────────────────────────────────────────────────── #
    w_dense = module.weight.to(device=device, dtype=dtype)
    dense_ms = _time_linear(w_dense, x, cfg.warmup, cfg.repeats)

    # ── Enforce 2:4 sparsity (in fp16 for hardware path) ─────────────── #
    w_24 = enforce_2_4_sparsity(w_dense).to(dtype=dtype)

    # ── CUTLASS ──────────────────────────────────────────────────────── #
    SparseSemiStructuredTensor._FORCE_CUTLASS = True
    w_cutlass = to_sparse_semi_structured(w_24)
    cutlass_ms = _time_linear(w_cutlass, x, cfg.warmup, cfg.repeats)

    # ── cuSPARSELt ───────────────────────────────────────────────────── #
    cusparselt_ms = None
    if _CUSPARSELT_OK:
        try:
            SparseSemiStructuredTensor._FORCE_CUTLASS = False
            w_cusparselt = to_sparse_semi_structured(w_24)
            cusparselt_ms = _time_linear(w_cusparselt, x, cfg.warmup, cfg.repeats)
        except Exception as e:
            logger.debug(f"  cuSPARSELt failed for {name}: {e}")

    # Reset flag
    SparseSemiStructuredTensor._FORCE_CUTLASS = True

    return LayerResult(
        name          = name,
        shape         = (out_f, in_f),
        dense_ms      = dense_ms,
        cutlass_ms    = cutlass_ms,
        cusparselt_ms = cusparselt_ms,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_model(args) -> nn.Module:
    from transformers import AutoModelForCausalLM

    source = args.model_dir if args.model_dir else args.model
    logger.info(f"Loading model from: {source}")
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        torch_dtype=dtype,
        device_map="cpu",       # load to CPU first; we'll move layers to GPU individually
        trust_remote_code=True,
    )
    model.eval()
    logger.info(
        f"Model loaded — "
        f"{sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters"
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def print_results(results: List[LayerResult], cfg: BenchmarkConfig) -> None:
    has_csp = any(r.cusparselt_ms is not None for r in results)

    sep = "─" * (100 if has_csp else 78)
    hdr = (
        f"{'Layer':<55} {'Shape':>12}  {'Dense':>8}  "
        f"{'CUTLASS':>8}  {'Speedup':>7}"
    )
    if has_csp:
        hdr += f"  {'cuSPARSELt':>10}  {'Speedup':>7}"
    logger.info("")
    logger.info("=" * len(hdr))
    logger.info(
        f"Semi-structured 2:4 Latency Benchmark  |  "
        f"batch={cfg.batch_size}  seq_len={cfg.seq_len}  "
        f"dtype={cfg.dtype}  repeats={cfg.repeats}"
    )
    logger.info("=" * len(hdr))
    logger.info(hdr)
    logger.info(sep)

    for r in results:
        shape_str = f"{r.shape[0]}×{r.shape[1]}"
        row = (
            f"{r.name[-55:]:<55} {shape_str:>12}  "
            f"{r.dense_ms:>7.3f}ms  "
            f"{r.cutlass_ms:>7.3f}ms  "
            f"{r.cutlass_speedup:>6.2f}×"
        )
        if has_csp:
            if r.cusparselt_ms is not None:
                row += f"  {r.cusparselt_ms:>9.3f}ms  {r.cusparselt_speedup:>6.2f}×"
            else:
                row += f"  {'N/A':>10}  {'N/A':>7}"
        logger.info(row)

    logger.info(sep)

    # Aggregate summary (geometric mean of speedups)
    import math
    cutlass_speedups  = [r.cutlass_speedup for r in results]
    geo_cutlass = math.exp(sum(math.log(s) for s in cutlass_speedups) / len(cutlass_speedups))

    summary = f"  Geomean speedup — CUTLASS: {geo_cutlass:.2f}×"
    if has_csp:
        csp_speedups = [r.cusparselt_speedup for r in results if r.cusparselt_speedup is not None]
        if csp_speedups:
            geo_csp = math.exp(sum(math.log(s) for s in csp_speedups) / len(csp_speedups))
            summary += f"  |  cuSPARSELt: {geo_csp:.2f}×"
    logger.info(summary)
    logger.info("=" * len(hdr))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Benchmark 2:4 semi-structured sparsity latency vs dense."
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--model",
        help="HuggingFace model name or local path (e.g. meta-llama/Llama-2-7b-hf).",
    )
    src.add_argument(
        "--model_dir",
        help="Path to a pruned model saved by the pruning pipeline (dense format).",
    )
    p.add_argument("--dtype",      default="float16", choices=["float16", "bfloat16"])
    p.add_argument("--seq_len",    type=int, default=512)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--warmup",     type=int, default=10)
    p.add_argument("--repeats",    type=int, default=50)
    p.add_argument(
        "--max_layers",
        type=int,
        default=None,
        help="Benchmark only the first N eligible Linear layers (useful for quick tests).",
    )
    p.add_argument(
        "--filter",
        default=None,
        help="Only benchmark layers whose name contains this substring (e.g. 'q_proj').",
    )
    return p.parse_args()


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        logger.error("CUDA GPU required for semi-structured benchmarking. Exiting.")
        sys.exit(1)

    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"cuSPARSELt backend available: {_CUSPARSELT_OK}")

    cfg = BenchmarkConfig(
        seq_len    = args.seq_len,
        batch_size = args.batch_size,
        warmup     = args.warmup,
        repeats    = args.repeats,
        dtype      = args.dtype,
    )

    model = load_model(args)

    results: List[LayerResult] = []
    n_eligible = 0
    n_skipped  = 0

    logger.info("Benchmarking layers …")
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if args.filter and args.filter not in name:
            continue
        if args.max_layers is not None and n_eligible >= args.max_layers:
            break

        result = benchmark_layer(name, module, cfg)
        if result is None:
            n_skipped += 1
            continue

        n_eligible += 1
        results.append(result)
        logger.info(
            f"  [{n_eligible:>3}] {name[-45:]:<45}  "
            f"dense={result.dense_ms:.3f}ms  "
            f"CUTLASS={result.cutlass_ms:.3f}ms  "
            f"({result.cutlass_speedup:.2f}×)"
        )

    if not results:
        logger.warning("No eligible Linear layers found to benchmark.")
        sys.exit(0)

    logger.info(f"\nBenchmarked {len(results)} layers  |  skipped {n_skipped} (shape not ×16)")
    print_results(results, cfg)


if __name__ == "__main__":
    main()
