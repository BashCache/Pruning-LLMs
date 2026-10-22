#!/usr/bin/env python3
"""
Evaluate a pruned diffusion model against its dense baseline.

Measures five hardware-efficiency axes:
  1. Parameter reduction   (total params, nonzero params, sparsity, size in MB)
  2. FLOPs reduction       (effective nonzero FLOPs + dense matrix FLOPs)
  3. Latency reduction     (wall-clock forward-pass, CUDA-synchronised)
  4. Throughput speedup    (tokens/sec at various batch sizes)
  5. Peak memory reduction (max GPU memory allocated during inference)

Usage
-----
python evaluate_pruned_diffusion.py \\
    --baseline  GSAI-ML/LLaDA-8B-Instruct \\
    --pruned    ./llada_pruned \\
    --output    ./eval_results \\
    --seq_len   128 \\
    --device    cuda \\
    --dtype     bfloat16

The script produces:
  - A detailed JSON report   (<output>/efficiency_report.json)
  - A Markdown summary table (<output>/efficiency_report.md)
  - Console output with the delta comparison
"""

import argparse
import gc
import json
import logging
import math
import os
import random
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer

# ── Make sure project root is on sys.path ──────────────────────────────── #
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.model_utils import _llada_compat_patches, _resolve_model_class

logger = logging.getLogger(__name__)


# ======================================================================== #
#  Data-classes for structured results                                      #
# ======================================================================== #

@dataclass
class ParamMetrics:
    """Parameter-count metrics."""
    total_params:          int   = 0
    nonzero_params:        int   = 0
    pruned_params:         int   = 0
    sparsity:              float = 0.0   # fraction of zeros
    model_size_mb:         float = 0.0
    nonzero_model_size_mb: float = 0.0


@dataclass
class FLOPMetrics:
    """FLOPs estimate (forward pass only)."""
    total_flops:           int = 0   # Effective non-zero FLOPs
    dense_flops:           int = 0   # Dense theoretical FLOPs (ignoring zero weights)
    linear_flops:          int = 0   # Effective Linear FLOPs
    dense_linear_flops:    int = 0   # Dense Linear FLOPs
    conv_flops:            int = 0
    num_linear_layers:     int = 0
    num_conv_layers:       int = 0


@dataclass
class LatencyMetrics:
    """Forward-pass latency statistics in milliseconds."""
    mean_ms:     float = 0.0
    std_ms:      float = 0.0
    min_ms:      float = 0.0
    max_ms:      float = 0.0
    median_ms:   float = 0.0
    warmup_runs: int   = 0
    timed_runs:  int   = 0


@dataclass
class ThroughputMetrics:
    """Throughput in tokens/sec at various batch sizes."""
    batch_results: Dict[int, float] = field(default_factory=dict)  # {batch_size: tok/s}
    peak_throughput_tok_per_sec: float = 0.0
    peak_batch_size:            int   = 0


@dataclass
class MemoryMetrics:
    """Peak GPU memory during inference."""
    peak_allocated_mb:  float = 0.0
    peak_reserved_mb:   float = 0.0
    model_footprint_mb: float = 0.0


@dataclass
class ModelReport:
    """Full efficiency report for one model."""
    model_path:  str               = ""
    params:      ParamMetrics      = field(default_factory=ParamMetrics)
    flops:       FLOPMetrics       = field(default_factory=FLOPMetrics)
    latency:     LatencyMetrics    = field(default_factory=LatencyMetrics)
    throughput:  ThroughputMetrics = field(default_factory=ThroughputMetrics)
    memory:      MemoryMetrics     = field(default_factory=MemoryMetrics)


@dataclass
class DeltaReport:
    """Relative change:  (baseline - pruned) / baseline * 100 (positive = pruned is better)."""
    param_reduction_pct:       float = 0.0   # positive = fewer total params
    nonzero_reduction_pct:     float = 0.0   # positive = fewer nonzero params
    model_size_reduction_pct:  float = 0.0
    flops_reduction_pct:       float = 0.0   # Effective FLOPs reduction
    dense_flops_reduction_pct: float = 0.0   # Dense FLOPs reduction (structural slicing)
    latency_reduction_pct:     float = 0.0   # positive = faster
    throughput_speedup_x:      float = 0.0   # e.g. 1.25 = 25% faster
    peak_mem_reduction_pct:    float = 0.0   # positive = less memory


# ======================================================================== #
#  CUDA and Measurement helpers                                             #
# ======================================================================== #

def _is_cuda(device: str) -> bool:
    """Check if device is CUDA-capable and available."""
    return str(device).startswith("cuda") and torch.cuda.is_available()


def _cuda_sync(device: str) -> None:
    """Synchronize CUDA if running on CUDA."""
    if _is_cuda(device):
        try:
            dev_target = device if ":" in device else None
            torch.cuda.synchronize(dev_target)
        except Exception:
            torch.cuda.synchronize()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _count_params(model: nn.Module) -> ParamMetrics:
    total = 0
    nonzero = 0
    total_bytes = 0
    nonzero_bytes = 0
    for p in model.parameters():
        n = p.numel()
        elem_sz = p.element_size()
        nz = p.count_nonzero().item()
        total += n
        nonzero += nz
        total_bytes += n * elem_sz
        nonzero_bytes += nz * elem_sz
    pruned = total - nonzero
    sparsity = pruned / total if total > 0 else 0.0
    return ParamMetrics(
        total_params=total,
        nonzero_params=nonzero,
        pruned_params=pruned,
        sparsity=sparsity,
        model_size_mb=total_bytes / (1024 ** 2),
        nonzero_model_size_mb=nonzero_bytes / (1024 ** 2),
    )


def _estimate_flops(model: nn.Module, seq_len: int) -> FLOPMetrics:
    """
    Estimate forward-pass FLOPs.
    Computes both:
      - dense_linear_flops: based on module input/output dimensions (2 * in * out * seq_len)
      - effective_linear_flops: based on active non-zero weights (2 * nonzero * seq_len)
        This correctly accounts for masked sparse weights.
    Conv1d: 2 * in_channels * out_channels * kernel_size * output_length
    Conv2d: 2 * in_channels * out_channels * k_h * k_w * output_h * output_w
    """
    dense_linear_flops = 0
    effective_linear_flops = 0
    conv_flops = 0
    n_linear = 0
    n_conv = 0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            dense = 2 * m.in_features * m.out_features * seq_len
            dense_linear_flops += dense
            if hasattr(m, "weight") and m.weight is not None:
                nz = m.weight.count_nonzero().item()
                effective_linear_flops += 2 * nz * seq_len
            else:
                effective_linear_flops += dense
            n_linear += 1
        elif isinstance(m, nn.Conv1d):
            out_len = max(1, seq_len - m.kernel_size[0] + 1)
            c_flops = 2 * m.in_channels * m.out_channels * m.kernel_size[0] * out_len
            conv_flops += c_flops
            n_conv += 1
        elif isinstance(m, nn.Conv2d):
            k = m.kernel_size[0] * m.kernel_size[1]
            c_flops = 2 * m.in_channels * m.out_channels * k * seq_len
            conv_flops += c_flops
            n_conv += 1

    return FLOPMetrics(
        total_flops=effective_linear_flops + conv_flops,
        dense_flops=dense_linear_flops + conv_flops,
        linear_flops=effective_linear_flops,
        dense_linear_flops=dense_linear_flops,
        conv_flops=conv_flops,
        num_linear_layers=n_linear,
        num_conv_layers=n_conv,
    )


def _get_dummy_input(model: nn.Module, seq_len: int, batch_size: int, device: str) -> torch.Tensor:
    """Create a dummy token-id tensor appropriate for the model's vocabulary."""
    vocab_size = None
    if hasattr(model, "config"):
        vocab_size = getattr(model.config, "vocab_size", None)
    if vocab_size is None:
        for m in model.modules():
            if isinstance(m, nn.Embedding):
                vocab_size = m.num_embeddings
                break
    vocab_size = vocab_size or 32000
    return torch.randint(0, vocab_size, (batch_size, seq_len), device=device)


def _measure_latency(
    model: nn.Module,
    seq_len: int,
    device: str,
    warmup: int = 5,
    repeats: int = 30,
) -> LatencyMetrics:
    """CUDA-synchronised latency measurement with statistics."""
    dummy = _get_dummy_input(model, seq_len, batch_size=1, device=device)
    model.eval()

    timings: List[float] = []
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
            _cuda_sync(device)

        for _ in range(repeats):
            _cuda_sync(device)
            t0 = time.perf_counter()
            _ = model(dummy)
            _cuda_sync(device)
            t1 = time.perf_counter()
            timings.append((t1 - t0) * 1000.0)

    arr = np.array(timings)
    return LatencyMetrics(
        mean_ms=float(arr.mean()),
        std_ms=float(arr.std()),
        min_ms=float(arr.min()),
        max_ms=float(arr.max()),
        median_ms=float(np.median(arr)),
        warmup_runs=warmup,
        timed_runs=repeats,
    )


def _measure_throughput(
    model: nn.Module,
    seq_len: int,
    device: str,
    batch_sizes: List[int] = None,
    warmup: int = 3,
    repeats: int = 10,
) -> ThroughputMetrics:
    """Tokens/sec at several batch sizes; picks the peak."""
    if batch_sizes is None:
        batch_sizes = [1, 2, 4, 8]

    model.eval()
    results: Dict[int, float] = {}
    peak_tps = 0.0
    peak_bs = 0

    for bs in batch_sizes:
        try:
            dummy = _get_dummy_input(model, seq_len, batch_size=bs, device=device)
            with torch.no_grad():
                for _ in range(warmup):
                    _ = model(dummy)
                    _cuda_sync(device)

                _cuda_sync(device)
                t0 = time.perf_counter()
                for _ in range(repeats):
                    _ = model(dummy)
                _cuda_sync(device)
                t1 = time.perf_counter()

            total_tokens = bs * seq_len * repeats
            elapsed = t1 - t0
            tps = total_tokens / elapsed if elapsed > 0 else 0.0
            results[bs] = tps
            if tps > peak_tps:
                peak_tps = tps
                peak_bs = bs
        except RuntimeError as e:
            logger.warning(f"Batch size {bs} failed (likely OOM): {e}")
            if _is_cuda(device):
                torch.cuda.empty_cache()
            break

    return ThroughputMetrics(
        batch_results=results,
        peak_throughput_tok_per_sec=peak_tps,
        peak_batch_size=peak_bs,
    )


def _measure_memory(
    model: nn.Module,
    seq_len: int,
    device: str,
    batch_size: int = 1,
    repeats: int = 5,
) -> MemoryMetrics:
    """Peak GPU memory during inference."""
    model.eval()

    model_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    model_mb = model_bytes / (1024 ** 2)

    if not _is_cuda(device):
        return MemoryMetrics(model_footprint_mb=model_mb)

    dummy = _get_dummy_input(model, seq_len, batch_size=batch_size, device=device)
    gc.collect()
    torch.cuda.empty_cache()
    dev_target = device if ":" in device else None
    try:
        torch.cuda.reset_peak_memory_stats(dev_target)
    except Exception:
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for _ in range(repeats):
            _ = model(dummy)
            _cuda_sync(device)

    mem = MemoryMetrics(
        peak_allocated_mb=torch.cuda.max_memory_allocated(dev_target) / (1024 ** 2),
        peak_reserved_mb=torch.cuda.max_memory_reserved(dev_target) / (1024 ** 2),
        model_footprint_mb=model_mb,
    )
    return mem


# ======================================================================== #
#  Model Loader                                                             #
# ======================================================================== #

def load_model_for_eval(
    model_path: str,
    device: str,
    dtype: str,
    trust_remote_code: bool = True,
    fallback_tokenizer_path: Optional[str] = None,
) -> Tuple[nn.Module, Optional[Any]]:
    """
    Load a model and optional tokenizer for efficiency benchmarking.
    Tolerates missing tokenizer files in pruned checkpoint directories.
    Applies LLaDA / Dream dynamic module compatibility shims.
    """
    _llada_compat_patches(model_path)
    torch_dtype = getattr(torch, dtype, torch.bfloat16)

    # 1. Try to load tokenizer (non-fatal if missing)
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
        )
    except Exception as e_tok:
        if fallback_tokenizer_path:
            logger.info(
                f"Tokenizer not found in '{model_path}' ({e_tok}); "
                f"falling back to '{fallback_tokenizer_path}'"
            )
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    fallback_tokenizer_path,
                    trust_remote_code=trust_remote_code,
                )
            except Exception as e_fb:
                logger.debug(f"Fallback tokenizer load failed: {e_fb}")
        else:
            logger.info(
                f"No tokenizer found in '{model_path}' (optional for forward-pass benchmarking)"
            )

    if tokenizer is not None and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Load model
    logger.info(f"Loading model from '{model_path}' ({dtype}) on {device} ...")
    model_cls = _resolve_model_class(model_path, trust_remote_code=trust_remote_code)

    try:
        model = model_cls.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=device,
            trust_remote_code=trust_remote_code,
        )
    except Exception as e:
        logger.warning(
            f"from_pretrained with device_map='{device}' encountered: {e}. "
            f"Attempting standard load followed by .to('{device}')..."
        )
        model = model_cls.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        )
        model.to(device)

    if not hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    model.eval()
    logger.info(
        f"Model loaded. Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B"
    )
    return model, tokenizer


# ======================================================================== #
#  Full model evaluation                                                    #
# ======================================================================== #

def evaluate_model(
    model_path: str,
    seq_len: int,
    device: str,
    dtype: str,
    trust_remote_code: bool,
    batch_sizes: List[int],
    latency_warmup: int,
    latency_repeats: int,
    throughput_warmup: int,
    throughput_repeats: int,
    memory_batch_size: int,
    fallback_tokenizer_path: Optional[str] = None,
) -> Tuple[ModelReport, nn.Module]:
    """Load a model and collect all efficiency metrics."""
    logger.info(f"Evaluating model checkpoint: {model_path}")
    model, tokenizer = load_model_for_eval(
        model_path=model_path,
        device=device,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        fallback_tokenizer_path=fallback_tokenizer_path,
    )

    report = ModelReport(model_path=model_path)

    # 1. Parameters
    logger.info("  Measuring parameter counts ...")
    report.params = _count_params(model)

    # 2. FLOPs
    logger.info("  Estimating FLOPs ...")
    report.flops = _estimate_flops(model, seq_len)

    # 3. Latency
    logger.info(f"  Measuring latency (warmup={latency_warmup}, repeats={latency_repeats}) ...")
    report.latency = _measure_latency(model, seq_len, device,
                                       warmup=latency_warmup, repeats=latency_repeats)

    # 4. Throughput
    logger.info(f"  Measuring throughput (batch_sizes={batch_sizes}) ...")
    report.throughput = _measure_throughput(model, seq_len, device,
                                            batch_sizes=batch_sizes,
                                            warmup=throughput_warmup,
                                            repeats=throughput_repeats)

    # 5. Peak memory
    logger.info("  Measuring peak memory ...")
    report.memory = _measure_memory(model, seq_len, device,
                                     batch_size=memory_batch_size)

    return report, model


def compute_delta(baseline: ModelReport, pruned: ModelReport) -> DeltaReport:
    """Compute relative improvements (positive = pruned is better)."""
    def safe_pct(base_val, pruned_val):
        if base_val == 0:
            return 0.0
        return (base_val - pruned_val) / base_val * 100.0

    return DeltaReport(
        param_reduction_pct=safe_pct(baseline.params.total_params,
                                      pruned.params.total_params),
        nonzero_reduction_pct=safe_pct(baseline.params.nonzero_params,
                                        pruned.params.nonzero_params),
        model_size_reduction_pct=safe_pct(baseline.params.model_size_mb,
                                           pruned.params.model_size_mb),
        flops_reduction_pct=safe_pct(baseline.flops.total_flops,
                                      pruned.flops.total_flops),
        dense_flops_reduction_pct=safe_pct(baseline.flops.dense_flops,
                                            pruned.flops.dense_flops),
        latency_reduction_pct=safe_pct(baseline.latency.mean_ms,
                                        pruned.latency.mean_ms),
        throughput_speedup_x=(
            pruned.throughput.peak_throughput_tok_per_sec
            / baseline.throughput.peak_throughput_tok_per_sec
            if baseline.throughput.peak_throughput_tok_per_sec > 0
            else 0.0
        ),
        peak_mem_reduction_pct=safe_pct(baseline.memory.peak_allocated_mb,
                                         pruned.memory.peak_allocated_mb),
    )


# ======================================================================== #
#  Reporting                                                                #
# ======================================================================== #

def _format_num(n: int) -> str:
    """Human-readable large numbers: 1_234_567_890 -> 1.23B"""
    if abs(n) >= 1e9:
        return f"{n / 1e9:.2f}B"
    if abs(n) >= 1e6:
        return f"{n / 1e6:.2f}M"
    if abs(n) >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def print_report(
    baseline: ModelReport,
    pruned: ModelReport,
    delta: DeltaReport,
) -> str:
    """Pretty-print the comparison and return the string."""
    lines: List[str] = []
    w = 82
    sep = "=" * w

    lines.append("")
    lines.append(sep)
    lines.append("  PRUNED DIFFUSION MODEL — EFFICIENCY EVALUATION REPORT")
    lines.append(sep)
    lines.append(f"  Baseline : {baseline.model_path}")
    lines.append(f"  Pruned   : {pruned.model_path}")
    lines.append(sep)

    # ── 1. Parameters ─────────────────────────────────────────────────── #
    lines.append("")
    lines.append("  ╔══ 1. PARAMETER REDUCTION " + "═" * (w - 29) + "╗")
    lines.append(f"  ║  {'Metric':<34s} {'Baseline':>14s} {'Pruned':>14s} {'Δ':>12s} ║")
    lines.append(f"  ║  {'─' * 34} {'─' * 14} {'─' * 14} {'─' * 12} ║")
    lines.append(f"  ║  {'Total params':<34s} {_format_num(baseline.params.total_params):>14s} {_format_num(pruned.params.total_params):>14s} {delta.param_reduction_pct:>+11.2f}% ║")
    lines.append(f"  ║  {'Nonzero params':<34s} {_format_num(baseline.params.nonzero_params):>14s} {_format_num(pruned.params.nonzero_params):>14s} {delta.nonzero_reduction_pct:>+11.2f}% ║")
    lines.append(f"  ║  {'Pruned (zero) params':<34s} {_format_num(baseline.params.pruned_params):>14s} {_format_num(pruned.params.pruned_params):>14s} {'':>12s} ║")
    lines.append(f"  ║  {'Sparsity':<34s} {baseline.params.sparsity:>13.2%}  {pruned.params.sparsity:>13.2%}  {'':>12s} ║")
    lines.append(f"  ║  {'Model size (MB)':<34s} {baseline.params.model_size_mb:>14.1f} {pruned.params.model_size_mb:>14.1f} {delta.model_size_reduction_pct:>+11.2f}% ║")
    lines.append("  ╚" + "═" * (w - 4) + "╝")

    # ── 2. FLOPs ──────────────────────────────────────────────────────── #
    lines.append("")
    lines.append("  ╔══ 2. FLOPs REDUCTION " + "═" * (w - 25) + "╗")
    lines.append(f"  ║  {'Metric':<34s} {'Baseline':>14s} {'Pruned':>14s} {'Δ':>12s} ║")
    lines.append(f"  ║  {'─' * 34} {'─' * 14} {'─' * 14} {'─' * 12} ║")
    lines.append(f"  ║  {'Effective FLOPs (nonzero)':<34s} {_format_num(baseline.flops.total_flops):>14s} {_format_num(pruned.flops.total_flops):>14s} {delta.flops_reduction_pct:>+11.2f}% ║")
    lines.append(f"  ║  {'Dense FLOPs (matrix dim)':<34s} {_format_num(baseline.flops.dense_flops):>14s} {_format_num(pruned.flops.dense_flops):>14s} {delta.dense_flops_reduction_pct:>+11.2f}% ║")
    lines.append(f"  ║  {'Effective Linear FLOPs':<34s} {_format_num(baseline.flops.linear_flops):>14s} {_format_num(pruned.flops.linear_flops):>14s} {'':>12s} ║")
    lines.append(f"  ║  {'# Linear layers':<34s} {baseline.flops.num_linear_layers:>14d} {pruned.flops.num_linear_layers:>14d} {'':>12s} ║")
    lines.append("  ╚" + "═" * (w - 4) + "╝")

    # ── 3. Latency ────────────────────────────────────────────────────── #
    lines.append("")
    lines.append("  ╔══ 3. LATENCY REDUCTION " + "═" * (w - 27) + "╗")
    lines.append(f"  ║  {'Metric':<34s} {'Baseline':>14s} {'Pruned':>14s} {'Δ':>12s} ║")
    lines.append(f"  ║  {'─' * 34} {'─' * 14} {'─' * 14} {'─' * 12} ║")
    lines.append(f"  ║  {'Mean latency (ms)':<34s} {baseline.latency.mean_ms:>14.2f} {pruned.latency.mean_ms:>14.2f} {delta.latency_reduction_pct:>+11.2f}% ║")
    lines.append(f"  ║  {'Std (ms)':<34s} {baseline.latency.std_ms:>14.2f} {pruned.latency.std_ms:>14.2f} {'':>12s} ║")
    lines.append(f"  ║  {'Min (ms)':<34s} {baseline.latency.min_ms:>14.2f} {pruned.latency.min_ms:>14.2f} {'':>12s} ║")
    lines.append(f"  ║  {'Max (ms)':<34s} {baseline.latency.max_ms:>14.2f} {pruned.latency.max_ms:>14.2f} {'':>12s} ║")
    lines.append(f"  ║  {'Median (ms)':<34s} {baseline.latency.median_ms:>14.2f} {pruned.latency.median_ms:>14.2f} {'':>12s} ║")
    lines.append("  ╚" + "═" * (w - 4) + "╝")

    # ── 4. Throughput ─────────────────────────────────────────────────── #
    lines.append("")
    lines.append("  ╔══ 4. THROUGHPUT SPEEDUP " + "═" * (w - 28) + "╗")
    lines.append(f"  ║  {'Metric':<34s} {'Baseline':>14s} {'Pruned':>14s} {'Δ':>12s} ║")
    lines.append(f"  ║  {'─' * 34} {'─' * 14} {'─' * 14} {'─' * 12} ║")
    lines.append(f"  ║  {'Peak throughput (tok/s)':<34s} {baseline.throughput.peak_throughput_tok_per_sec:>14.1f} {pruned.throughput.peak_throughput_tok_per_sec:>14.1f} {delta.throughput_speedup_x:>10.2f}x  ║")
    lines.append(f"  ║  {'Peak batch size':<34s} {baseline.throughput.peak_batch_size:>14d} {pruned.throughput.peak_batch_size:>14d} {'':>12s} ║")

    all_bs = sorted(set(list(baseline.throughput.batch_results.keys())
                       + list(pruned.throughput.batch_results.keys())))
    for bs in all_bs:
        b_val = baseline.throughput.batch_results.get(bs, 0.0)
        p_val = pruned.throughput.batch_results.get(bs, 0.0)
        speedup = p_val / b_val if b_val > 0 else 0.0
        lines.append(f"  ║    batch_size={bs:<3d} (tok/s)          {b_val:>14.1f} {p_val:>14.1f} {speedup:>10.2f}x  ║")
    lines.append("  ╚" + "═" * (w - 4) + "╝")

    # ── 5. Memory ─────────────────────────────────────────────────────── #
    lines.append("")
    lines.append("  ╔══ 5. PEAK MEMORY REDUCTION " + "═" * (w - 31) + "╗")
    lines.append(f"  ║  {'Metric':<34s} {'Baseline':>14s} {'Pruned':>14s} {'Δ':>12s} ║")
    lines.append(f"  ║  {'─' * 34} {'─' * 14} {'─' * 14} {'─' * 12} ║")
    lines.append(f"  ║  {'Peak allocated (MB)':<34s} {baseline.memory.peak_allocated_mb:>14.1f} {pruned.memory.peak_allocated_mb:>14.1f} {delta.peak_mem_reduction_pct:>+11.2f}% ║")
    lines.append(f"  ║  {'Peak reserved (MB)':<34s} {baseline.memory.peak_reserved_mb:>14.1f} {pruned.memory.peak_reserved_mb:>14.1f} {'':>12s} ║")
    lines.append(f"  ║  {'Model footprint (MB)':<34s} {baseline.memory.model_footprint_mb:>14.1f} {pruned.memory.model_footprint_mb:>14.1f} {'':>12s} ║")
    lines.append("  ╚" + "═" * (w - 4) + "╝")

    # ── Summary box ───────────────────────────────────────────────────── #
    lines.append("")
    lines.append(sep)
    lines.append("  SUMMARY")
    lines.append(sep)
    lines.append(f"    Parameter reduction (dense)   : {delta.param_reduction_pct:+.2f}%")
    lines.append(f"    Nonzero parameter reduction   : {delta.nonzero_reduction_pct:+.2f}%")
    lines.append(f"    Effective FLOPs reduction     : {delta.flops_reduction_pct:+.2f}%")
    lines.append(f"    Dense FLOPs reduction         : {delta.dense_flops_reduction_pct:+.2f}%")
    lines.append(f"    Latency reduction             : {delta.latency_reduction_pct:+.2f}%")
    lines.append(f"    Throughput speedup            : {delta.throughput_speedup_x:.2f}x")
    lines.append(f"    Peak memory reduction         : {delta.peak_mem_reduction_pct:+.2f}%")
    lines.append(f"    Pruned model sparsity         : {pruned.params.sparsity:.2%}")
    lines.append(sep)
    lines.append("  Note: For masked sparse models (weight tensors with zeroed elements),")
    lines.append("  standard PyTorch dense cuBLAS GEMM computes over zeros, so wall-clock")
    lines.append("  latency/throughput speedup requires physical matrix slicing (e.g., via")
    lines.append("  compare_pruning_strategies.py) or 2:4 sparse tensor cores.")
    lines.append(sep)
    lines.append("")

    return "\n".join(lines)


def save_json_report(
    baseline: ModelReport,
    pruned: ModelReport,
    delta: DeltaReport,
    output_path: str,
) -> None:
    """Write the full report as a JSON file."""
    report = {
        "baseline": asdict(baseline),
        "pruned":   asdict(pruned),
        "delta":    asdict(delta),
    }
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"JSON report saved to {output_path}")


def save_markdown_report(
    baseline: ModelReport,
    pruned: ModelReport,
    delta: DeltaReport,
    output_path: str,
) -> None:
    """Write a Markdown summary table."""
    lines = [
        "# Pruned Diffusion Model — Efficiency Evaluation Report",
        "",
        f"**Baseline**: `{baseline.model_path}`  ",
        f"**Pruned**: `{pruned.model_path}`",
        "",
        "## Summary",
        "",
        "| Metric | Baseline | Pruned | Delta |",
        "|---|---|---|---|",
        f"| Total params | {_format_num(baseline.params.total_params)} | {_format_num(pruned.params.total_params)} | {delta.param_reduction_pct:+.2f}% |",
        f"| Nonzero params | {_format_num(baseline.params.nonzero_params)} | {_format_num(pruned.params.nonzero_params)} | {delta.nonzero_reduction_pct:+.2f}% |",
        f"| Model size (MB) | {baseline.params.model_size_mb:.1f} | {pruned.params.model_size_mb:.1f} | {delta.model_size_reduction_pct:+.2f}% |",
        f"| Effective FLOPs | {_format_num(baseline.flops.total_flops)} | {_format_num(pruned.flops.total_flops)} | {delta.flops_reduction_pct:+.2f}% |",
        f"| Dense FLOPs | {_format_num(baseline.flops.dense_flops)} | {_format_num(pruned.flops.dense_flops)} | {delta.dense_flops_reduction_pct:+.2f}% |",
        f"| Mean latency (ms) | {baseline.latency.mean_ms:.2f} | {pruned.latency.mean_ms:.2f} | {delta.latency_reduction_pct:+.2f}% |",
        f"| Peak throughput (tok/s) | {baseline.throughput.peak_throughput_tok_per_sec:.1f} | {pruned.throughput.peak_throughput_tok_per_sec:.1f} | {delta.throughput_speedup_x:.2f}x |",
        f"| Peak GPU memory (MB) | {baseline.memory.peak_allocated_mb:.1f} | {pruned.memory.peak_allocated_mb:.1f} | {delta.peak_mem_reduction_pct:+.2f}% |",
        f"| Pruned model sparsity | — | {pruned.params.sparsity:.2%} | — |",
        "",
        "> **Note on Sparsity vs Wall-Clock Speedup**: For masked sparse models (weight tensors with zeroed elements), standard dense cuBLAS GEMM computes over zeros. Realized wall-clock latency/throughput speedups require physical matrix shrinking or hardware sparse tensor cores.",
        "",
        "## Throughput by Batch Size",
        "",
        "| Batch Size | Baseline (tok/s) | Pruned (tok/s) | Speedup |",
        "|---|---|---|---|",
    ]
    all_bs = sorted(set(list(baseline.throughput.batch_results.keys())
                       + list(pruned.throughput.batch_results.keys())))
    for bs in all_bs:
        b_val = baseline.throughput.batch_results.get(bs, 0.0)
        p_val = pruned.throughput.batch_results.get(bs, 0.0)
        speedup = p_val / b_val if b_val > 0 else 0.0
        lines.append(f"| {bs} | {b_val:.1f} | {p_val:.1f} | {speedup:.2f}x |")

    lines.extend([
        "",
        "## Latency Distribution",
        "",
        "| Statistic | Baseline (ms) | Pruned (ms) |",
        "|---|---|---|",
        f"| Mean | {baseline.latency.mean_ms:.2f} | {pruned.latency.mean_ms:.2f} |",
        f"| Std  | {baseline.latency.std_ms:.2f} | {pruned.latency.std_ms:.2f} |",
        f"| Min  | {baseline.latency.min_ms:.2f} | {pruned.latency.min_ms:.2f} |",
        f"| Max  | {baseline.latency.max_ms:.2f} | {pruned.latency.max_ms:.2f} |",
        f"| Median | {baseline.latency.median_ms:.2f} | {pruned.latency.median_ms:.2f} |",
        "",
    ])

    text = "\n".join(lines)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        f.write(text)
    logger.info(f"Markdown report saved to {output_path}")


# ======================================================================== #
#  CLI                                                                      #
# ======================================================================== #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Evaluate a pruned diffusion model against its dense baseline. "
            "Measures parameter reduction, FLOPs reduction, latency reduction, "
            "throughput speedup, and peak memory reduction."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Models ────────────────────────────────────────────────────────── #
    p.add_argument("--baseline", required=True, metavar="PATH_OR_HF_ID",
                   help="HuggingFace model id or local path to the DENSE baseline model.")
    p.add_argument("--pruned", required=True, metavar="PATH_OR_HF_ID",
                   help="Local path or HF id for the PRUNED model checkpoint.")
    p.add_argument("--fallback_tokenizer", default=None, metavar="PATH_OR_HF_ID",
                   help="Optional tokenizer path if pruned checkpoint lacks tokenizer files.")

    # ── Output ────────────────────────────────────────────────────────── #
    p.add_argument("--output", default="./eval_results", metavar="DIR",
                   help="Directory to save JSON + Markdown reports.")

    # ── Benchmark settings ────────────────────────────────────────────── #
    p.add_argument("--seq_len", type=int, default=128,
                   help="Sequence length for dummy inputs during benchmarking.")
    p.add_argument("--device", default="cuda", type=str,
                   help="Device to run on (e.g. 'cuda', 'cuda:0', 'cuda:1', 'cpu').")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--trust_remote_code", action="store_true", default=True)

    # ── Latency ───────────────────────────────────────────────────────── #
    p.add_argument("--latency_warmup", type=int, default=5,
                   help="Number of warmup forward passes before timing latency.")
    p.add_argument("--latency_repeats", type=int, default=30,
                   help="Number of timed forward passes for latency measurement.")

    # ── Throughput ────────────────────────────────────────────────────── #
    p.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 2, 4, 8],
                   help="Batch sizes for throughput measurement.")
    p.add_argument("--throughput_warmup", type=int, default=3)
    p.add_argument("--throughput_repeats", type=int, default=10)

    # ── Memory ────────────────────────────────────────────────────────── #
    p.add_argument("--memory_batch_size", type=int, default=1,
                   help="Batch size for peak-memory measurement.")

    # ── Misc ──────────────────────────────────────────────────────────── #
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return p.parse_args()


# ======================================================================== #
#  Main                                                                     #
# ======================================================================== #

def main() -> None:
    args = parse_args()

    logging.basicConfig(
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=getattr(logging, args.log_level),
    )
    set_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        logger.error(
            "CUDA is requested (--device %s) but torch.cuda.is_available() is False in the current Python environment.\n"
            "If you are running on a machine with CUDA GPUs, ensure you run within the CUDA-enabled environment, e.g.:\n"
            "  conda activate /scratch/tris/df_prune_env\n"
            "  python evaluate_pruned_diffusion.py ...\n"
            "Or specify '--device cpu' to run benchmark on CPU.",
            args.device,
        )
        sys.exit(1)

    common_kwargs = dict(
        seq_len=args.seq_len,
        device=args.device,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        batch_sizes=args.batch_sizes,
        latency_warmup=args.latency_warmup,
        latency_repeats=args.latency_repeats,
        throughput_warmup=args.throughput_warmup,
        throughput_repeats=args.throughput_repeats,
        memory_batch_size=args.memory_batch_size,
    )

    fallback_tok = args.fallback_tokenizer or args.baseline

    # ── 1. Evaluate baseline ──────────────────────────────────────────── #
    logger.info("=" * 70)
    logger.info("  EVALUATING BASELINE MODEL")
    logger.info("=" * 70)
    baseline_report, baseline_model = evaluate_model(
        model_path=args.baseline,
        fallback_tokenizer_path=None,
        **common_kwargs,
    )
    # Free baseline to make room for pruned model
    del baseline_model
    gc.collect()
    if _is_cuda(args.device):
        torch.cuda.empty_cache()

    # ── 2. Evaluate pruned ────────────────────────────────────────────── #
    logger.info("=" * 70)
    logger.info("  EVALUATING PRUNED MODEL")
    logger.info("=" * 70)
    pruned_report, pruned_model = evaluate_model(
        model_path=args.pruned,
        fallback_tokenizer_path=fallback_tok,
        **common_kwargs,
    )
    del pruned_model
    gc.collect()
    if _is_cuda(args.device):
        torch.cuda.empty_cache()

    # ── 3. Compute deltas ─────────────────────────────────────────────── #
    delta = compute_delta(baseline_report, pruned_report)

    # ── 4. Report ─────────────────────────────────────────────────────── #
    text = print_report(baseline_report, pruned_report, delta)
    print(text)

    json_path = os.path.join(args.output, "efficiency_report.json")
    save_json_report(baseline_report, pruned_report, delta, json_path)

    md_path = os.path.join(args.output, "efficiency_report.md")
    save_markdown_report(baseline_report, pruned_report, delta, md_path)

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
