"""
benchmarks/bench_inference.py
==============================
End-to-end inference latency and throughput benchmark on real dataset samples.

Compares three model variants on ~100 tokenised samples:
  1. Dense          – fp16 weights as loaded from disk
  2. Semi-structured CUTLASS  – all eligible Linear layers converted to 2:4
  3. Semi-structured cuSPARSELt – same, via cuSPARSELt kernel

Metrics reported per variant:
  - Latency   : mean / p50 / p95 / p99  ms per sample
  - Throughput : tokens processed per second (prefill only)

Usage
-----
# Against HuggingFace model hub:
python benchmarks/bench_inference.py \\
    --model meta-llama/Llama-2-7b-hf \\
    --dataset wikitext2 --n_samples 100 --seq_len 512

# Against locally saved (dense) pruned model:
python benchmarks/bench_inference.py \\
    --model_dir ./wanda_pruned \\
    --dataset c4 --n_samples 100 --seq_len 512 --batch_size 4
"""

import argparse
import gc
import logging
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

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
# Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class InferenceBenchConfig:
    n_samples:  int   = 100
    seq_len:    int   = 512
    batch_size: int   = 1
    warmup:     int   = 5          # full-model warmup forward passes
    dtype:      str   = "float16"
    device:     str   = "cuda"
    dataset:    str   = "wikitext2"
    seed:       int   = 42


@dataclass
class VariantResult:
    name:               str
    latencies_ms:       List[float]   = field(default_factory=list)  # per batch
    total_tokens:       int           = 0

    @property
    def n_batches(self): return len(self.latencies_ms)

    @property
    def mean_ms(self): return float(np.mean(self.latencies_ms))

    @property
    def p50_ms(self): return float(np.percentile(self.latencies_ms, 50))

    @property
    def p95_ms(self): return float(np.percentile(self.latencies_ms, 95))

    @property
    def p99_ms(self): return float(np.percentile(self.latencies_ms, 99))

    @property
    def throughput_tps(self):
        """Tokens per second (input tokens processed)."""
        total_ms = sum(self.latencies_ms)
        return self.total_tokens / (total_ms / 1000.0) if total_ms > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 2:4 sparsity enforcement + model conversion
# ─────────────────────────────────────────────────────────────────────────────

def enforce_2_4_sparsity(weight: torch.Tensor) -> torch.Tensor:
    """
    Keep top-2 magnitudes in every group of 4 consecutive input features.
    In-place on a CPU float16 tensor.
    """
    out_f, in_f = weight.shape
    pad = (4 - in_f % 4) % 4
    w = torch.nn.functional.pad(weight, (0, pad)) if pad else weight.clone()
    out_f, in_f_pad = w.shape
    w4 = w.reshape(out_f, in_f_pad // 4, 4)
    _, keep = w4.abs().topk(2, dim=-1, largest=True, sorted=False)
    mask = torch.zeros_like(w4, dtype=torch.bool)
    mask.scatter_(-1, keep, True)
    w4 = w4 * mask
    w = w4.reshape(out_f, in_f_pad)
    return w[:, :in_f] if pad else w


def _is_eligible(module: nn.Linear) -> bool:
    """CUTLASS/cuSPARSELt require both dims to be multiples of 16."""
    out_f, in_f = module.weight.shape
    return in_f % 16 == 0 and out_f % 16 == 0


def convert_model_to_semi_structured(
    model: nn.Module,
    force_cutlass: bool = True,
) -> Tuple[nn.Module, int, int]:
    """
    Replace weight of every eligible Linear in-place with a
    SparseSemiStructuredTensor (2:4 pattern).

    Returns:
        model         – the mutated model
        n_converted   – number of layers converted
        n_skipped     – number of layers skipped (shape constraint)
    """
    SparseSemiStructuredTensor._FORCE_CUTLASS = force_cutlass

    n_converted = 0
    n_skipped   = 0

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not _is_eligible(module):
            n_skipped += 1
            continue
        try:
            w_24 = enforce_2_4_sparsity(
                module.weight.data.cpu().float()
            ).to(dtype=module.weight.dtype)
            module.weight = nn.Parameter(
                to_sparse_semi_structured(w_24.to(module.weight.device)),
                requires_grad=False,
            )
            n_converted += 1
        except Exception as exc:
            logger.debug(f"  Skipping {name}: {exc}")
            n_skipped += 1

    return model, n_converted, n_skipped


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loading
# ─────────────────────────────────────────────────────────────────────────────

def load_samples(
    dataset_name: str,
    n_samples: int,
    seq_len: int,
    tokenizer,
    seed: int = 42,
) -> List[torch.Tensor]:
    """
    Returns a list of (1, seq_len) int64 tensors drawn from the dataset.
    Mirrors the calibration loader logic to avoid re-downloading.
    """
    import random
    random.seed(seed)

    if dataset_name == "wikitext2":
        from datasets import load_dataset
        data = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = " ".join(t for t in data["text"] if t.strip())
        ids  = tokenizer(text, return_tensors="pt").input_ids  # (1, T)

    elif dataset_name == "c4":
        from datasets import load_dataset
        data = load_dataset(
            "json",
            data_files={"validation": "hf://datasets/allenai/c4/en/c4-validation.00000-of-00008.json.gz"},
            split="validation",
        )
        texts = [data[i]["text"] for i in range(min(5000, len(data)))]
        ids   = tokenizer(" ".join(texts), return_tensors="pt").input_ids

    else:
        raise ValueError(f"Unknown dataset: {dataset_name!r}. Choose 'wikitext2' or 'c4'.")

    total_len = ids.shape[1]
    max_start = total_len - seq_len
    if max_start <= 0:
        raise ValueError(
            f"Dataset too short ({total_len} tokens) for seq_len={seq_len}."
        )

    samples = []
    for _ in range(n_samples):
        start = random.randint(0, max_start)
        samples.append(ids[:, start : start + seq_len])   # (1, seq_len)
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# Core benchmark loop
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model:   nn.Module,
    batches: List[torch.Tensor],   # list of (batch_size, seq_len) tensors
    device:  str,
    warmup:  int,
) -> VariantResult:
    """
    Forward-pass every batch, record per-batch latency.
    """
    result = VariantResult(name="")

    # Warmup
    for i in range(min(warmup, len(batches))):
        ids = batches[i].to(device)
        model(ids)
    torch.cuda.synchronize()

    # Timed runs
    for ids_cpu in batches:
        ids = ids_cpu.to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(ids)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result.latencies_ms.append(elapsed_ms)
        result.total_tokens += ids.numel()

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def print_results(results: Dict[str, VariantResult], cfg: InferenceBenchConfig) -> None:
    header_parts = [
        f"End-to-End Inference Benchmark",
        f"dataset={cfg.dataset}",
        f"n_samples={cfg.n_samples}",
        f"seq_len={cfg.seq_len}",
        f"batch_size={cfg.batch_size}",
        f"dtype={cfg.dtype}",
    ]
    title = "  |  ".join(header_parts)

    col_w = 14
    names = list(results.keys())
    hdr = f"  {'Metric':<22}" + "".join(f"{n:>{col_w}}" for n in names)
    sep  = "─" * len(hdr)

    logger.info("")
    logger.info("=" * len(hdr))
    logger.info(title)
    logger.info("=" * len(hdr))
    logger.info(hdr)
    logger.info(sep)

    def row(label, vals):
        return f"  {label:<22}" + "".join(f"{v:>{col_w}}" for v in vals)

    dense_mean = results["Dense"].mean_ms if "Dense" in results else None

    def speedup(ms):
        if dense_mean and ms > 0:
            return f"({dense_mean/ms:.2f}×)"
        return ""

    metrics = [
        ("Mean latency (ms)",  lambda r: f"{r.mean_ms:.2f}"),
        ("P50  latency (ms)",  lambda r: f"{r.p50_ms:.2f}"),
        ("P95  latency (ms)",  lambda r: f"{r.p95_ms:.2f}"),
        ("P99  latency (ms)",  lambda r: f"{r.p99_ms:.2f}"),
        ("Throughput (tok/s)", lambda r: f"{r.throughput_tps:,.0f}"),
    ]

    for label, fn in metrics:
        vals = [fn(results[n]) for n in names]
        logger.info(row(label, vals))

    # Speedup row
    if dense_mean is not None:
        speedups = []
        for n in names:
            r = results[n]
            sp = dense_mean / r.mean_ms if r.mean_ms > 0 else float("nan")
            speedups.append(f"{sp:.2f}×")
        logger.info(sep)
        logger.info(row("Speedup vs Dense", speedups))

    logger.info("=" * len(hdr))


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_tokenizer(args):
    from transformers import AutoTokenizer

    if args.model_dir:
        source = os.path.abspath(args.model_dir)
        local_kwargs = {"local_files_only": True}
    else:
        source = args.model
        local_kwargs = {}

    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **local_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model_by_path(path_or_dir: str, dtype_str: str, device: str) -> nn.Module:
    from transformers import AutoModelForCausalLM

    is_dir = os.path.isdir(path_or_dir)
    source = os.path.abspath(path_or_dir) if is_dir else path_or_dir
    local_kwargs = {"local_files_only": True} if is_dir else {}

    logger.info(f"Loading model from: {source}")
    dtype = getattr(torch, dtype_str)

    model = AutoModelForCausalLM.from_pretrained(
        source,
        torch_dtype=dtype,
        device_map=device,
        trust_remote_code=True,
        **local_kwargs,
    )
    model.eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    logger.info(f"Model loaded — {n_params:.2f}B parameters")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="End-to-end inference benchmark: dense vs 2:4 semi-structured."
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--model",     help="HuggingFace model name or local path.")
    src.add_argument("--model_dir", help="Path to a pruned model saved by the pipeline.")

    p.add_argument(
        "--base_model",
        default=None,
        help="Optional HF repo ID or path to original unpruned base model for comparative baseline.",
    )
    p.add_argument("--dataset",    default="wikitext2", choices=["wikitext2", "c4"])
    p.add_argument("--n_samples",  type=int, default=100)
    p.add_argument("--seq_len",    type=int, default=512)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--warmup",     type=int, default=5)
    p.add_argument("--dtype",      default="float16", choices=["float16", "bfloat16"])
    p.add_argument("--device",     default="cuda")
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument(
        "--skip_cusparselt",
        action="store_true",
        help="Skip the cuSPARSELt variant even if available.",
    )
    p.add_argument(
        "--json_out",
        default=None,
        help="Optional path to dump results as JSON.",
    )
    return p.parse_args()


def make_batches(
    samples: List[torch.Tensor],
    batch_size: int,
) -> List[torch.Tensor]:
    """Group individual (1, seq_len) samples into (batch_size, seq_len) batches."""
    batches = []
    for i in range(0, len(samples), batch_size):
        chunk = samples[i : i + batch_size]
        batches.append(torch.cat(chunk, dim=0))  # (B, seq_len)
    return batches


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        logger.error("CUDA GPU required. Exiting.")
        sys.exit(1)

    logger.info(f"GPU : {torch.cuda.get_device_name(0)}")
    logger.info(f"cuSPARSELt available: {_CUSPARSELT_OK}")

    cfg = InferenceBenchConfig(
        n_samples  = args.n_samples,
        seq_len    = args.seq_len,
        batch_size = args.batch_size,
        warmup     = args.warmup,
        dtype      = args.dtype,
        device     = args.device,
        dataset    = args.dataset,
        seed       = args.seed,
    )

    # ── 1. Load tokenizer & dataset samples ─────────────────────────────── #
    tokenizer = load_tokenizer(args)
    logger.info(
        f"Loading {cfg.n_samples} samples from '{cfg.dataset}' "
        f"(seq_len={cfg.seq_len}) …"
    )
    samples = load_samples(cfg.dataset, cfg.n_samples, cfg.seq_len, tokenizer, cfg.seed)
    batches = make_batches(samples, cfg.batch_size)
    logger.info(f"  → {len(batches)} batches of size {cfg.batch_size}")

    all_results: Dict[str, VariantResult] = {}
    target_path = args.model_dir if args.model_dir else args.model
    dense_label = "Dense Pruned" if args.model_dir or args.base_model else "Dense"

    # ── 0. Base Model (Optional) ─────────────────────────────────────────── #
    if args.base_model:
        logger.info(f"\n[0/3] Base Model (Unpruned: {args.base_model}) …")
        base_model = load_model_by_path(args.base_model, cfg.dtype, cfg.device)
        res_base = run_inference(base_model, batches, cfg.device, cfg.warmup)
        res_base.name = "Base Model"
        all_results["Base Model"] = res_base
        logger.info(
            f"  mean={res_base.mean_ms:.2f}ms  p95={res_base.p95_ms:.2f}ms  "
            f"throughput={res_base.throughput_tps:,.0f} tok/s"
        )
        del base_model
        gc.collect()
        torch.cuda.empty_cache()

    # ── 1. Dense Target Model ────────────────────────────────────────────── #
    logger.info(f"\n[1/3] {dense_label} ({target_path}) …")
    model = load_model_by_path(target_path, cfg.dtype, cfg.device)
    res = run_inference(model, batches, cfg.device, cfg.warmup)
    res.name = dense_label
    all_results[dense_label] = res
    logger.info(
        f"  mean={res.mean_ms:.2f}ms  p95={res.p95_ms:.2f}ms  "
        f"throughput={res.throughput_tps:,.0f} tok/s"
    )

    # ── 2. CUTLASS 2:4 ──────────────────────────────────────────────────── #
    logger.info("\n[2/3] Converting to 2:4 semi-structured (CUTLASS) …")
    model, n_conv, n_skip = convert_model_to_semi_structured(
        model, force_cutlass=True
    )
    logger.info(f"  Converted {n_conv} layers  |  skipped {n_skip}")

    res = run_inference(model, batches, cfg.device, cfg.warmup)
    res.name = "CUTLASS 2:4"
    all_results["CUTLASS 2:4"] = res
    sp = all_results[dense_label].mean_ms / res.mean_ms
    logger.info(
        f"  mean={res.mean_ms:.2f}ms  p95={res.p95_ms:.2f}ms  "
        f"throughput={res.throughput_tps:,.0f} tok/s  speedup={sp:.2f}×"
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ── 3. cuSPARSELt 2:4 ───────────────────────────────────────────────── #
    if _CUSPARSELT_OK and not args.skip_cusparselt:
        logger.info("\n[3/3] Converting to 2:4 semi-structured (cuSPARSELt) …")
        model = load_model_by_path(target_path, cfg.dtype, cfg.device)
        model, n_conv, n_skip = convert_model_to_semi_structured(
            model, force_cutlass=False
        )
        logger.info(f"  Converted {n_conv} layers  |  skipped {n_skip}")

        res = run_inference(model, batches, cfg.device, cfg.warmup)
        res.name = "cuSPARSELt 2:4"
        all_results["cuSPARSELt 2:4"] = res
        sp = all_results[dense_label].mean_ms / res.mean_ms
        logger.info(
            f"  mean={res.mean_ms:.2f}ms  p95={res.p95_ms:.2f}ms  "
            f"throughput={res.throughput_tps:,.0f} tok/s  speedup={sp:.2f}×"
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        logger.info("\n[3/3] cuSPARSELt skipped.")

    # ── Print final table ────────────────────────────────────────────────── #
    print_results(all_results, cfg)

    # ── Optional JSON export ─────────────────────────────────────────────── #
    if args.json_out:
        import json as _json
        export = {}
        for name, r in all_results.items():
            export[name] = {
                "mean_ms"       : r.mean_ms,
                "p50_ms"        : r.p50_ms,
                "p95_ms"        : r.p95_ms,
                "p99_ms"        : r.p99_ms,
                "throughput_tps": r.throughput_tps,
                "n_batches"     : r.n_batches,
                "total_tokens"  : r.total_tokens,
            }
        export["_config"] = {
            "dataset"   : cfg.dataset,
            "n_samples" : cfg.n_samples,
            "seq_len"   : cfg.seq_len,
            "batch_size": cfg.batch_size,
            "dtype"     : cfg.dtype,
            "device"    : cfg.device,
            "gpu_name"  : torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        }
        with open(args.json_out, "w") as f:
            _json.dump(export, f, indent=2)
        logger.info(f"JSON results saved to {args.json_out}")


if __name__ == "__main__":
    main()
