# metrics/efficiency.py

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

import numpy as np
import torch
import torch.nn as nn

from config.base_config import EfficiencyConfig, SparsityType
from metrics.sparsity import SparsityMetrics

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Report dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EfficiencyReport:
    """Structured efficiency measurement for a model."""

    # Parameter metrics
    total_params          : int   = 0
    nonzero_params        : int   = 0
    pruned_params         : int   = 0
    param_reduction_pct   : float = 0.0

    # Memory metrics
    model_size_mb         : float = 0.0
    effective_size_mb     : float = 0.0
    peak_vram_mb          : float = 0.0
    kv_cache_mb           : float = 0.0

    # Latency (prefill — single forward pass)
    prefill_latency_ms    : float = 0.0
    prefill_latency_p50   : float = 0.0
    prefill_latency_p95   : float = 0.0
    prefill_latency_p99   : float = 0.0

    # Latency (generate — end-to-end autoregressive)
    generate_latency_ms   : float = 0.0
    generate_latency_p50  : float = 0.0
    generate_latency_p95  : float = 0.0
    generate_latency_p99  : float = 0.0

    # Throughput
    prefill_tokens_per_sec  : float = 0.0
    generate_tokens_per_sec : float = 0.0

    # FLOPs (theoretical)
    dense_prefill_flops    : int   = 0
    effective_prefill_flops: int   = 0
    tflops_dense           : float = 0.0
    tflops_effective       : float = 0.0

    # Sparsity (for convenience)
    global_sparsity        : float = 0.0

    # Measurement context
    gpu_name               : str   = ""
    torch_version          : str   = ""
    cuda_version           : str   = ""
    dtype                  : str   = ""
    batch_size             : int   = 0
    seq_len                : int   = 0
    generate_new_tokens    : int   = 0

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Main measurement class
# ─────────────────────────────────────────────────────────────────────────────

class EfficiencyMetrics:
    """
    Comprehensive efficiency measurement for LLM inference.

    Measures parameters, memory, latency (prefill + generate), throughput,
    and theoretical FLOPs/TFLOPs for both baseline and pruned models using
    identical measurement parameters for fair comparison.
    """

    @staticmethod
    def measure(
        model         : nn.Module,
        config        : EfficiencyConfig,
        tokenizer     = None,
        sparsity_type : Optional[SparsityType] = None,
        target_sparsity : float = 0.0,
        n             : int = 2,
        m             : int = 4,
    ) -> Dict[str, Any]:
        """
        Run full efficiency measurement and return a dict (serializable).

        Args:
            model:           The model to measure.
            config:          EfficiencyConfig with measurement parameters.
            tokenizer:       Tokenizer for generate() (required if measure_generate).
            sparsity_type:   For FLOP scaling (unstructured/semi/structured).
            target_sparsity: Target sparsity ratio.
            n, m:            N:M params for semi-structured FLOP scaling.
        """
        device   = _get_device(model)
        seq_len  = config.seq_len
        batch_sz = config.batch_size
        dtype_str = _get_dtype_str(model)

        report = EfficiencyReport(
            dtype=dtype_str,
            batch_size=batch_sz,
            seq_len=seq_len,
            generate_new_tokens=config.generate_new_tokens if config.measure_generate else 0,
        )

        # ── Hardware / software context ─────────────────────────────────── #
        report.gpu_name = _gpu_name()
        report.torch_version = torch.__version__
        report.cuda_version = torch.version.cuda or "N/A"

        # ── Parameter metrics ───────────────────────────────────────────── #
        report.total_params   = EfficiencyMetrics.count_params(model)
        report.nonzero_params = EfficiencyMetrics.count_nonzero(model)
        report.pruned_params  = report.total_params - report.nonzero_params
        report.param_reduction_pct = (
            report.pruned_params / report.total_params * 100
            if report.total_params > 0 else 0.0
        )

        # ── Memory metrics ──────────────────────────────────────────────── #
        report.model_size_mb     = EfficiencyMetrics.model_size_mb(model)
        report.effective_size_mb = EfficiencyMetrics.effective_size_mb(model)
        report.kv_cache_mb       = EfficiencyMetrics.kv_cache_mb(model, seq_len, batch_sz)

        # ── Sparsity (for FLOP scaling) ─────────────────────────────────── #
        sparsity_metrics = SparsityMetrics.measure(
            model, target_sparsity=target_sparsity,
            sparsity_type=sparsity_type, n=n, m=m,
        )
        report.global_sparsity = sparsity_metrics.get("global", 0.0)

        # ── FLOPs (theoretical, from architecture) ──────────────────────── #
        dense_flops = EfficiencyMetrics.compute_flops(model, seq_len, batch_sz)
        report.dense_prefill_flops = dense_flops
        report.effective_prefill_flops = EfficiencyMetrics.scale_flops_by_sparsity(
            dense_flops, model, sparsity_type, sparsity_metrics, n, m,
        )

        model.eval()

        # ── Prefill latency + throughput ────────────────────────────────── #
        if config.measure_prefill:
            prefill_latencies = EfficiencyMetrics.measure_prefill_latency(
                model, seq_len, batch_sz, device,
                warmup=config.warmup, repeats=config.repeats,
            )
            report.prefill_latency_ms  = float(np.mean(prefill_latencies))
            report.prefill_latency_p50 = float(np.percentile(prefill_latencies, 50))
            report.prefill_latency_p95 = float(np.percentile(prefill_latencies, 95))
            report.prefill_latency_p99 = float(np.percentile(prefill_latencies, 99))

            prefill_tokens = batch_sz * seq_len
            prefill_time_s = report.prefill_latency_ms / 1000.0
            report.prefill_tokens_per_sec = (
                prefill_tokens / prefill_time_s if prefill_time_s > 0 else 0.0
            )

            # TFLOPs = flops / time / 1e12
            if prefill_time_s > 0:
                report.tflops_dense     = report.dense_prefill_flops / prefill_time_s / 1e12
                report.tflops_effective = report.effective_prefill_flops / prefill_time_s / 1e12

        # ── Generate latency + throughput ───────────────────────────────── #
        if config.measure_generate and tokenizer is not None:
            gen_latencies = EfficiencyMetrics.measure_generate_latency(
                model, tokenizer, seq_len, config.generate_new_tokens,
                batch_sz, device,
                warmup=config.warmup, repeats=config.repeats,
            )
            report.generate_latency_ms  = float(np.mean(gen_latencies))
            report.generate_latency_p50 = float(np.percentile(gen_latencies, 50))
            report.generate_latency_p95 = float(np.percentile(gen_latencies, 95))
            report.generate_latency_p99 = float(np.percentile(gen_latencies, 99))

            gen_tokens = batch_sz * config.generate_new_tokens
            gen_time_s = report.generate_latency_ms / 1000.0
            report.generate_tokens_per_sec = (
                gen_tokens / gen_time_s if gen_time_s > 0 else 0.0
            )

        # ── Peak VRAM (measured during the last timed region) ───────────── #
        report.peak_vram_mb = EfficiencyMetrics.peak_vram_mb()

        return report.to_dict()

    # ------------------------------------------------------------------ #
    #  Parameter helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def count_params(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters()
                   if p.device.type != "meta")

    @staticmethod
    def count_nonzero(model: nn.Module) -> int:
        total = 0
        for p in model.parameters():
            if p.device.type == "meta":
                continue
            # Move to CPU first to avoid GPU OOM on large tensors
            if p.device.type == "cuda":
                total += p.detach().cpu().count_nonzero().item()
            else:
                total += p.count_nonzero().item()
        return total

    @staticmethod
    def model_size_mb(model: nn.Module) -> float:
        total_bytes = sum(p.numel() * p.element_size() for p in model.parameters()
                          if p.device.type != "meta")
        return total_bytes / (1024 ** 2)

    @staticmethod
    def effective_size_mb(model: nn.Module) -> float:
        """Size if only nonzero params were stored (theoretical lower bound)."""
        total_bytes = 0
        for p in model.parameters():
            if p.device.type == "meta":
                continue
            if p.device.type == "cuda":
                nz = p.detach().cpu().count_nonzero().item()
            else:
                nz = p.count_nonzero().item()
            total_bytes += nz * p.element_size()
        return total_bytes / (1024 ** 2)

    @staticmethod
    def kv_cache_mb(model: nn.Module, seq_len: int, batch_size: int) -> float:
        """
        Estimate KV-cache memory for a causal LM at the given seq_len and batch.

        KV cache = 2 (K+V) * n_layers * n_kv_heads * head_dim * seq_len * batch
        """
        cfg = getattr(model, "config", None)
        if cfg is None:
            return 0.0

        n_layers = getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 0))
        n_heads  = getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 0))
        n_kv_heads = getattr(cfg, "num_key_value_heads", n_heads)
        head_dim = getattr(cfg, "head_dim", None)
        if head_dim is None:
            hidden = getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 0))
            head_dim = hidden // n_heads if n_heads > 0 else 0

        if n_layers == 0 or head_dim == 0:
            return 0.0

        # Detect dtype
        dtype = next(model.parameters()).dtype
        bytes_per_elem = 1
        if dtype == torch.float32:
            bytes_per_elem = 4
        elif dtype in (torch.float16, torch.bfloat16):
            bytes_per_elem = 2

        kv_bytes = (
            2 * n_layers * n_kv_heads * head_dim * seq_len * batch_size
            * bytes_per_elem
        )
        return kv_bytes / (1024 ** 2)

    # ------------------------------------------------------------------ #
    #  Latency measurement
    # ------------------------------------------------------------------ #
    @staticmethod
    def measure_prefill_latency(
        model   : nn.Module,
        seq_len : int,
        batch_size: int,
        device  : str,
        warmup  : int = 5,
        repeats : int = 10,
    ) -> List[float]:
        """Measure prefill (single forward pass) latency in ms over repeats."""
        dummy = torch.randint(0, 1000, (batch_size, seq_len), device=device)
        try:
            model.eval()
            with torch.no_grad():
                model(dummy)
        except (RuntimeError, TypeError):
            first_linear = None
            for m in model.modules():
                if isinstance(m, nn.Linear):
                    first_linear = m
                    break
            if first_linear is not None:
                in_f = first_linear.in_features
                dummy = torch.randn(batch_size, seq_len, in_f, device=device,
                                    dtype=next(model.parameters()).dtype)
            else:
                dummy = dummy.to(dtype=next(model.parameters()).dtype)
        model.eval()

        latencies = []
        with torch.no_grad():
            for _ in range(warmup):
                model(dummy)
            if device == "cuda":
                torch.cuda.synchronize()

            for _ in range(repeats):
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(dummy)
                if device == "cuda":
                    torch.cuda.synchronize()
                latencies.append((time.perf_counter() - t0) * 1000.0)

        return latencies

    @staticmethod
    def measure_generate_latency(
        model          : nn.Module,
        tokenizer,
        prompt_len     : int,
        new_tokens     : int,
        batch_size     : int,
        device         : str,
        warmup         : int = 3,
        repeats        : int = 10,
    ) -> List[float]:
        """
        Measure end-to-end generate() latency in ms over repeats.

        Uses a fixed dummy prompt of prompt_len tokens, generates new_tokens
        new tokens via model.generate().
        """
        dummy = torch.randint(0, 1000, (batch_size, prompt_len), device=device)
        model.eval()

        # Determine pad/eos token id
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        if pad_id is None:
            pad_id = 0

        latencies = []

        # Warmup (fewer repeats for generate since it's expensive)
        with torch.no_grad():
            for _ in range(min(warmup, 2)):
                model.generate(
                    dummy,
                    max_new_tokens=new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
            if device == "cuda":
                torch.cuda.synchronize()

            for _ in range(repeats):
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                model.generate(
                    dummy,
                    max_new_tokens=new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
                if device == "cuda":
                    torch.cuda.synchronize()
                latencies.append((time.perf_counter() - t0) * 1000.0)

        return latencies

    # ------------------------------------------------------------------ #
    #  FLOPs computation
    # ------------------------------------------------------------------ #
    @staticmethod
    def compute_flops(model: nn.Module, seq_len: int, batch_size: int = 1) -> int:
        """
        Compute theoretical dense FLOPs for a single forward pass (prefill).

        For each Linear layer: 2 * batch * seq_len * in_features * out_features
        Plus attention: 2 * batch * seq_len^2 * hidden_dim (QK^T + AV)

        Returns total FLOPs (not MFLOPs or GFLOPs).
        """
        total = 0

        # Linear layer FLOPs
        for module in model.modules():
            if isinstance(module, nn.Linear):
                total += 2 * batch_size * seq_len * module.in_features * module.out_features

        # Attention FLOPs (QK^T + softmax * V)
        # Approximate: 2 * batch * seq_len^2 * head_dim * n_heads * 2 (score + attn)
        cfg = getattr(model, "config", None)
        if cfg is not None:
            n_heads = getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 0))
            n_layers = getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 0))
            hidden = getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 0))
            if n_heads > 0 and n_layers > 0 and hidden > 0:
                head_dim = hidden // n_heads
                # QK^T: batch * n_heads * seq_len * seq_len * head_dim * 2
                # AV:   batch * n_heads * seq_len * head_dim * seq_len * 2
                attn_flops = 2 * batch_size * n_layers * n_heads * (
                    2 * seq_len * seq_len * head_dim  # QK^T + AV
                )
                total += attn_flops

        return total

    @staticmethod
    def scale_flops_by_sparsity(
        dense_flops    : int,
        model          : nn.Module,
        sparsity_type  : Optional[SparsityType],
        sparsity_metrics: Dict[str, Any],
        n              : int,
        m              : int,
    ) -> int:
        """
        Scale dense FLOPs by achieved sparsity to get effective FLOPs.

        - Unstructured:   scale Linear FLOPs by (1 - global_sparsity)
        - Semi-structured: scale by N/M (e.g. 2/4 = 0.5)
        - Structured:     scale by (1 - effective_param_reduction_pct)
        - None / dense:   return dense_flops unchanged
        """
        if sparsity_type is None:
            return dense_flops

        global_sp = sparsity_metrics.get("global", 0.0)

        if sparsity_type == SparsityType.SEMI_STRUCTURED:
            # N:M sparsity: only N/M of the FLOPs are "real" with a sparse kernel
            keep_ratio = n / m
            return int(dense_flops * keep_ratio)

        if sparsity_type == SparsityType.STRUCTURED:
            reduction = sparsity_metrics.get("effective_param_reduction_pct", 0.0)
            return int(dense_flops * (1.0 - reduction))

        # Unstructured (default)
        return int(dense_flops * (1.0 - global_sp))

    # ------------------------------------------------------------------ #
    #  Memory measurement
    # ------------------------------------------------------------------ #
    @staticmethod
    def peak_vram_mb() -> float:
        """Return peak GPU memory allocated in MB (0 if no CUDA)."""
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.max_memory_allocated() / (1024 ** 2)

    @staticmethod
    def reset_peak_memory():
        """Reset peak memory counter (call before a timed region)."""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------------ #
    #  Legacy compatibility (deprecated — use measure() with config)
    # ------------------------------------------------------------------ #
    @staticmethod
    def estimate_flops(model: nn.Module, seq_len: int = 512) -> int:
        """Deprecated: use compute_flops(). Kept for backward compat."""
        return EfficiencyMetrics.compute_flops(model, seq_len, batch_size=1)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_device(model: nn.Module) -> str:
    try:
        return next(model.parameters()).device.type
    except StopIteration:
        return "cpu"

def _get_dtype_str(model: nn.Module) -> str:
    try:
        dt = next(model.parameters()).dtype
        return str(dt).replace("torch.", "")
    except StopIteration:
        return "unknown"

def _gpu_name() -> str:
    if not torch.cuda.is_available():
        return "N/A (CPU)"
    return torch.cuda.get_device_name(0)
