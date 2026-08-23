"""Tests for metrics/efficiency.py — FLOPs computation and TFLOPs derivation."""

import sys
import os
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from metrics.efficiency import EfficiencyMetrics
from config.base_config import EfficiencyConfig, SparsityType


def _make_tiny_model(in_f=10, hidden=20, out_f=10):
    """A simple 2-layer MLP for hand-verifiable FLOPs."""
    return nn.Sequential(
        nn.Linear(in_f, hidden),  # 2 * 1 * 10 * 20 = 400 FLOPs (per token, batch=1)
        nn.Linear(hidden, out_f), # 2 * 1 * 20 * 10 = 400 FLOPs
    )


class TestFlopsComputation:

    def test_dense_flops_linear(self):
        """Verify dense FLOPs match hand calculation for Linear layers."""
        model = _make_tiny_model(in_f=10, hidden=20, out_f=10)
        seq_len = 1
        batch_size = 1
        flops = EfficiencyMetrics.compute_flops(model, seq_len, batch_size)
        # Linear1: 2 * 1 * 1 * 10 * 20 = 400
        # Linear2: 2 * 1 * 1 * 20 * 10 = 400
        # No attention (Sequential has no config)
        expected = 400 + 400
        assert flops == expected, f"Expected {expected}, got {flops}"

    def test_dense_flops_batch(self):
        """Verify FLOPs scale with batch size."""
        model = _make_tiny_model(in_f=10, hidden=20, out_f=10)
        seq_len = 4
        batch_size = 2
        flops = EfficiencyMetrics.compute_flops(model, seq_len, batch_size)
        # Linear1: 2 * 2 * 4 * 10 * 20 = 3200
        # Linear2: 2 * 2 * 4 * 20 * 10 = 3200
        expected = 3200 + 3200
        assert flops == expected, f"Expected {expected}, got {flops}"

    def test_scale_flops_unstructured(self):
        """Verify unstructured FLOP scaling by (1 - sparsity)."""
        model = _make_tiny_model()
        # Zero out 50% of weights
        for p in model.parameters():
            flat = p.data.flatten()
            k = int(flat.numel() * 0.5)
            threshold = flat.abs().kthvalue(k).values
            flat[flat.abs() <= threshold] = 0.0
            p.data = flat.reshape(p.data.shape)

        from metrics.sparsity import SparsityMetrics
        sp = SparsityMetrics.measure(model, target_sparsity=0.5)
        dense_flops = 1000
        eff_flops = EfficiencyMetrics.scale_flops_by_sparsity(
            dense_flops, model, SparsityType.UNSTRUCTURED, sp, n=2, m=4
        )
        # Should be roughly 50% of dense
        assert 400 <= eff_flops <= 600

    def test_scale_flops_semi_structured(self):
        """Verify semi-structured FLOP scaling by N/M."""
        model = _make_tiny_model()
        from metrics.sparsity import SparsityMetrics
        sp = SparsityMetrics.measure(
            model, sparsity_type=SparsityType.SEMI_STRUCTURED, n=2, m=4
        )
        dense_flops = 1000
        eff_flops = EfficiencyMetrics.scale_flops_by_sparsity(
            dense_flops, model, SparsityType.SEMI_STRUCTURED, sp, n=2, m=4
        )
        # 2/4 = 0.5
        assert eff_flops == 500

    def test_scale_flops_none(self):
        """Verify no sparsity type returns dense FLOPs unchanged."""
        model = _make_tiny_model()
        from metrics.sparsity import SparsityMetrics
        sp = SparsityMetrics.measure(model)
        dense_flops = 1000
        eff_flops = EfficiencyMetrics.scale_flops_by_sparsity(
            dense_flops, model, None, sp, n=2, m=4
        )
        assert eff_flops == 1000


class TestParameterMetrics:

    def test_count_params(self):
        model = _make_tiny_model(in_f=10, hidden=20, out_f=10)
        # Linear1: 10*20 + 20 = 220
        # Linear2: 20*10 + 10 = 210
        total = EfficiencyMetrics.count_params(model)
        assert total == 430

    def test_count_nonzero(self):
        model = _make_tiny_model(in_f=10, hidden=20, out_f=10)
        # Zero some weights
        model[0].weight.data[0] = 0.0
        nonzero = EfficiencyMetrics.count_nonzero(model)
        total = EfficiencyMetrics.count_params(model)
        assert nonzero < total
        assert nonzero == total - 10  # one row of weight [20,10] → 10 zeros

    def test_model_size_mb(self):
        model = _make_tiny_model()
        size = EfficiencyMetrics.model_size_mb(model)
        assert size > 0
        # 430 params * 4 bytes (float32) = 1720 bytes ≈ 0.0016 MB
        assert size < 0.01


class TestEfficiencyMeasure:
    """Integration test: full measure() on a tiny model on CPU."""

    def test_measure_returns_dict(self):
        model = _make_tiny_model()
        config = EfficiencyConfig(
            seq_len=1, batch_size=1, warmup=1, repeats=2,
            measure_generate=False, measure_prefill=True,
        )
        result = EfficiencyMetrics.measure(model, config=config, tokenizer=None)
        assert isinstance(result, dict)
        assert "total_params" in result
        assert "dense_prefill_flops" in result
        assert "effective_prefill_flops" in result
        assert "prefill_latency_ms" in result
        assert "prefill_tokens_per_sec" in result
        assert "model_size_mb" in result
        assert "peak_vram_mb" in result
        assert "torch_version" in result

    def test_measure_flops_match(self):
        model = _make_tiny_model(in_f=10, hidden=20, out_f=10)
        config = EfficiencyConfig(
            seq_len=1, batch_size=1, warmup=1, repeats=1,
            measure_generate=False, measure_prefill=True,
        )
        result = EfficiencyMetrics.measure(model, config=config, tokenizer=None)
        # Should match our hand calc (800 for seq_len=1, batch=1)
        assert result["dense_prefill_flops"] == 800
