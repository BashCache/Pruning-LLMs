"""Tests for metrics/sparsity.py — synthetic tensors with known sparsity."""

import sys
import os
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from metrics.sparsity import SparsityMetrics
from config.base_config import SparsityType


def _make_model_with_known_sparsity(sparsity_frac=0.5):
    """Create a tiny model with exactly sparsity_frac zeros in a Linear layer."""
    model = nn.Sequential(
        nn.Linear(10, 10),
        nn.Linear(10, 5),
    )
    w = model[0].weight.data
    flat = w.flatten()
    k = int(flat.numel() * sparsity_frac)
    threshold = flat.abs().kthvalue(k).values
    flat[flat.abs() < threshold] = 0.0
    model[0].weight.data = flat.reshape(w.shape)
    return model


class TestSparsityMetrics:

    def test_global_sparsity(self):
        model = _make_model_with_known_sparsity(0.5)
        result = SparsityMetrics.measure(model, target_sparsity=0.5)
        # Only first layer is pruned at 50%, second is dense.
        # Global sparsity = 50/(100+50) ≈ 0.33
        assert 0.25 <= result["global"] <= 0.45
        assert result["target_sparsity"] == 0.5

    def test_achieved_vs_target_delta(self):
        model = _make_model_with_known_sparsity(0.3)
        result = SparsityMetrics.measure(model, target_sparsity=0.3)
        delta = result["achieved_vs_target_delta"]
        assert abs(delta) < 0.15  # close to target

    def test_compression_ratio(self):
        model = _make_model_with_known_sparsity(0.5)
        result = SparsityMetrics.measure(model, target_sparsity=0.5)
        # Only first layer pruned at 50% → ~1.4x compression globally
        assert 1.2 <= result["compression_ratio"] <= 2.5

    def test_per_layer_sparsity(self):
        model = _make_model_with_known_sparsity(0.5)
        result = SparsityMetrics.measure(model, target_sparsity=0.5)
        # Per-layer keys should exist
        assert "0.weight" in result
        assert "1.weight" in result
        # First layer should have ~50% sparsity
        assert 0.4 <= result["0.weight"] <= 0.6
        # Second layer should have 0% sparsity (not pruned)
        assert result["1.weight"] == 0.0

    def test_nm_compliance_semi_structured(self):
        """Test N:M compliance for 2:4 semi-structured sparsity."""
        model = nn.Sequential(nn.Linear(8, 8))
        w = model[0].weight.data
        # Enforce 2:4: keep top-2 in every group of 4
        w4 = w.reshape(8, 2, 4)
        _, keep = w4.abs().topk(2, dim=-1, sorted=False)
        mask = torch.zeros_like(w4, dtype=torch.bool)
        mask.scatter_(-1, keep, True)
        model[0].weight.data = (w4 * mask).reshape(8, 8)

        result = SparsityMetrics.measure(
            model, sparsity_type=SparsityType.SEMI_STRUCTURED, n=2, m=4
        )
        assert result["nm_compliant_pct"] is not None
        assert result["nm_compliant_pct"] == 1.0  # all blocks compliant

    def test_nm_compliance_non_compliant(self):
        """Test that unstructured sparsity gives low N:M compliance."""
        model = _make_model_with_known_sparsity(0.5)
        result = SparsityMetrics.measure(
            model, sparsity_type=SparsityType.SEMI_STRUCTURED, n=2, m=4
        )
        assert result["nm_compliant_pct"] is not None
        # Unstructured pruning won't be N:M compliant
        assert result["nm_compliant_pct"] < 0.8

    def test_structured_pruning_rows(self):
        """Test structured pruning row detection."""
        model = nn.Sequential(nn.Linear(10, 10))
        # Zero out 3 rows
        model[0].weight.data[0] = 0.0
        model[0].weight.data[1] = 0.0
        model[0].weight.data[2] = 0.0

        result = SparsityMetrics.measure(
            model, sparsity_type=SparsityType.STRUCTURED
        )
        assert result["rows_pruned"] == 3
        assert result["cols_pruned"] == 0

    def test_layer_type_classification(self):
        """Test that attention/MLP layers are classified correctly."""
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn_q_proj = nn.Linear(10, 10)
                self.mlp_gate_proj = nn.Linear(10, 10)
                self.layernorm = nn.LayerNorm(10)

        model = TinyModel()
        # Zero some attn weights
        model.self_attn_q_proj.weight.data[:5] = 0.0
        # Zero some mlp weights
        model.mlp_gate_proj.weight.data[:3] = 0.0

        result = SparsityMetrics.measure(model, target_sparsity=0.0)
        assert result["sparsity_attn"] > 0.0
        assert result["sparsity_mlp"] > 0.0

    def test_n_pruned_layers(self):
        model = _make_model_with_known_sparsity(0.5)
        result = SparsityMetrics.measure(model, target_sparsity=0.5)
        # Only first linear is pruned, second is not
        assert result["n_pruned_layers"] >= 1
        assert result["n_total_prunable_layers"] >= 2
