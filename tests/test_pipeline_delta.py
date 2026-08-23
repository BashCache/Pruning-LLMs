"""Tests for core/pipeline.py — delta reporter and measurement context."""

import sys
import os
import logging
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.base_config import (
    PruningConfig, CalibrationConfig, SparsityConfig,
    EvalConfig, EfficiencyConfig, SparsityType, SparsityScope,
)
from core.pipeline import PruningPipeline


class TestDeltaReport:

    def _make_config(self):
        return PruningConfig(
            method="wanda",
            model_name_or_path="test",
            calibration=CalibrationConfig(),
            sparsity=SparsityConfig(
                sparsity_type=SparsityType.UNSTRUCTURED,
                scope=SparsityScope.GLOBAL,
                target_sparsity=0.5,
            ),
            eval=EvalConfig(datasets=["wikitext2"], tasks=[]),
            efficiency=EfficiencyConfig(
                seq_len=1, batch_size=1, warmup=1, repeats=1,
                measure_generate=False, measure_prefill=True,
            ),
        )

    def test_build_measurement_context(self):
        config = self._make_config()
        pipeline = PruningPipeline(config)
        pipeline._build_measurement_context()
        ctx = pipeline.results.get("measurement_context")
        assert ctx is not None
        assert "model" in ctx
        assert "method" in ctx
        assert "gpu_name" in ctx
        assert "torch_version" in ctx
        assert "efficiency_config" in ctx
        assert "sparsity_config" in ctx
        assert ctx["efficiency_config"]["seq_len"] == 1
        assert ctx["sparsity_config"]["target_sparsity"] == 0.5

    def test_report_delta_with_nested_dicts(self, caplog=None):
        """Verify delta report handles nested efficiency/sparsity dicts."""
        config = self._make_config()
        pipeline = PruningPipeline(config)
        pipeline.results = {
            "baseline": {
                "perplexity_wikitext2": 10.0,
                "efficiency": {
                    "prefill_latency_ms": 100.0,
                    "prefill_tokens_per_sec": 5000.0,
                    "dense_prefill_flops": 1000000,
                    "tflops_dense": 0.01,
                },
            },
            "pruned": {
                "perplexity_wikitext2": 12.0,
                "efficiency": {
                    "prefill_latency_ms": 90.0,
                    "prefill_tokens_per_sec": 6000.0,
                    "dense_prefill_flops": 1000000,
                    "tflops_dense": 0.011,
                },
                "sparsity": {
                    "global": 0.5,
                    "target_sparsity": 0.5,
                    "compression_ratio": 2.0,
                },
            },
        }

        # Should not raise
        pipeline._build_measurement_context()
        pipeline._report_delta()

        # Verify context was added
        assert "measurement_context" in pipeline.results

    def test_report_scalar_deltas(self):
        """Test the scalar delta helper directly."""
        config = self._make_config()
        pipeline = PruningPipeline(config)

        baseline = {"a": 10.0, "b": 20.0, "c": {"nested": 1.0}}
        pruned = {"a": 12.0, "b": 18.0, "c": {"nested": 2.0}}
        sparse = {}

        # Should not raise, should skip nested dict "c"
        pipeline._report_scalar_deltas(baseline, pruned, sparse, "")

    def test_log_results_nested(self):
        """Test that _log_results handles nested dicts without crashing."""
        config = self._make_config()
        pipeline = PruningPipeline(config)

        results = {
            "perplexity_wikitext2": 10.0,
            "efficiency": {
                "prefill_latency_ms": 100.0,
                "total_params": 1000000,
            },
            "sparsity": {
                "global": 0.5,
            },
        }
        # Should not raise
        PruningPipeline._log_results("TEST", results)
