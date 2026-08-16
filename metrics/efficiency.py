# metrics/efficiency.py

import logging
import time
from typing import Dict, Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

#TODO: Latency metrics needs to be properly implemented. 

class EfficiencyMetrics:

    @staticmethod
    def measure(model: nn.Module, seq_len: int = 512, device: str = "cuda") -> Dict[str, Any]:
        results = {}
        results["parameter_count"]     = EfficiencyMetrics.count_params(model)
        results["nonzero_params"]      = EfficiencyMetrics.count_nonzero(model)
        results["model_size_mb"]       = EfficiencyMetrics.model_size_mb(model)
        results["latency_ms"]          = EfficiencyMetrics.measure_latency(model, seq_len, device)
        results["estimated_flops"]     = EfficiencyMetrics.estimate_flops(model, seq_len)
        return results

    @staticmethod
    def count_params(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters())

    @staticmethod
    def count_nonzero(model: nn.Module) -> int:
        return sum(p.count_nonzero().item() for p in model.parameters())

    @staticmethod
    def model_size_mb(model: nn.Module) -> float:
        total_bytes = sum(
            p.numel() * p.element_size() for p in model.parameters()
        )
        return total_bytes / (1024 ** 2)

    @staticmethod
    def measure_latency(
        model    : nn.Module,
        seq_len  : int  = 512,
        device   : str  = "cuda",
        warmup   : int  = 3,
        repeats  : int  = 10,
    ) -> float:
        """Average inference latency in milliseconds."""
        dummy = torch.randint(0, 1000, (1, seq_len)).to(device)
        model.eval()

        with torch.no_grad():
            for _ in range(warmup):
                model(dummy)

            if device == "cuda":
                torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(repeats):
                model(dummy)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

        return (t1 - t0) / repeats * 1000   # ms

    @staticmethod
    def estimate_flops(model: nn.Module, seq_len: int = 512) -> int:
        """
        Rough FLOPs estimate: 2 * input_features * output_features * seq_len
        for every Linear layer.
        """
        total = 0
        for module in model.modules():
            if isinstance(module, nn.Linear):
                total += 2 * module.in_features * module.out_features * seq_len
        return total