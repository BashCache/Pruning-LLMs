# metrics/sparsity.py

from typing import Dict
import torch
import torch.nn as nn


class SparsityMetrics:

    @staticmethod
    def measure(model: nn.Module) -> Dict[str, float]:
        """
        Returns per-layer sparsity and global sparsity.
        """
        result           = {}
        total_zeros      = 0
        total_params     = 0

        for name, param in model.named_parameters():
            zeros              = (param == 0).sum().item()
            total              = param.numel()
            result[name]       = zeros / total if total > 0 else 0.0
            total_zeros       += zeros
            total_params      += total

        result["global"] = total_zeros / total_params if total_params > 0 else 0.0
        return result