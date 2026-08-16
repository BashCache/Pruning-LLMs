# strategies/unstructured.py

import torch
from strategies.base_strategy import BaseSparsityStrategy


class UnstructuredStrategy(BaseSparsityStrategy):
    """
    Prune individual weights below the sparsity percentile threshold.
    Works with any scoring method.
    """

    def compute_mask(self, score: torch.Tensor, layer_name: str) -> torch.Tensor:
        sparsity = self._get_sparsity(layer_name)
        if sparsity <= 0.0:
            return torch.ones_like(score, dtype=torch.bool)
        if sparsity >= 1.0:
            return torch.zeros_like(score, dtype=torch.bool)

        flat  = score.flatten()
        k     = max(1, int(flat.numel() * sparsity))
        threshold = flat.kthvalue(k).values
        return score > threshold