# strategies/structured.py

import torch
from strategies.base_strategy import BaseSparsityStrategy


class StructuredStrategy(BaseSparsityStrategy):
    """
    Prune entire rows (output neurons) or columns (input neurons).
    config.sparsity.structured_dim = 0 -> prune rows  (output features)
    config.sparsity.structured_dim = 1 -> prune cols  (input  features)
    """

    def compute_mask(self, score: torch.Tensor, layer_name: str) -> torch.Tensor:
        sparsity = self._get_sparsity(layer_name)
        dim      = self.config.sparsity.structured_dim
        reduce_dim  = 1 - dim
        row_scores  = score.mean(dim=reduce_dim)

        k         = max(1, int(row_scores.numel() * sparsity))
        threshold = row_scores.kthvalue(k).values
        row_mask  = row_scores > threshold

        if dim == 0:
            return row_mask.unsqueeze(1).expand_as(score)
        else:
            return row_mask.unsqueeze(0).expand_as(score)