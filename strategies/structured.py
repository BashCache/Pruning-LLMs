# strategies/structured.py

import torch
from strategies.base_strategy import BaseSparsityStrategy


class StructuredStrategy(BaseSparsityStrategy):
    """
    Structured 1D Neuron / Channel Sparsity Strategy.
    Computes a 1D binary mask for intermediate neurons/features.
    """

    def compute_mask(self, score: torch.Tensor, layer_name: str) -> torch.Tensor:
        sparsity = self._get_sparsity(layer_name)

        if score.dim() == 2:
            dim_scores = score.mean(dim=1)
        else:
            dim_scores = score

        k         = max(1, int(dim_scores.numel() * sparsity))
        threshold = dim_scores.kthvalue(k).values
        mask_1d   = dim_scores > threshold

        if score.dim() == 2:
            return mask_1d.unsqueeze(1).expand_as(score)
        return mask_1d