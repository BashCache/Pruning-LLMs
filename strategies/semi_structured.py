# strategies/semi_structured.py

import torch
from strategies.base_strategy import BaseSparsityStrategy


class SemiStructuredStrategy(BaseSparsityStrategy):
    """
    N:M sparsity – exactly N zeros in every M consecutive weights along dim=1.
    Default: 2:4 (50 % sparsity, NVIDIA sparse tensor core format).
    """

    def __init__(self, config):
        super().__init__(config)
        self.n = config.sparsity.n
        self.m = config.sparsity.m

    def compute_mask(self, score: torch.Tensor, layer_name: str) -> torch.Tensor:
        original_shape = score.shape
        score_2d = score.reshape(-1, self.m)
        keep     = self.m - self.n
        _, top_idx = score_2d.topk(keep, dim=1)
        mask = torch.zeros_like(score_2d, dtype=torch.bool)
        mask.scatter_(1, top_idx, True)
        return mask.reshape(original_shape)