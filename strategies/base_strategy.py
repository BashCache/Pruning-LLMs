# strategies/base_strategy.py

from abc import ABC, abstractmethod
import torch
from config.base_config import PruningConfig, SparsityScope

class BaseSparsityStrategy(ABC):

    def __init__(self, config: PruningConfig):
        self.config = config

    @abstractmethod
    def compute_mask(self, score: torch.Tensor, layer_name: str) -> torch.Tensor:
        """
        Given an importance score tensor (same shape as weight),
        return a boolean mask of the same shape.
        True  = keep weight
        False = prune weight
        """
        ...

    def _get_sparsity(self, layer_name: str) -> float:
        cfg = self.config.sparsity
        if cfg.scope == SparsityScope.LAYERWISE_CUSTOM:
            return cfg.layer_sparsity_map.get(layer_name, cfg.target_sparsity)
        return cfg.target_sparsity