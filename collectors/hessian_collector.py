# collectors/hessian_collector.py

import logging
from contextlib import contextmanager
from typing import Dict, List

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class HessianCollector:
    """
    Accumulates approximate Hessians H = (1/N) * X^T X for linear layers.
    Used by: SparseGPT.
    """

    def __init__(self, model: nn.Module, layer_names: List[str], damp: float = 0.01):
        self.model       = model
        self.layer_names = set(layer_names)
        self.damp        = damp
        self.hessians    : Dict[str, torch.Tensor] = {}
        self.counts      : Dict[str, int]          = {}
        self._hooks      : list                    = []

    def _make_hook(self, name: str):
        def hook(module, inp, out):
            x = inp[0].detach().float()
            if x.dim() == 3:                            # (B, T, D)
                x = x.reshape(-1, x.shape[-1])          # (B*T, D)

            if name not in self.hessians:
                d = x.shape[-1]
                self.hessians[name] = torch.zeros(d, d, device=x.device)
                self.counts[name]   = 0

            self.hessians[name] += x.T @ x
            self.counts[name]   += x.shape[0]
        return hook

    @contextmanager
    def collect(self):
        for name, module in self.model.named_modules():
            if name in self.layer_names:
                h = module.register_forward_hook(self._make_hook(name))
                self._hooks.append(h)
        try:
            yield self
        finally:
            for h in self._hooks:
                h.remove()
            self._hooks.clear()

    def get_hessians(self) -> Dict[str, torch.Tensor]:
        """
        Returns damped, normalised Hessians.
        H_final = H / N  +  damp * mean(diag(H/N)) * I
        """
        result = {}
        for name, H in self.hessians.items():
            H_norm = H / self.counts[name]
            d      = H_norm.diag().mean().item()
            H_norm += self.damp * d * torch.eye(H_norm.shape[0], device=H_norm.device)
            result[name] = H_norm
        return result