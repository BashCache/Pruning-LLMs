# collectors/activation_collector.py

import logging
from contextlib import contextmanager
from typing import Dict, List, Optional
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

class ActivationCollector:
    """
    Registers forward hooks to collect input activations for specified layers.
    Used by: Wanda, SliceGPT.

    Memory-efficient: instead of storing all raw activations (which would OOM for
    large models like LLaMA-2-7B), we accumulate only the running sum-of-squares
    per input feature (shape: hidden_dim,) online inside each hook call.
    """

    def __init__(self, model: nn.Module, layer_names: List[str]):
        self.model        = model
        self.layer_names  = set(layer_names)
        # sum_sq[name]      : (hidden_dim,) running sum of x^2 across all tokens
        # token_counts[name]: int, total tokens seen
        self.sum_sq       : Dict[str, torch.Tensor] = {}
        self.token_counts : Dict[str, int]           = {}
        # keep full activations only if explicitly needed (e.g. SliceGPT covariances)
        self._store_full  : bool = False
        self.activations  : Dict[str, List[torch.Tensor]] = {}
        self._hooks       : list = []

    def _make_hook(self, name: str):
        def hook(module, inp, out):
            x = inp[0].detach().float().cpu()   # (B, T, D) or (B*T, D)
            if x.dim() == 3:
                B, T, D = x.shape
                x_flat = x.reshape(-1, D)       # (B*T, D)
            else:
                x_flat = x                      # (N, D)

            # Accumulate sum of squares per feature — O(hidden_dim) memory
            sq = (x_flat ** 2).sum(dim=0)       # (D,)
            if name not in self.sum_sq:
                self.sum_sq[name] = sq
                self.token_counts[name] = x_flat.shape[0]
            else:
                self.sum_sq[name] += sq
                self.token_counts[name] += x_flat.shape[0]

            # Optionally also store raw tensors (for covariance computation)
            if self._store_full:
                self.activations.setdefault(name, []).append(x)
        return hook

    @contextmanager
    def collect(self, store_full: bool = False):
        """Use as context manager; hooks are removed on exit.

        Args:
            store_full: If True, also stores raw activation tensors needed for
                        covariance computation (SliceGPT). Avoid for large models.
        """
        self._store_full = store_full
        for name, module in self.model.named_modules():
            if name in self.layer_names:
                h = module.register_forward_hook(self._make_hook(name))
                self._hooks.append(h)
        try:
            yield self
        finally:
            self._remove_hooks()

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def get_flat_activations(self) -> Dict[str, torch.Tensor]:
        """
        Returns activations as (total_tokens, hidden_dim) tensors.
        Concatenates across all calibration batches.
        Only available if collect(store_full=True) was used.
        """
        if not self._store_full:
            raise RuntimeError(
                "get_flat_activations() requires collect(store_full=True). "
                "Use get_rms_norms() for memory-efficient Wanda-style scoring."
            )
        result = {}
        for name, acts_list in self.activations.items():
            acts = torch.cat(acts_list, dim=0)
            if acts.dim() == 3:                         # (B, T, D)
                acts = acts.reshape(-1, acts.shape[-1]) # (B*T, D)
            result[name] = acts
        return result

    def get_rms_norms(self) -> Dict[str, torch.Tensor]:
        """
        Returns per-input-feature RMS norms, shape (hidden_dim,).
        Computed from the running sum-of-squares; memory is O(hidden_dim) regardless
        of how many calibration samples were processed.
        Used by Wanda as the activation scaling factor.
        """
        result = {}
        for name, sq in self.sum_sq.items():
            n = self.token_counts[name]
            # RMS = sqrt(mean(x^2)) = sqrt(sum_sq / n)
            result[name] = (sq / n).sqrt()
        return result

    def get_covariances(self) -> Dict[str, torch.Tensor]:
        """
        Returns (D, D) covariance matrices.
        Used by SliceGPT for PCA.
        Requires collect(store_full=True).
        """
        flat = self.get_flat_activations()
        result = {}
        for name, acts in flat.items():
            acts = acts.float()
            result[name] = (acts.T @ acts) / acts.shape[0]
        return result