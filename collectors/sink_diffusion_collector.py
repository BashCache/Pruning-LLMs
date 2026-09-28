"""
sink_diffusion_collector.py

Sink-Aware Timestep K-FAC statistics collector for discrete diffusion language models.
Modulates forward input activations X and pre-activation outputs H by (1 - sink_mask)
before accumulating input covariance diag(A) and output activation covariance diag(WAW).
"""

import logging
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from collectors.diffusion_collector import DiffusionKFACCollector, TimestepKFACStats

logger = logging.getLogger(__name__)


class SinkAwareDiffusionKFACCollector(DiffusionKFACCollector):
    """
    Extends DiffusionKFACCollector to apply attention sink suppression during
    the forward and backward passes.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_names: List[str],
        device: torch.device,
        full_matrix: bool = False,
        sink_grad: bool = False,
    ):
        super().__init__(model, layer_names, device, full_matrix=full_matrix)
        self.sink_grad = sink_grad
        self._sink_mask: Optional[torch.Tensor] = None

    def set_sink_mask(self, sink_mask: Optional[torch.Tensor]) -> None:
        """Set the soft sink mask of shape (B, seq_len) for the current batch."""
        self._sink_mask = sink_mask

    def clear_sink_mask(self) -> None:
        """Clear sink mask context."""
        self._sink_mask = None

    def _fwd_hook(self, name: str):
        def hook(module, inp, out):
            t = self._current_t
            x = inp[0]
            h = out

            if self._sink_mask is not None:
                # Shape alignment: B, S
                B, S = self._sink_mask.shape
                if x.dim() == 2 and x.shape[0] == B * S:
                    x = x.view(B, S, -1)
                if h.dim() == 2 and h.shape[0] == B * S:
                    h = h.view(B, S, -1)

                mask = (1.0 - self._sink_mask).unsqueeze(-1).to(device=x.device, dtype=x.dtype)
                x = x * mask
                h = h * mask

            if t in self._stats[name]:
                self._stats[name][t].accumulate_forward(x, h)
            if self.full_matrix and name in self._full_stats:
                self._full_stats[name].accumulate_forward(x)
        return hook

    def _bwd_hook(self, name: str):
        def hook(module, grad_in, grad_out):
            t = self._current_t
            if t in self._stats[name]:
                g_out = grad_out[0] if (grad_out and len(grad_out) > 0 and grad_out[0] is not None) else None
                g_in = grad_in[0] if (grad_in and len(grad_in) > 0 and grad_in[0] is not None) else None

                if self.sink_grad and self._sink_mask is not None:
                    B, S = self._sink_mask.shape
                    if g_out is not None:
                        if g_out.dim() == 2 and g_out.shape[0] == B * S:
                            g_out = g_out.view(B, S, -1)
                        mask = (1.0 - self._sink_mask).unsqueeze(-1).to(device=g_out.device, dtype=g_out.dtype)
                        g_out = g_out * mask

                    if g_in is not None and isinstance(g_in, torch.Tensor):
                        if g_in.dim() == 2 and g_in.shape[0] == B * S:
                            g_in = g_in.view(B, S, -1)
                        mask = (1.0 - self._sink_mask).unsqueeze(-1).to(device=g_in.device, dtype=g_in.dtype)
                        g_in = g_in * mask

                if g_out is not None:
                    self._stats[name][t].accumulate_backward(g_in, g_out)

            if self.full_matrix and name in self._full_stats:
                g_out = grad_out[0] if (grad_out and len(grad_out) > 0 and grad_out[0] is not None) else None
                if g_out is not None:
                    self._full_stats[name].accumulate_backward(g_out)
        return hook
