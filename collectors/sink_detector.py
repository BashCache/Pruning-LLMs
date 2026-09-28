"""
sink_detector.py

Extracts attention sink tokens in Diffusion Language Models (e.g. LLaDA).
Measures incoming attention mass across all transformer layers and heads,
and derives a continuous soft sink mask:
    m_i = sigmoid(alpha * (mass_i - (mean(mass) + std_factor * std(mass))))
"""

import math
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn


def compute_sink_mask(
    mass: torch.Tensor,
    std_factor: float = 2.0,
    alpha: float = 5.0,
) -> torch.Tensor:
    """
    Compute soft sink mask from attention mass across tokens.

    Parameters
    ----------
    mass : torch.Tensor
        Incoming attention mass per token, shape (batch_size, seq_len).
    std_factor : float
        Threshold multiplier on standard deviation (beta in paper). Default: 2.0.
    alpha : float
        Sigmoid sharpness parameter. Default: 5.0.

    Returns
    -------
    torch.Tensor
        Sink mask in [0, 1], shape (batch_size, seq_len).
    """
    mean = mass.mean(dim=1, keepdim=True)
    std = mass.std(dim=1, keepdim=True, unbiased=False)
    threshold = mean + std_factor * std
    return torch.sigmoid(alpha * (mass - threshold))


class SinkCollector:
    """
    Accumulates incoming attention mass across layers.
    """
    def __init__(self, device: torch.device):
        self.device = device
        self.mass: Optional[torch.Tensor] = None

    def reset(self, batch_size: int, seq_len: int) -> None:
        self.mass = torch.zeros((batch_size, seq_len), device=self.device, dtype=torch.float32)

    def add(self, layer_mass: torch.Tensor) -> None:
        if self.mass is None:
            self.mass = layer_mass.detach().to(device=self.device, dtype=torch.float32)
        else:
            self.mass += layer_mass.detach().to(device=self.device, dtype=torch.float32)


class SinkDetector:
    """
    Non-invasive attention mass extractor for LLaDA transformer blocks.
    Wraps block._scaled_dot_product_attention during a forward pass to
    accumulate incoming attention mass across heads and layers.
    """
    def __init__(
        self,
        model: nn.Module,
        std_factor: float = 2.0,
        alpha: float = 5.0,
    ):
        self.model = model
        self.std_factor = std_factor
        self.alpha = alpha

        # Locate transformer blocks
        if hasattr(model, "model") and hasattr(model.model, "transformer") and hasattr(model.model.transformer, "blocks"):
            self.blocks = model.model.transformer.blocks
        elif hasattr(model, "transformer") and hasattr(model.transformer, "blocks"):
            self.blocks = model.transformer.blocks
        else:
            raise AttributeError("Could not locate transformer.blocks in model.")

        # Determine device
        self.device = next(model.parameters()).device
        self.collector = SinkCollector(self.device)
        self._orig_sdpa: Dict[int, Any] = {}

    @contextmanager
    def activate(self):
        """Context manager to intercept attention computation during forward pass."""
        self._orig_sdpa.clear()
        try:
            for idx, block in enumerate(self.blocks):
                if hasattr(block, "_scaled_dot_product_attention"):
                    orig_fn = block._scaled_dot_product_attention
                    self._orig_sdpa[idx] = orig_fn
                    block._scaled_dot_product_attention = self._make_wrapped_sdpa(orig_fn)
            yield self
        finally:
            for idx, block in enumerate(self.blocks):
                if idx in self._orig_sdpa:
                    block._scaled_dot_product_attention = self._orig_sdpa[idx]
            self._orig_sdpa.clear()

    def _make_wrapped_sdpa(self, orig_fn):
        def wrapped(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
            # q shape: (B, num_q_heads, T, D)
            # k shape: (B, num_kv_heads, T, D)
            B, num_q_heads, T, D = q.shape
            num_kv_heads = k.shape[1]

            layer_mass = torch.zeros((B, T), device=q.device, dtype=torch.float32)
            group_size = max(1, num_q_heads // num_kv_heads)

            # Compute attention mass head-by-head to minimize memory overhead
            for h in range(num_q_heads):
                kv_h = h // group_size
                qh = q[:, h:h+1]
                kh = k[:, kv_h:kv_h+1]
                # (B, 1, T, T)
                scores = torch.matmul(qh.float(), kh.float().transpose(-2, -1)) / math.sqrt(D)
                if attn_mask is not None:
                    # Align mask length if needed
                    mask_slice = attn_mask[:, :, :, :T] if attn_mask.dim() == 4 else attn_mask
                    scores = scores + mask_slice.to(dtype=scores.dtype)
                probs = torch.softmax(scores, dim=-1)
                # Sum over queries (dim=2) to get total attention received by each key token
                layer_mass += probs.sum(dim=2).squeeze(1)

            self.collector.add(layer_mass)
            return orig_fn(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal)

        return wrapped

    @torch.no_grad()
    def capture_sink_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Run forward pass on input_ids to detect attention sinks and return soft sink mask.

        Parameters
        ----------
        input_ids : torch.Tensor
            Batch of token IDs, shape (B, seq_len).
        attention_mask : Optional[torch.Tensor]
            Optional attention mask.

        Returns
        -------
        torch.Tensor
            Soft sink mask of shape (B, seq_len) in [0, 1].
        """
        B, seq_len = input_ids.shape
        self.collector.reset(B, seq_len)

        with self.activate():
            _ = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

        assert self.collector.mass is not None, "Failed to capture attention mass."
        sink_mask = compute_sink_mask(self.collector.mass, self.std_factor, self.alpha)
        return sink_mask
