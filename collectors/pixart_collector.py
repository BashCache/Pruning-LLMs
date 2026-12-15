"""
Per-timestep diagonal K-FAC collector for PixArt-Sigma (diffusers ``PixArtTransformer2DModel``).

Same four diagonal statistics as the DiT / LLaDA collectors (``TimestepKFACStats``):
    diag_A    (d_in)   mean x^2           diag_G    (d_out)  mean (dL/dh)^2
    diag_WAW  (d_out)  mean (Wx+b)^2      diag_WtGW (d_in)   mean (dL/dx)^2

Targets (28 blocks x 10 Linear):
    attn1.{to_q,to_k,to_v,to_out.0}   self-attention      (image tokens)
    attn2.{to_q,to_k,to_v,to_out.0}   cross-attention     (q/out: image tokens, k/v: T5 tokens)
    ff.net.0.proj, ff.net.2           MLP
adaLN-single, caption projection, patch embedding and the final layer are excluded.

Cross-attention k/v see the (batch-)padded T5 sequence.  Padded tokens are masked out of the
attention, so they carry no gradient and do not exist in the unpadded pipeline: their rows are
dropped from the k/v statistics (``set_kv_mask``), so each statistic is a mean over real tokens.

Unlike the DiT collector, statistics are kept per (layer, timestep) at the same time, so the
calibration loop can be batch-outer / timestep-inner (needed for trajectory calibration).
"""

import os
import re
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from collectors.diffusion_collector import TimestepKFACStats

PIXART_TARGET_RE = re.compile(
    r"^transformer_blocks\.\d+\.(attn[12]\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.0\.proj|ff\.net\.2)$"
)
KV_RE = re.compile(r"\.attn2\.(to_k|to_v)$")

STORE_NAME = "kfac_store_diag.pt"


def pixart_layer_names(model: nn.Module) -> List[str]:
    return [n for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and PIXART_TARGET_RE.match(n)]


class PixArtKFACCollector:
    """Use as a context manager; call ``set_timestep(t)`` (and ``set_kv_mask``) before each forward."""

    def __init__(self, model: nn.Module, layer_names: List[str], device: torch.device):
        self.model = model
        self.device = device
        self.names = list(layer_names)
        self.is_kv = {n: bool(KV_RE.search(n)) for n in self.names}
        self.stats: Dict[str, Dict[int, TimestepKFACStats]] = {n: {} for n in self.names}
        self.t: Optional[int] = None
        self.kv_mask: Optional[torch.Tensor] = None      # (B, L) bool, True = real token
        self.enabled = True                              # False: hooks are no-ops (e.g. sampling)
        self._hooks: list = []

    def __enter__(self):
        mods = dict(self.model.named_modules())
        for n in self.names:
            self._hooks.append(mods[n].register_forward_hook(self._fwd(n)))
            self._hooks.append(mods[n].register_full_backward_hook(self._bwd(n)))
        return self

    def __exit__(self, *exc):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def set_timestep(self, t: int) -> None:
        self.t = int(t)

    def set_kv_mask(self, mask: Optional[torch.Tensor]) -> None:
        self.kv_mask = None if mask is None else mask.bool()

    def _st(self, name) -> TimestepKFACStats:
        d = self.stats[name]
        if self.t not in d:
            d[self.t] = TimestepKFACStats(self.device)
        return d[self.t]

    def _sel(self, name, x: torch.Tensor) -> torch.Tensor:
        if self.is_kv[name] and self.kv_mask is not None and x.dim() == 3:
            return x[self.kv_mask]                      # (n_real_tokens, d)
        return x

    def _fwd(self, name):
        def hook(module, inp, out):
            if not self.enabled:
                return
            self._st(name).accumulate_forward(self._sel(name, inp[0]), self._sel(name, out))
        return hook

    def _bwd(self, name):
        def hook(module, grad_in, grad_out):
            g_out = grad_out[0] if grad_out else None
            if g_out is None or not self.enabled:
                return
            g_in = grad_in[0] if grad_in else None
            self._st(name).accumulate_backward(
                self._sel(name, g_in) if g_in is not None else None, self._sel(name, g_out))
        return hook

    def finalise(self) -> Dict[str, Dict[int, Dict[str, Optional[torch.Tensor]]]]:
        return {n: {t: s.finalise() for t, s in sorted(d.items())} for n, d in self.stats.items()}


def store_path(mode_dir: str) -> str:
    return os.path.join(mode_dir, STORE_NAME)


def load_kfac_store(mode_dir: str):
    return torch.load(store_path(mode_dir), map_location="cpu")
