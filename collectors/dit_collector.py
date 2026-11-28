"""
Per-timestep diagonal K-FAC collector for DiT (diffusers ``DiTTransformer2DModel``).

Same four exact diagonal statistics as the LLM collector (reuses ``TimestepKFACStats``):
    diag_A    (d_in)   mean x^2           diag_G    (d_out)  mean (dL/dh)^2
    diag_WAW  (d_out)  mean (Wx+b)^2      diag_WtGW (d_in)   mean (dL/dx)^2
averaged over all tokens (batch x 256 patches) seen at the current timestep.

Targets (28 blocks x 6 Linear): attn1.{to_q,to_k,to_v,to_out.0}, ff.net.0.proj, ff.net.2.
adaLN modulation, embedders and the final layer are deliberately excluded.

On-disk layout written by the collect script: ONE file per mode, same format as the LLaDA/Dream
stores:
    <out>/<mode>/kfac_store_diag.pt  = {layer_name: {t: {diag_A, diag_WAW, diag_G, diag_WtGW}}}
``load_kfac_store`` loads it.
"""

import os
import re
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from collectors.diffusion_collector import TimestepKFACStats

DIT_TARGET_RE = re.compile(
    r"^transformer_blocks\.\d+\.(attn1\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.0\.proj|ff\.net\.2)$"
)


def dit_layer_names(model: nn.Module) -> List[str]:
    return [n for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and DIT_TARGET_RE.match(n)]


class DiTKFACCollector:
    """Hooks the target Linear layers; ``reset()`` between timesteps, ``finalise()`` after."""

    def __init__(self, model: nn.Module, layer_names: List[str], device: torch.device):
        self.model = model
        self.device = device
        self.names = list(layer_names)
        self._hooks: list = []
        self.stats: Dict[str, TimestepKFACStats] = {n: TimestepKFACStats(device) for n in self.names}

    def __enter__(self):
        mods = dict(self.model.named_modules())
        for n in self.names:
            m = mods[n]
            self._hooks.append(m.register_forward_hook(self._fwd(n)))
            self._hooks.append(m.register_full_backward_hook(self._bwd(n)))
        return self

    def __exit__(self, *exc):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _fwd(self, name):
        def hook(module, inp, out):
            self.stats[name].accumulate_forward(inp[0], out)
        return hook

    def _bwd(self, name):
        def hook(module, grad_in, grad_out):
            g_out = grad_out[0] if grad_out else None
            if g_out is not None:
                g_in = grad_in[0] if grad_in else None
                self.stats[name].accumulate_backward(g_in, g_out)
        return hook

    def reset(self) -> None:
        for s in self.stats.values():
            s.reset()

    def finalise(self) -> Dict[str, Dict[str, Optional[torch.Tensor]]]:
        return {n: s.finalise() for n, s in self.stats.items()}


STORE_NAME = "kfac_store_diag.pt"


def store_path(mode_dir: str) -> str:
    return os.path.join(mode_dir, STORE_NAME)


def load_kfac_store(mode_dir: str) -> Dict[str, Dict[int, Dict[str, torch.Tensor]]]:
    """Load {layer: {t: {diag_A, diag_WAW, diag_G, diag_WtGW}}} from <mode_dir>/kfac_store_diag.pt."""
    return torch.load(store_path(mode_dir), map_location="cpu")
