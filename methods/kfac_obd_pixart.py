"""
K-FAC OBD structured pruning for PixArt-Sigma (diffusers ``PixArtTransformer2DModel``).

Same scoring as methods/kfac_obd_dit.py (reused from there):
    row score (to_q, to_k, to_v, ff.net.0.proj):  s_row[j] = 0.5 * diag_G[j] * diag_WAW[j]
    col score (to_out.0, ff.net.2)             :  s_col[i] = 0.5 * diag_A[i] * diag_WtGW[i]
    timestep aggregation s = sum_t w_t s(t)  (w from build_t_weights, normalised)

Structural units per block (each with its own sparsity):
    self-attention head  h : attn1 q,k,v rows + attn1.to_out.0 columns of the head's 72 channels
    cross-attention head h : attn2 q,k,v rows (k/v read the T5 tokens) + attn2.to_out.0 columns
    MLP channel          c : ff.net.0.proj row c + ff.net.2 column c   (--coupling)
PixArt-Sigma is plain multi-head attention (16 heads x 72, no GQA, no KV compression in the
512-MS checkpoint), so one head = one contiguous 72-channel slice of q/k/v/out.

Never pruned: hidden width (1152), adaln_single (+ the per-block scale_shift_table),
caption_projection, pos_embed, norm_out / proj_out.
"""

import os
import re
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from methods.kfac_obd_dit import (  # noqa: F401  (re-exported for prune_pixart.py)
    STRATEGIES,
    _slice_linear,
    build_t_weights,
    col_score,
    mlp_channel_scores,
    row_score,
    select_units,
)

PRUNE_EXCLUDED = ("pos_embed, adaln_single (timestep embedder + t_block), per-block scale_shift_table, "
                  "caption_projection, norm_out, proj_out, hidden width")
COL_SUFFIXES = ("to_out.0", "ff.net.2")
_BLOCK_RE = re.compile(r"^transformer_blocks\.(\d+)\.(.+)$")


def is_col_layer(name: str) -> bool:
    return name.endswith(COL_SUFFIXES)


def aggregate_scores(store, layers: Sequence[str], timesteps: Sequence[int],
                     weights: torch.Tensor) -> Dict[str, torch.Tensor]:
    out = {}
    for name in layers:
        fn = col_score if is_col_layer(name) else row_score
        acc = None
        for w, t in zip(weights.tolist(), timesteps):
            s = fn(store[name][t]) * w
            acc = s if acc is None else acc + s
        out[name] = acc
    return out


def head_damages(scores, b: int, attn: str, n_heads: int, head_dim: int, mode: str = "sum"):
    p = f"transformer_blocks.{b}.{attn}."
    parts = [scores[p + "to_out.0"]]
    if mode == "sum":
        parts += [scores[p + "to_q"], scores[p + "to_k"], scores[p + "to_v"]]
    elif mode != "o_only":
        raise ValueError(f"unknown head_score {mode!r}")
    return sum(x.view(n_heads, head_dim).sum(dim=1) for x in parts)


def plan_pruning(scores, n_heads: int, head_dim: int, self_ratio: float, cross_ratio: float,
                 mlp_ratio: float, scope: str = "layer", coupling: str = "sum",
                 head_score: str = "sum", min_keep_frac: float = 0.0):
    """Returns ({block: kept self heads}, {block: kept cross heads}, {block: kept MLP channels})."""
    blocks = sorted({int(_BLOCK_RE.match(n).group(1)) for n in scores})
    sh = {b: head_damages(scores, b, "attn1", n_heads, head_dim, head_score) for b in blocks}
    ch = {b: head_damages(scores, b, "attn2", n_heads, head_dim, head_score) for b in blocks}
    mc = {b: mlp_channel_scores(scores, b, coupling) for b in blocks}
    return (select_units(sh, self_ratio, scope, min_keep_frac),
            select_units(ch, cross_ratio, scope, min_keep_frac),
            select_units(mc, mlp_ratio, scope, min_keep_frac))


def _prune_attn(attn, keep: torch.Tensor) -> None:
    hd = attn.inner_dim // attn.heads
    kh = keep.sort().values
    idx = (kh.unsqueeze(1) * hd + torch.arange(hd)).reshape(-1)
    attn.to_q = _slice_linear(attn.to_q, idx, 0)
    attn.to_k = _slice_linear(attn.to_k, idx, 0)
    attn.to_v = _slice_linear(attn.to_v, idx, 0)
    attn.to_out[0] = _slice_linear(attn.to_out[0], idx, 1)
    attn.heads = len(kh)
    attn.inner_dim = len(kh) * hd
    attn.inner_kv_dim = len(kh) * hd
    attn.sliceable_head_dim = len(kh)


def apply_structured_pruning(model: nn.Module, keep_self: Dict[int, torch.Tensor],
                             keep_cross: Dict[int, torch.Tensor],
                             keep_channels: Dict[int, torch.Tensor]) -> nn.Module:
    """In-place physical slicing of every block's heads / MLP channels to the kept indices."""
    for b, blk in enumerate(model.transformer_blocks):
        if b in keep_self and len(keep_self[b]) < blk.attn1.heads:
            _prune_attn(blk.attn1, keep_self[b])
        if b in keep_cross and len(keep_cross[b]) < blk.attn2.heads:
            _prune_attn(blk.attn2, keep_cross[b])
        if b in keep_channels and len(keep_channels[b]) < blk.ff.net[0].proj.out_features:
            kc = keep_channels[b].sort().values
            blk.ff.net[0].proj = _slice_linear(blk.ff.net[0].proj, kc, 0)
            blk.ff.net[2] = _slice_linear(blk.ff.net[2], kc, 1)
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_block_macs(model: nn.Module, img_tokens: int = 1024, txt_tokens: int = 300) -> int:
    """Approximate MACs of the block linears + attention matmuls for one sample."""
    macs = 0
    for blk in model.transformer_blocks:
        a1, a2 = blk.attn1, blk.attn2
        for lin in (a1.to_q, a1.to_k, a1.to_v, a1.to_out[0], a2.to_q, a2.to_out[0],
                    blk.ff.net[0].proj, blk.ff.net[2]):
            macs += img_tokens * lin.in_features * lin.out_features
        for lin in (a2.to_k, a2.to_v):
            macs += txt_tokens * lin.in_features * lin.out_features
        macs += 2 * img_tokens * img_tokens * a1.inner_dim + 2 * img_tokens * txt_tokens * a2.inner_dim
    return macs


def load_pruned_pixart(run_dir: str, device: str = "cpu", dtype=torch.float32,
                       from_state_dict: bool = True) -> nn.Module:
    """Rebuild a pruned PixArt transformer from <run_dir>/pruned_pixart.pt (+ pruned_state_dict.pt)."""
    from diffusers import PixArtTransformer2DModel
    cfg = torch.load(os.path.join(run_dir, "pruned_pixart.pt"), map_location="cpu")
    model = PixArtTransformer2DModel.from_pretrained(cfg["base_model"], subfolder="transformer",
                                                     torch_dtype=torch.float32)
    conv = lambda d: {int(b): torch.tensor(v, dtype=torch.long) for b, v in d.items()}
    apply_structured_pruning(model, conv(cfg["keep_self_heads"]), conv(cfg["keep_cross_heads"]),
                             conv(cfg["keep_channels"]))
    sd = os.path.join(run_dir, "pruned_state_dict.pt")
    if from_state_dict and os.path.exists(sd):
        model.load_state_dict(torch.load(sd, map_location="cpu"))
    return model.to(device=device, dtype=dtype).eval()
