"""
K-FAC OBD structured pruning for DiT-XL/2 (diffusers ``DiTTransformer2DModel``).

Pipeline (per kfac store written by collect_calibration_dit.py)
    1. per-layer, per-timestep Kronecker-OBD scores from the diagonal statistics
         row  score (to_q, to_k, to_v, ff.net.0.proj):  s_row[j] = 0.5 * diag_G[j] * diag_WAW[j]
         col  score (to_out.0, ff.net.2)             :  s_col[i] = 0.5 * diag_A[i] * diag_WtGW[i]
       (diag_WAW = E[(Wx+b)^2]: the whole output of the unit, bias included -- the right quantity
        because a pruned row is removed together with its bias.)
    2. weight timesteps (SNR first) and aggregate:   s = sum_t w_t s(t) / sum_t w_t
    3. couple scores into structural units
         MLP channel c : fc1 row c + fc2 column c           (--coupling sum|geometric|mean|down_only)
         attention head: q,k,v rows + to_out.0 columns of the head's 72 channels
    4. keep the top units (per block, or globally), physically slice the Linear layers.

Only attention heads and MLP intermediate channels are pruned.  The hidden width (1152), the
adaLN modulation, the embedders and the final layer are never touched (see PRUNE_EXCLUDED).
"""

import copy
import logging
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

PRUNE_EXCLUDED = (
    "pos_embed.proj (x_embedder), pos_embed sin-cos buffer, norm1.emb.* (t/y embedders), "
    "norm1.linear (adaLN modulation), norm_out, proj_out_1 (final adaLN), proj_out_2 (final linear)"
)

ROW_LAYERS = ("attn1.to_q", "attn1.to_k", "attn1.to_v", "ff.net.0.proj")
COL_LAYERS = ("attn1.to_out.0", "ff.net.2")
_BLOCK_RE = re.compile(r"^transformer_blocks\.(\d+)\.(.+)$")


# ======================================================================== #
#  1. Scores                                                                 #
# ======================================================================== #

def row_score(stats: Dict[str, torch.Tensor]) -> torch.Tensor:
    return 0.5 * stats["diag_G"].double() * stats["diag_WAW"].double()


def col_score(stats: Dict[str, torch.Tensor]) -> torch.Tensor:
    return 0.5 * stats["diag_A"].double() * stats["diag_WtGW"].double()


# ======================================================================== #
#  2. Timestep weighting                                                     #
# ======================================================================== #

def _norm(w: torch.Tensor) -> torch.Tensor:
    return w / w.sum()


def build_t_weights(
    strategy: str,
    timesteps: Sequence[int],
    snr: Sequence[float],
    snr_gamma: float = 5.0,
    decay_tau: float = 0.25,
) -> torch.Tensor:
    """Normalised (sum=1) float64 weights over `timesteps`.  Add a strategy = add a branch."""
    t = torch.tensor(list(timesteps), dtype=torch.float64)
    s = torch.tensor(list(snr), dtype=torch.float64)
    T = float(t.max()) if t.max() > 0 else 1.0
    if strategy == "uniform":
        w = torch.ones_like(t)
    elif strategy == "snr":                      # raw SNR = abar / (1 - abar)
        w = s
    elif strategy == "snr_clip":                 # min-SNR-gamma
        w = torch.clamp(s, max=snr_gamma)
    elif strategy == "inv_linear":               # emphasise low t (clean images)
        w = torch.clamp(1.0 - t / (T + 1.0), min=1e-6)
    elif strategy == "linear_ramp":              # emphasise high t
        w = (t + 1.0) / (T + 1.0)
    elif strategy == "exp_decay":                # exp(-t / (tau * T))
        w = torch.exp(-t / (decay_tau * T))
    else:
        raise ValueError(f"unknown timestep strategy {strategy!r}; options: {STRATEGIES}")
    return _norm(w)


STRATEGIES = ("uniform", "snr", "snr_clip", "inv_linear", "linear_ramp", "exp_decay")


def aggregate_scores(
    kfac_store: Dict[str, Dict[int, Dict[str, torch.Tensor]]],
    layers: Sequence[str],
    timesteps: Sequence[int],
    weights: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """{layer: weighted-sum score vector (float64)} -- row score for ROW_LAYERS, col for COL_LAYERS."""
    out: Dict[str, torch.Tensor] = {}
    for name in layers:
        is_col = any(name.endswith(c) for c in COL_LAYERS)
        fn = col_score if is_col else row_score
        acc = None
        for w, t in zip(weights.tolist(), timesteps):
            s = fn(kfac_store[name][t]) * w
            acc = s if acc is None else acc + s
        out[name] = acc
    return out


# ======================================================================== #
#  3. Structural units                                                       #
# ======================================================================== #

def _blocks(scores: Dict[str, torch.Tensor]) -> List[int]:
    return sorted({int(_BLOCK_RE.match(n).group(1)) for n in scores})


def head_damages(scores, b: int, n_heads: int, head_dim: int, mode: str = "sum") -> torch.Tensor:
    """Per-head damage = sum of that head's q,k,v row scores and to_out column scores."""
    p = f"transformer_blocks.{b}.attn1."
    parts = [scores[p + "to_out.0"]]
    if mode == "sum":
        parts += [scores[p + "to_q"], scores[p + "to_k"], scores[p + "to_v"]]
    elif mode != "o_only":
        raise ValueError(f"unknown head_score {mode!r}")
    return sum(x.view(n_heads, head_dim).sum(dim=1) for x in parts)


def mlp_channel_scores(scores, b: int, coupling: str) -> torch.Tensor:
    up = scores[f"transformer_blocks.{b}.ff.net.0.proj"]
    down = scores[f"transformer_blocks.{b}.ff.net.2"]
    if coupling == "sum":
        return up + down
    if coupling == "geometric":
        return torch.sqrt(torch.clamp(up * down, min=0.0))
    if coupling == "mean":
        return 0.5 * (up + down)
    if coupling == "down_only":
        return down
    raise ValueError(f"unknown coupling {coupling!r}")


def n_to_prune(n_units: int, ratio: float) -> int:
    """round-to-nearest; at least one unit is always kept."""
    return min(n_units - 1, int(round(n_units * ratio)))


def select_units(
    unit_scores: Dict[int, torch.Tensor],     # block -> 1-D score (higher = more important)
    ratio: float,
    scope: str,
    min_keep_frac: float = 0.0,
) -> Dict[int, torch.Tensor]:
    """Return {block: sorted LongTensor of KEPT unit indices}.  >=1 unit/block is always kept;
    with scope='global', each block also keeps at least ceil(min_keep_frac * units)."""
    keep: Dict[int, torch.Tensor] = {}
    if scope == "layer":
        for b, s in unit_scores.items():
            k = s.numel() - n_to_prune(s.numel(), ratio)
            keep[b] = torch.topk(s, k).indices.sort().values
        return keep
    if scope != "global":
        raise ValueError(f"unknown scope {scope!r}")
    entries = [(float(v), b, i) for b, s in unit_scores.items() for i, v in enumerate(s.tolist())]
    total = len(entries)
    n_prune = int(round(total * ratio))
    entries.sort(key=lambda e: e[0])                       # ascending: least important first
    alive = {b: s.numel() for b, s in unit_scores.items()}
    floor = {b: max(1, math.ceil(min_keep_frac * s.numel())) for b, s in unit_scores.items()}
    pruned = {b: set() for b in unit_scores}
    done = 0
    for v, b, i in entries:
        if done >= n_prune:
            break
        if alive[b] <= floor[b]:
            continue
        pruned[b].add(i); alive[b] -= 1; done += 1
    for b, s in unit_scores.items():
        keep[b] = torch.tensor([i for i in range(s.numel()) if i not in pruned[b]], dtype=torch.long)
    return keep


def plan_pruning(
    scores: Dict[str, torch.Tensor],
    n_heads: int,
    head_dim: int,
    attn_ratio: float,
    mlp_ratio: float,
    scope: str = "layer",
    coupling: str = "sum",
    head_score: str = "sum",
    min_keep_frac: float = 0.0,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    blocks = _blocks(scores)
    hd = {b: head_damages(scores, b, n_heads, head_dim, head_score) for b in blocks}
    ch = {b: mlp_channel_scores(scores, b, coupling) for b in blocks}
    return (select_units(hd, attn_ratio, scope, min_keep_frac),
            select_units(ch, mlp_ratio, scope, min_keep_frac))


# ======================================================================== #
#  4. Physical slicing                                                       #
# ======================================================================== #

def _slice_linear(lin: nn.Linear, idx: torch.Tensor, dim: int) -> nn.Linear:
    """dim=0: keep output rows (+bias); dim=1: keep input columns (bias untouched)."""
    W = lin.weight.data
    idx = idx.to(W.device)
    if dim == 0:
        new = nn.Linear(lin.in_features, len(idx), bias=lin.bias is not None,
                        device=W.device, dtype=W.dtype)
        new.weight.data.copy_(W[idx])
        if lin.bias is not None:
            new.bias.data.copy_(lin.bias.data[idx])
    else:
        new = nn.Linear(len(idx), lin.out_features, bias=lin.bias is not None,
                        device=W.device, dtype=W.dtype)
        new.weight.data.copy_(W[:, idx])
        if lin.bias is not None:
            new.bias.data.copy_(lin.bias.data)
    new.requires_grad_(lin.weight.requires_grad)
    return new


def apply_structured_pruning(
    model: nn.Module,
    keep_heads: Dict[int, torch.Tensor],
    keep_channels: Dict[int, torch.Tensor],
) -> nn.Module:
    """In-place: slice every block's attention heads and MLP channels to the kept indices."""
    for b, blk in enumerate(model.transformer_blocks):
        attn = blk.attn1
        hd = attn.inner_dim // attn.heads
        if b in keep_heads and len(keep_heads[b]) < attn.heads:
            kh = keep_heads[b].sort().values
            idx = (kh.unsqueeze(1) * hd + torch.arange(hd)).reshape(-1)
            attn.to_q = _slice_linear(attn.to_q, idx, 0)
            attn.to_k = _slice_linear(attn.to_k, idx, 0)
            attn.to_v = _slice_linear(attn.to_v, idx, 0)
            attn.to_out[0] = _slice_linear(attn.to_out[0], idx, 1)
            attn.heads = len(kh)
            attn.inner_dim = len(kh) * hd
            attn.inner_kv_dim = len(kh) * hd
            attn.sliceable_head_dim = len(kh)
        if b in keep_channels and len(keep_channels[b]) < blk.ff.net[0].proj.out_features:
            kc = keep_channels[b].sort().values
            blk.ff.net[0].proj = _slice_linear(blk.ff.net[0].proj, kc, 0)
            blk.ff.net[2] = _slice_linear(blk.ff.net[2], kc, 1)
    return model


# ======================================================================== #
#  Reporting                                                                 #
# ======================================================================== #

def count_params(model: nn.Module) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    # diffusers keeps one copy of the t/y embedders in EVERY block; the original DiT shares one.
    emb = sum(p.numel() for p in model.transformer_blocks[0].norm1.emb.parameters())
    dedup = total - (len(model.transformer_blocks) - 1) * emb
    return {"diffusers_total": total, "original_equivalent": dedup}


def count_block_macs(model: nn.Module, tokens: int = 256) -> int:
    """Approximate multiply-accumulates of the attention+MLP linears and the attention matmuls."""
    macs = 0
    for blk in model.transformer_blocks:
        a = blk.attn1
        for lin in (a.to_q, a.to_k, a.to_v, a.to_out[0], blk.ff.net[0].proj, blk.ff.net[2]):
            macs += tokens * lin.in_features * lin.out_features
        macs += 2 * tokens * tokens * a.inner_dim            # QK^T and AV
    return macs


def load_pruned_dit(run_dir: str, device: str = "cpu", from_state_dict: bool = True) -> nn.Module:
    """
    Rebuild a pruned DiT from <run_dir>/pruned_dit.pt: load the base model, slice it to the saved
    kept heads / channels, then (if present and from_state_dict) load pruned_state_dict.pt.
    """
    import os
    from diffusers import DiTTransformer2DModel

    cfg = torch.load(os.path.join(run_dir, "pruned_dit.pt"), map_location="cpu")
    model = DiTTransformer2DModel.from_pretrained(cfg["base_model"], subfolder="transformer")
    apply_structured_pruning(
        model,
        {int(b): torch.tensor(v) for b, v in cfg["keep_heads"].items()},
        {int(b): torch.tensor(v) for b, v in cfg["keep_channels"].items()},
    )
    sd = os.path.join(run_dir, "pruned_state_dict.pt")
    if from_state_dict and os.path.exists(sd):
        model.load_state_dict(torch.load(sd, map_location="cpu"))
    return model.to(device).eval()
