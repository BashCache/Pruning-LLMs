"""
Shared utilities for Experiments 1-7:
  - Config loading, seeding, git code version, result serialization
  - TinyDiffusionTransformer (float64/double-backward safe) & real HF model loading
  - Dropout disabling & double-backward-safe eager attention enforcement
  - Disjoint calibration / validation / evaluation data loaders
  - Validation-split damping alpha selection (with lambda > -lambda_min guard)
  - Rank correlation (Spearman, Kendall), top-k/bottom-k overlap, bootstrap 95% CI
"""

from __future__ import annotations

import datetime
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kfac_vs_hessian.curvature import (
    BlockSpec,
    CurvatureEstimator,
    DiagFisherEstimator,
    EKFACEstimator,
    ExactHessianEstimator,
    KFACEstimator,
    OBDEstimator,
    OBSEstimator,
    SparseGPTEstimator,
    WoodFisherEstimator,
    compute_damping_value,
    default_sampled_label_loss,
)


# ---------------------------------------------------------------------------
# Reproducibility, Config, Metadata
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_code_version() -> Dict[str, Any]:
    """Capture git commit and dirty state for result provenance."""
    try:
        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
        status = (
            subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
        return {"git_commit": commit, "git_dirty": bool(status)}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": None}


def save_result(
    output_path: str | Path,
    payload: Dict[str, Any],
    config: Dict[str, Any],
    seed: int,
) -> Path:
    """Save experiment result JSON with config, seed, timestamp, and code version."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": seed,
        "code_version": get_code_version(),
        "config": config,
        "results": payload,
    }
    with open(out, "w") as f:
        json.dump(record, f, indent=2, default=str)
    return out


# ---------------------------------------------------------------------------
# Statistics & Rank Metrics (pure torch/numpy, no scipy required)
# ---------------------------------------------------------------------------

def _rankdata_avg_ties(x: np.ndarray) -> np.ndarray:
    """Compute average ranks (1-based) handling ties cleanly."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_x = x[order]
    n = len(x)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 2 or np.all(ax == ax[0]) or np.all(ay == ay[0]):
        return float("nan")
    rx = _rankdata_avg_ties(ax)
    ry = _rankdata_avg_ties(ay)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau-b correlation handling ties."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    n = ax.size
    if n < 2:
        return float("nan")
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = ax[i] - ax[j]
            dy = ay[i] - ay[j]
            if dx == 0 and dy == 0:
                ties_x += 1
                ties_y += 1
            elif dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt(float((concordant + discordant + ties_x) * (concordant + discordant + ties_y)))
    return float((concordant - discordant) / denom) if denom > 0 else float("nan")


def topk_overlap(pred: Sequence[float], true: Sequence[float], k: int) -> float:
    ap = np.asarray(pred, dtype=np.float64)
    at = np.asarray(true, dtype=np.float64)
    k = max(1, min(int(k), ap.size))
    top_p = set(np.argsort(ap)[-k:].tolist())
    top_t = set(np.argsort(at)[-k:].tolist())
    return float(len(top_p & top_t)) / float(k)


def bottomk_overlap(pred: Sequence[float], true: Sequence[float], k: int) -> float:
    ap = np.asarray(pred, dtype=np.float64)
    at = np.asarray(true, dtype=np.float64)
    k = max(1, min(int(k), ap.size))
    bot_p = set(np.argsort(ap)[:k].tolist())
    bot_t = set(np.argsort(at)[:k].tolist())
    return float(len(bot_p & bot_t)) / float(k)


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    arr = np.asarray([v for v in values if v is not None and not math.isnan(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan"), "n": 0}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "std": 0.0, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = arr[idx].mean(axis=1)
    alpha = 0.5 * (1.0 - ci)
    low, high = np.quantile(boots, [alpha, 1.0 - alpha])
    return {
        "mean": mean,
        "ci_low": float(low),
        "ci_high": float(high),
        "std": std,
        "n": int(arr.size),
    }


def trapezoidal_auc(xs: Sequence[float], ys: Sequence[float]) -> float:
    pairs = sorted(zip(xs, ys), key=lambda p: p[0])
    if len(pairs) < 2:
        return float(pairs[0][1]) if pairs else float("nan")
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pairs[:-1], pairs[1:]):
        area += 0.5 * (x1 - x0) * (y0 + y1)
    return float(area)


# ---------------------------------------------------------------------------
# Tiny Double-Backward-Safe Discrete Diffusion Transformer
# ---------------------------------------------------------------------------

class TinyAttention(nn.Module):
    """Explicit eager multi-head self-attention (supports double backward in float64)."""

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.attn_qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.attn_out = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.attn_qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # (B, L, H, hd)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v).transpose(1, 2).reshape(B, L, D)
        return self.attn_out(ctx)


class TinyBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size)
        self.attn = TinyAttention(hidden_size, num_heads)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.mlp_up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.mlp_down = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        h = F.gelu(self.mlp_up(self.ln2(x)))
        x = x + self.mlp_down(h)
        return x


class TinyDiffusionTransformer(nn.Module):
    """Small bidirectional transformer supporting masked diffusion & double backward."""

    def __init__(
        self,
        vocab_size: int = 32,
        hidden_size: int = 16,
        num_layers: int = 2,
        num_heads: int = 2,
        intermediate_size: int = 24,
        max_seq_len: int = 64,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_seq_len, hidden_size))
        self.blocks = nn.ModuleList(
            [TinyBlock(hidden_size, num_heads, intermediate_size) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, L = input_ids.shape
        x = self.tok_emb(input_ids) + self.pos_emb[:, :L, :]
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm(x))


def disable_dropout(model: nn.Module) -> None:
    """Disable all dropout layers/configs as required by SKILL.md."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    if hasattr(model, "config"):
        for attr in ("dropout", "attention_dropout", "embd_pdrop", "resid_pdrop", "hidden_dropout"):
            if hasattr(model.config, attr):
                setattr(model.config, attr, 0.0)


def enforce_double_backward_attention() -> None:
    """Ensure PyTorch SDPA uses the math kernel (flash/mem_efficient lack double backward)."""
    if hasattr(torch.backends, "cuda"):
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        except Exception:
            pass


def build_model_and_tokenizer(cfg: Dict[str, Any]):
    """Load either the tiny test transformer or a real HF checkpoint."""
    enforce_double_backward_attention()
    mcfg = cfg["model"]
    name = mcfg["name_or_path"]
    dtype_str = mcfg.get("dtype", "float32")
    dtype = getattr(torch, dtype_str)
    device = mcfg.get("device", "cpu")

    if name == "tiny_diffusion_transformer":
        model = TinyDiffusionTransformer(
            vocab_size=int(mcfg.get("vocab_size", 32)),
            hidden_size=int(mcfg.get("hidden_size", 16)),
            num_layers=int(mcfg.get("num_layers", 2)),
            num_heads=int(mcfg.get("num_heads", 2)),
            intermediate_size=int(mcfg.get("intermediate_size", 24)),
            max_seq_len=max(64, int(mcfg.get("seq_len", 16))),
        ).to(device=device, dtype=dtype)
        disable_dropout(model)
        return model, None

    # Real HuggingFace / LLaDA / Dream model
    if "llada" in name.lower():
        from utils.model_utils import load_llada_model_and_tokenizer

        model, tokenizer = load_llada_model_and_tokenizer(
            name, dtype=dtype_str, device=device, trust_remote_code=True
        )
    else:
        from transformers import AutoTokenizer
        from utils.model_utils import _resolve_model_class

        tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        model_cls = _resolve_model_class(name, trust_remote_code=True)
        model = model_cls.from_pretrained(
            name,
            torch_dtype=dtype,
            attn_implementation=mcfg.get("attn_implementation", "eager"),
            trust_remote_code=True,
        ).to(device)
    if mcfg.get("disable_dropout", True):
        disable_dropout(model)
    return model, tokenizer


def resolve_mask_token_id(
    cfg: Dict[str, Any],
    model: Optional[nn.Module] = None,
    tokenizer: Any = None,
) -> int:
    """Resolve diffusion [MASK] token id from config, model config, or tokenizer."""
    val = cfg.get("model", {}).get("mask_token_id")
    if val is not None:
        return int(val)
    if model is not None and getattr(getattr(model, "config", None), "mask_token_id", None) is not None:
        return int(model.config.mask_token_id)
    if tokenizer is not None:
        from data.diffusion_calibration import get_mask_token_id

        return int(get_mask_token_id(tokenizer))
    vocab_size = int(cfg.get("model", {}).get("vocab_size", 32))
    return vocab_size - 1


# ---------------------------------------------------------------------------
# Disjoint Diffusion / LM Data Splits & Loss Functions
# ---------------------------------------------------------------------------

def _make_diffusion_batches(
    clean_seqs: torch.Tensor,
    mask_token_id: int,
    timesteps: Sequence[int],
    total_timesteps: int,
    batch_size: int,
    seed: int,
    protect_ends: bool = False,
) -> List[Dict[str, torch.Tensor]]:
    """Create deterministic masked-diffusion batches with fixed noise seeds."""
    device = clean_seqs.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    batches: List[Dict[str, torch.Tensor]] = []
    n = clean_seqs.shape[0]
    for i in range(0, n, batch_size):
        chunk = clean_seqs[i : i + batch_size]
        t = int(timesteps[(i // max(batch_size, 1)) % len(timesteps)])
        r = float(t) / float(max(total_timesteps, 1))
        rand = torch.rand(chunk.shape, generator=gen, device=device)
        mask = rand < r
        if protect_ends and chunk.shape[1] > 2:
            mask[:, 0] = False
            mask[:, -1] = False
        # Ensure at least one masked token per sequence so loss is always well-defined
        for b in range(chunk.shape[0]):
            if mask[b].sum().item() == 0:
                pos = 1 if (protect_ends and chunk.shape[1] > 2) else 0
                mask[b, pos] = True
        noisy = chunk.clone()
        noisy[mask] = mask_token_id
        batches.append({"noisy_ids": noisy, "clean_ids": chunk, "mask": mask, "t": torch.tensor(t)})
    return batches


def build_disjoint_splits(
    cfg: Dict[str, Any],
    tokenizer: Any = None,
    seed: int = 42,
    model: Optional[nn.Module] = None,
) -> Dict[str, List[Dict[str, torch.Tensor]]]:
    """
    Build strictly disjoint (cal, val, eval) splits with fixed masking noise.
    For tiny models, generates deterministic structured synthetic sequences.
    For real HF models, uses repo data loaders with disjoint sample slices.
    """
    mcfg = cfg["model"]
    dcfg = cfg["data"]
    device = torch.device(mcfg.get("device", "cpu"))
    seq_len = int(dcfg.get("seq_len", 16))
    batch_size = int(dcfg.get("batch_size", 2))
    n_cal = int(dcfg.get("cal_samples", 8))
    n_val = int(dcfg.get("val_samples", 4))
    n_eval = int(dcfg.get("eval_samples", 6))
    total_samples = n_cal + n_val + n_eval
    total_timesteps = int(mcfg.get("total_timesteps", 1000))
    is_diff = bool(mcfg.get("is_diffusion", True))
    protect_ends = bool(mcfg.get("shift_logits", False))
    mask_id = resolve_mask_token_id(cfg, model=model, tokenizer=tokenizer)

    if mcfg["name_or_path"] == "tiny_diffusion_transformer":
        gen = torch.Generator(device="cpu").manual_seed(seed + 999)
        # Generate correlated patterns (next-token / bi-gram structure) so curvature is non-trivial
        seqs = torch.randint(0, mask_id, (total_samples, seq_len), generator=gen)
        for pos in range(1, seq_len):
            # Mix deterministic modulo relation + random tokens
            keep_rand = torch.rand((total_samples,), generator=gen) < 0.4
            det = (seqs[:, pos - 1] + 3) % mask_id
            seqs[:, pos] = torch.where(keep_rand, seqs[:, pos], det)
        seqs = seqs.to(device)
    else:
        assert tokenizer is not None
        from data.diffusion_calibration import get_diffusion_calibration_loader

        loader = get_diffusion_calibration_loader(
            dataset_name=dcfg.get("cal_dataset", "c4"),
            num_samples=total_samples,
            seq_len=seq_len,
            batch_size=1,
            seed=seed,
            tokenizer=tokenizer,
        )
        rows = [b["input_ids"].squeeze(0) for b in loader][:total_samples]
        seqs = torch.stack(rows, dim=0).to(device)

    cal_seqs = seqs[:n_cal]
    val_seqs = seqs[n_cal : n_cal + n_val]
    eval_seqs = seqs[n_cal + n_val : n_cal + n_val + n_eval]

    if is_diff:
        step = max(1, total_timesteps // 8)
        timesteps = list(range(step, total_timesteps + 1, step))
        return {
            "cal": _make_diffusion_batches(
                cal_seqs, mask_id, timesteps, total_timesteps, batch_size, seed + 1, protect_ends=protect_ends
            ),
            "val": _make_diffusion_batches(
                val_seqs, mask_id, timesteps, total_timesteps, batch_size, seed + 2, protect_ends=protect_ends
            ),
            "eval": _make_diffusion_batches(
                eval_seqs, mask_id, timesteps, total_timesteps, batch_size, seed + 3, protect_ends=protect_ends
            ),
        }

    def _lm_batches(t: torch.Tensor) -> List[Dict[str, torch.Tensor]]:
        return [
            {"input_ids": t[i : i + batch_size], "clean_ids": t[i : i + batch_size]}
            for i in range(0, t.shape[0], batch_size)
        ]

    return {"cal": _lm_batches(cal_seqs), "val": _lm_batches(val_seqs), "eval": _lm_batches(eval_seqs)}


def make_loss_fn(is_diffusion: bool = True, shift_logits: bool = False):
    """Build exact differentiable loss function for model & batch."""

    def loss_fn(model: nn.Module, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if is_diffusion:
            inp = batch["noisy_ids"]
            tgt = batch["clean_ids"]
            mask = batch.get("mask")
            out = model(inp)
            logits = out.logits if hasattr(out, "logits") else out
            if shift_logits:
                logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
            # Cast to float32 before the loss: bf16 cross-entropy quantises losses to
            # ~0.02-0.03 near 3-5, too coarse for single-row effects (Exp 2/4).
            B, L, V = logits.shape
            logits_flat = logits.reshape(B * L, V).float()
            tgt_flat = tgt.reshape(B * L)
            if mask is not None and mask.sum().item() > 0:
                m_flat = mask.reshape(B * L)
                return F.cross_entropy(logits_flat[m_flat], tgt_flat[m_flat], reduction="mean")
            return F.cross_entropy(logits_flat, tgt_flat, reduction="mean")

        inp = batch["input_ids"]
        out = model(inp)
        logits = out.logits if hasattr(out, "logits") else out
        shift_l = logits[:, :-1, :].float().contiguous()
        shift_y = inp[:, 1:].contiguous()
        return F.cross_entropy(shift_l.reshape(-1, shift_l.shape[-1]), shift_y.reshape(-1), reduction="mean")

    return loss_fn


def make_sampled_loss_fn(is_diffusion: bool = True, shift_logits: bool = False):
    """Sampled-label loss for Fisher estimators (KFAC, DiagFisher, EKFAC)."""

    def sampled_loss_fn(model: nn.Module, batch: Dict[str, torch.Tensor], gen: Optional[torch.Generator]) -> torch.Tensor:
        if is_diffusion:
            return default_sampled_label_loss(model, batch, generator=gen, shift_logits=shift_logits)
        inp = batch["input_ids"]
        out = model(inp)
        logits = out.logits if hasattr(out, "logits") else out
        shift_l = logits[:, :-1, :].float().contiguous()
        flat_l = shift_l.reshape(-1, shift_l.shape[-1])
        probs = F.softmax(flat_l.detach(), dim=-1)
        sampled = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
        return F.cross_entropy(flat_l, sampled, reduction="mean")

    return sampled_loss_fn


def evaluate_loss_and_ppl(
    model: nn.Module,
    batches: List[Dict[str, torch.Tensor]],
    loss_fn,
) -> Dict[str, float]:
    """Compute average loss and perplexity (or masked-diffusion likelihood bound exp(NLL))."""
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for batch in batches:
            l = float(loss_fn(model, batch).item())
            total_loss += l
            count += 1
    mean_loss = total_loss / max(count, 1)
    ppl = math.exp(min(mean_loss, 20.0))
    return {"loss": mean_loss, "ppl": ppl}


# ---------------------------------------------------------------------------
# Estimator Factory & Validation Damping Selection
# ---------------------------------------------------------------------------

def build_estimator(
    method: str,
    block: BlockSpec,
    cfg: Dict[str, Any],
    seed: int = 42,
) -> CurvatureEstimator:
    ccfg = cfg["curvature"]
    mcfg = cfg["model"]
    lcfg = cfg["layers"]
    reduction = ccfg.get("reduction", "mean")
    max_p = int(lcfg.get("explicit_hessian_max_params", 5000))
    shift = bool(mcfg.get("shift_logits", False))

    if method == "exact_hessian":
        return ExactHessianEstimator(
            block,
            reduction=reduction,
            explicit_max_params=max_p,
            hutchinson_probes=int(ccfg.get("obd_hutchinson_probes", 32)),
            seed=seed,
        )
    if method == "obd":
        return OBDEstimator(
            block,
            reduction=reduction,
            explicit_max_params=max_p,
            hutchinson_probes=int(ccfg.get("obd_hutchinson_probes", 32)),
            seed=seed,
        )
    if method == "diag_fisher":
        return DiagFisherEstimator(block, reduction=reduction, seed=seed, shift_logits=shift)
    if method == "obs":
        return OBSEstimator(block, reduction=reduction, explicit_max_params=max_p)
    if method == "woodfisher":
        return WoodFisherEstimator(block, reduction=reduction, explicit_max_params=max_p)
    if method == "kfac":
        return KFACEstimator(
            block,
            reduction=reduction,
            token_convention=ccfg.get("token_convention", "per_token"),
            use_sampled_labels=bool(ccfg.get("kfac_use_sampled_labels", True)),
            shift_logits=shift,
            seed=seed,
        )
    if method == "ekfac":
        return EKFACEstimator(
            block,
            reduction=reduction,
            token_convention=ccfg.get("token_convention", "per_token"),
            use_sampled_labels=bool(ccfg.get("kfac_use_sampled_labels", True)),
            shift_logits=shift,
            seed=seed,
        )
    if method == "sparsegpt":
        return SparseGPTEstimator(block, reduction=reduction)
    raise ValueError(f"Unknown curvature method '{method}'")


# Estimators whose matrix is the (possibly indefinite) exact block Hessian.
EXACT_HESSIAN_BASED = {"obs", "exact_hessian"}


def select_damping_on_validation(
    model: nn.Module,
    approx_est: CurvatureEstimator,
    block: BlockSpec,
    val_batches: List[Dict[str, torch.Tensor]],
    loss_fn,
    sparsity: float,
    alphas: Sequence[float],
    default_alpha: Optional[float] = None,
    compensate: bool = False,
) -> Tuple[float, Dict[str, Any]]:
    """
    Choose the damping alpha (lambda = alpha * mean|diag|) on the VALIDATION split by the
    quantity we care about: the validation loss of the model after pruning THIS block at
    `sparsity` with the curvature saliency at that lambda -- and, when `compensate` is True,
    after the same OBS compensation the experiment applies. Lower is better. Weights are
    restored afterwards.

    Indefinite matrices: for estimators built on the exact Hessian (OBS), the grid is shifted
    by -lambda_min OF THE ESTIMATOR'S OWN MATRIX (the one actually inverted; see
    compute_damping_value). It was previously taken from the validation-split Hessian, a
    different matrix, which left H_cal + lambda I indefinite or near-singular.

    Flat sweeps: for methods whose saliency ignores lambda (OBD, Diagonal Fisher), every alpha
    gives the same mask. Then `default_alpha` (config curvature.default_alpha) is returned
    instead of the smallest alpha, so lambda-dependent diagnostics are not all measured at
    the most damping-starved value. Logged as flat_sweep=True.
    """
    # Local imports: pruning depends on curvature, and this module is imported by experiments.
    from kfac_vs_hessian.pruning.base import obs_compensate_block
    from kfac_vs_hessian.pruning.unstructured import curvature_unstructured_masks

    floor = getattr(approx_est, "min_eig", None) if approx_est.name in EXACT_HESSIAN_BASED else None
    H_dense = approx_est.dense() if compensate else None

    w0 = block.param.detach().clone()
    sweep_log: List[Dict[str, Any]] = []
    results: List[Tuple[float, float, float, Dict[str, Any]]] = []

    try:
        for alpha in alphas:
            lam, info = compute_damping_value(approx_est.diag(), alpha=float(alpha), min_eig=floor)
            # Scores are read from block.param, so restore the ORIGINAL weights first; otherwise
            # each alpha would be scored on the weights already pruned by the previous alpha.
            with torch.no_grad():
                block.param.copy_(w0)
            mask = curvature_unstructured_masks(
                [block], {block.name: approx_est}, sparsity, dampings={block.name: lam}
            )[block.name]
            with torch.no_grad():
                if H_dense is not None:
                    block.param.copy_(obs_compensate_block(w0, mask, H_dense, damping=lam))
                block.param.mul_(mask.to(w0.dtype))
            val_loss = evaluate_loss_and_ppl(model, val_batches, loss_fn)["loss"]
            entry = {**info, "val_pruned_loss": val_loss}
            sweep_log.append(entry)
            results.append((val_loss, float(alpha), lam, entry))
    finally:
        with torch.no_grad():
            block.param.copy_(w0)

    losses = [r[0] for r in results]
    flat = (max(losses) - min(losses)) <= 1e-9 * max(1.0, abs(min(losses)))
    if flat and default_alpha is not None and any(abs(r[1] - float(default_alpha)) < 1e-15 for r in results):
        chosen = next(r for r in results if abs(r[1] - float(default_alpha)) < 1e-15)
    else:
        chosen = min(results, key=lambda r: r[0])

    return chosen[2], {
        "criterion": "validation_loss_after_pruning_block" + ("_with_obs_compensation" if compensate else ""),
        "sparsity": sparsity,
        "chosen_alpha": chosen[1],
        "chosen_lambda": chosen[2],
        "flat_sweep": flat,
        "best": chosen[3],
        "sweep": sweep_log,
    }


# Curvature-saliency methods that get OBS weight compensation (spec section 5.4). Magnitude,
# random and OBA are reported WITHOUT compensation; compare them with that in mind.
COMPENSATED_METHODS = {"obs", "obd", "diag_fisher", "woodfisher", "kfac", "ekfac", "sparsegpt"}


def compensation_applies(method: str, block: BlockSpec, max_p: int) -> bool:
    """OBS compensation needs the method's dense block matrix, so it runs only on blocks with
    numel <= explicit_hessian_max_params. Larger blocks are pruned by mask only (logged)."""
    return method in COMPENSATED_METHODS and block.numel <= max_p


def apply_pruning(
    blocks: List[BlockSpec],
    masks: Dict[str, torch.Tensor],
    method: str,
    estimators: Optional[Dict[str, CurvatureEstimator]] = None,
    dampings: Optional[Dict[str, float]] = None,
    max_p: int = 5000,
) -> Dict[str, Any]:
    """
    Apply keep-masks in place, with OBS compensation for curvature methods on blocks small
    enough for a dense block matrix (the same rule in Exp 3, 5, 6 and 7). Returns which
    blocks were compensated so results are labelled honestly.
    """
    from kfac_vs_hessian.pruning.base import apply_unstructured_masks, obs_compensate_block

    compensated: List[str] = []
    uncompensated: List[str] = []
    with torch.no_grad():
        for b in blocks:
            if estimators is not None and compensation_applies(method, b, max_p):
                lam = float((dampings or {}).get(b.name, 1e-2))
                H_dense = estimators[b.name].dense()
                b.param.copy_(obs_compensate_block(b.param.detach(), masks[b.name], H_dense, damping=lam))
                compensated.append(b.name)
            elif method in COMPENSATED_METHODS:
                uncompensated.append(b.name)
    apply_unstructured_masks(blocks, masks)
    return {
        "compensation": "obs" if compensated else "none",
        "compensated_blocks": compensated,
        "uncompensated_blocks": uncompensated,
    }
