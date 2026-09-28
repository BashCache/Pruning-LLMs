"""
compare_pruning_strategies_dream.py

Compare multiple score-aggregation strategies for Kronecker-OBD structural
pruning of Dream-7B-Base (diffusion language model), using pre-computed KFAC statistics.

Dream Diffusion Evaluation Differences:
---------------------------------------
1. Output Logit Alignment:
   In Dream, the diffusion model generates outputs such that position t predicts token t+1:
       logits = model(batch).logits
       logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
   Without this shift, predictions are misaligned by 1 token, causing random guessing (~25% / 50%)
   and invalid perplexities.

2. Special Tokens:
   - mask_token_id: 151666 (<|mask|>)
   - bos_token_id:  151665 (<|beginoftext|>)
   - eos_token_id:  151643 (<|endoftext|>)

3. Continuous-Time Noise Process:
   Dream samples continuous noise timesteps t in [0, 1] with p_mask = (1 - eps) * t + eps.
   BOS (pos 0) and EOS (pos -1) are explicitly unmasked:
       mask_indices[:, 0] = False
       mask_indices[:, -1] = False

4. MC Negative Log-Likelihood (NLL):
   For multiple-choice tasks (arc_easy, arc_challenge, piqa, winogrande, etc.),
   only the continuation tokens are noised (ftb mode), and the cross-entropy is weighted
   by 1 / p_mask to compute the true diffusion log-likelihood.

Inputs:
-------
  --model       : HuggingFace ID or local path (e.g. Dream-org/Dream-v0-Base-7B)
  --kfac_store  : .pt file with raw {layer -> {timestep -> {diag_A, diag_G, ...}}}
  --scores_pkl  : optional .pkl with pre-computed raw per-timestep scores
  --output_dir  : directory where results JSON and plot will be saved

Usage:
------
python compare_pruning_strategies_dream.py \\
    --model Dream-org/Dream-v0-Base-7B \\
    --kfac_store activations_gradients_pt_files/kfac_store_activations_gradients_backup_2048_ctxlength_64timesteps_dream_base.pt \\
    --scores_pkl dream_base_scores_log_decay/pruning_scores_INVERSE.pkl \\
    --global_sparsity 0.30 \\
    --output_dir ./strategy_comparison_results_dream_30 \\
    --lm_eval_tasks arc_easy arc_challenge piqa winogrande \\
    --lm_eval_limit 100 \\
    --device cuda
"""

import argparse
import copy
import json
import logging
import math
import os
import re
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer

try:
    from datasets import Dataset
    _HAS_DATASETS = True
except ImportError:
    _HAS_DATASETS = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MATPLOTLIB = True
except ImportError:
    _HAS_MATPLOTLIB = False

try:
    import lm_eval as _lm_eval_lib
    from lm_eval.api.instance import Instance
    from lm_eval.api.model import LM as _LM_base
    _HAS_LM_EVAL = True
except ImportError:
    _lm_eval_lib = None  # type: ignore
    _LM_base = object    # type: ignore
    Instance = Any       # type: ignore
    _HAS_LM_EVAL = False

# Make project root importable
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.base_config import SparsityConfig, SparsityScope, SparsityType
from metrics.diffusion_pruning_score_store import PruningScoreStore
from metrics.efficiency import EfficiencyMetrics
from data.calibration import _load_wikitext2, _load_c4

# Re-use layer keywords & score computation helpers
from methods.kfac_obd_diffusion import (
    _kfac_obd_row_scores,
    _kfac_obd_col_scores,
    UP_PROJ_KEYWORDS,
    DOWN_PROJ_KEYWORDS,
    ATTN_Q_KEYWORDS,
    ATTN_K_KEYWORDS,
    ATTN_V_KEYWORDS,
    ATTN_OUT_KEYWORDS,
    ALL_BLOCK_KEYWORDS,
    _is_up_proj_layer,
    _is_down_proj_layer,
    _is_q_proj_layer,
    _is_k_proj_layer,
    _is_v_proj_layer,
    _is_attn_out_layer,
    _get_block_prefix,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DREAM_MASK_TOKEN_ID_DEFAULT = 151666
DREAM_BOS_TOKEN_ID_DEFAULT  = 151665
DREAM_EOS_TOKEN_ID_DEFAULT  = 151643


# ======================================================================== #
#  Dream Model & Tokenizer Loader                                          #
# ======================================================================== #

def load_dream_model_and_tokenizer(
    model_path: str,
    dtype: str = "bfloat16",
    device: str = "cuda",
    trust_remote_code: bool = True,
) -> Tuple[nn.Module, AutoTokenizer]:
    """Load Dream discrete diffusion LM and configure its special tokens."""
    torch_dtype = getattr(torch, dtype, torch.bfloat16)
    logger.info(f"Loading Dream tokenizer from '{model_path}' ...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"

    # Ensure mask_token_id, bos_token_id, eos_token_id are properly mapped
    mask_token_id = getattr(tokenizer, "mask_token_id", None) or DREAM_MASK_TOKEN_ID_DEFAULT
    tokenizer.mask_token_id = mask_token_id
    if tokenizer.bos_token is None:
        tokenizer.bos_token = "<|beginoftext|>"
    if tokenizer.eos_token is None:
        tokenizer.eos_token = "<|endoftext|>"

    logger.info(f"Loading Dream model from '{model_path}' ({dtype}) on {device} ...")
    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=trust_remote_code,
    )

    if not hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.config.mask_token_id = mask_token_id

    model.eval()
    logger.info(
        f"Dream Model loaded. Parameters: "
        f"{sum(p.numel() for p in model.parameters()) / 1e9:.2f}B | "
        f"mask_token_id={mask_token_id}, bos={tokenizer.bos_token_id}, eos={tokenizer.eos_token_id}"
    )
    return model, tokenizer


# ======================================================================== #
#  Dream lm-eval Adapter (Accurate Log-Likelihood Scoring)                  #
# ======================================================================== #

class DreamLM(_LM_base):
    """
    lm-evaluation-harness adapter for Dream Diffusion Language Models.
    Faithfully implements the scoring and forward-process from:
    https://github.com/DreamLM/Dream/tree/31f94a60d187e3fd481fee3bbc2c732eb94a879c/eval
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: AutoTokenizer,
        batch_size: int = 32,
        mc_num: int = 128,
        device: str = "cuda",
        add_bos_token: bool = True,
        max_length: int = 2048,
        nll_type: str = "mc",
        log_type: str = "ftb",
        sampling_eps: float = 1e-3,
        classifier_free_guidance: float = 1.0,
        diffusion_steps: int = 128,
    ):
        if _LM_base is not object:
            super().__init__()

        self.model = model
        self.tokenizer = tokenizer
        self._device = torch.device(device)
        self.batch_size_per_gpu = int(batch_size)
        self.mc_num = int(mc_num)
        self._rank = 0
        self._world_size = 1

        self.add_bos_token = add_bos_token
        self.max_length = max_length
        self.nll_type = nll_type
        self.log_type = log_type
        self.sampling_eps = sampling_eps
        self.classifier_free_guidance = classifier_free_guidance
        self.cfg = classifier_free_guidance
        self.diffusion_steps = diffusion_steps

        # Resolve mask token
        self.mask_id = (
            getattr(tokenizer, "mask_token_id", None)
            or getattr(model.config, "mask_token_id", None)
            or DREAM_MASK_TOKEN_ID_DEFAULT
        )
        self.tokenizer.mask_token_id = self.mask_id

    @property
    def batch_size(self) -> int:
        return self.batch_size_per_gpu

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    def _encode_pair(self, context: str, continuation: str) -> Tuple[List[int], List[int]]:
        """Encode context and continuation with Dream BOS/EOS conventions."""
        if self.add_bos_token:
            bos = self.tokenizer.bos_token or "<|beginoftext|>"
            context = bos + context

        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        eos_id = self.tokenizer.eos_token_id or DREAM_EOS_TOKEN_ID_DEFAULT
        whole_enc = self.tokenizer.encode(context + continuation) + [eos_id]
        context_enc = self.tokenizer.encode(context)

        context_enc_len = len(context_enc)
        continuation_enc = whole_enc[context_enc_len:]

        # Truncate on left if length exceeds max_length
        cutoff_length = max(len(whole_enc) - self.max_length, 0)
        if cutoff_length > 0:
            context_remain = context_enc_len - cutoff_length
            if context_remain > 0:
                context_enc = context_enc[-context_remain:]
            else:
                context_enc = []
                continuation_enc = whole_enc[-self.max_length:]

        return context_enc, continuation_enc

    def _forward_process(self, batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Continuous-time forward noising process for Dream.
        Samples noise level t in [0, 1] linearly and unmasks BOS (pos 0) and EOS (pos -1).
        """
        b, l = batch.shape
        u0 = torch.rand(1, device=batch.device, dtype=torch.float32)
        indices = torch.arange(b, device=batch.device).float()
        t = (u0 + indices / b) % 1

        p_mask = (1.0 - self.sampling_eps) * t + self.sampling_eps
        p_mask = p_mask[:, None].repeat(1, l)

        mask_indices = torch.rand((b, l), device=batch.device) < p_mask
        # Dream rule: always unmask BOS (pos 0) and EOS (pos -1)
        mask_indices[:, 0] = False
        mask_indices[:, -1] = False

        noisy_batch = torch.where(mask_indices, self.mask_id, batch)
        return noisy_batch, p_mask

    @torch.no_grad()
    def get_logits(self, batch: torch.Tensor, prompt_index: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Model forward pass with Dream's crucial offset-by-1 logit shift:
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        """
        if self.classifier_free_guidance > 1.0 and prompt_index is not None:
            prompt_idx = prompt_index.unsqueeze(0).repeat(batch.shape[0], 1)
            un_batch = batch.clone()
            un_batch[prompt_idx] = self.mask_id
            batch = torch.cat([batch, un_batch])

        inp = batch
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(inp)
            logits = out.logits if hasattr(out, "logits") else out
            # Dream alignment: shift logits so index t corresponds to target token t
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

        if self.classifier_free_guidance > 1.0 and prompt_index is not None:
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + self.cfg * (logits - un_logits)

        return logits[:, :batch.shape[1]]

    @torch.no_grad()
    def _eval_target_nll_mc(self, prefix: torch.Tensor, target: torch.Tensor) -> float:
        """
        Compute Monte Carlo diffusion NLL of continuation given prefix.
        Uses ftb (forward-to-back): noises only continuation tokens, prefix is conditioned cleanly.
        """
        if prefix is None or len(prefix) == 0:
            seq = target[None, :]
        else:
            seq = torch.cat([prefix, target])[None, :]

        seq = seq.repeat((self.batch_size, 1)).to(self.device)
        prefix_len = len(prefix) if prefix is not None else 0

        if self.log_type == "ftb":
            prompt_index = torch.arange(seq.shape[1], device=self.device) < prefix_len
        else:
            prompt_index = torch.arange(seq.shape[1], device=self.device) >= prefix_len

        loss_acc = []
        num_iter = max(self.mc_num // self.batch_size, 1)

        for _ in range(num_iter):
            perturbed_seq = seq.clone()
            perturbed_seq_, p_mask = self._forward_process(seq)

            target_len = len(target)
            if self.log_type == "ftb":
                perturbed_seq[:, -target_len:] = perturbed_seq_[:, -target_len:]
            elif self.log_type == "btf":
                perturbed_seq[:, :prefix_len] = perturbed_seq_[:, :prefix_len]
            elif self.log_type == "union":
                perturbed_seq = perturbed_seq_
            else:
                raise NotImplementedError(self.log_type)

            mask_indices = perturbed_seq == self.mask_id
            logits = self.get_logits(perturbed_seq, prompt_index)

            if mask_indices.any():
                loss = F.cross_entropy(
                    logits[mask_indices], seq[mask_indices], reduction="none"
                ) / p_mask[mask_indices]
                loss_val = (loss.sum() / self.batch_size).item()
            else:
                loss_val = 0.0

            loss_acc.append(loss_val)

        return sum(loss_acc) / len(loss_acc) if loss_acc else 0.0

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        """lm-eval interface for multiple-choice / log-likelihood benchmarks."""
        def _tok(e):
            pfx, tgt = self._encode_pair(e["prefix"], e["target"])
            return {
                "prefix": pfx,
                "target": tgt,
            }

        ds_list = [{"prefix": req.args[0], "target": req.args[1]} for req in requests]
        if _HAS_DATASETS:
            ds = Dataset.from_list(ds_list).map(_tok).with_format("torch")
        else:
            ds = [_tok(d) for d in ds_list]

        out = []
        with torch.no_grad():
            for elem in tqdm(ds, desc="[Dream] log-likelihood", leave=False):
                pfx = elem["prefix"]
                tgt = elem["target"]
                if not isinstance(pfx, torch.Tensor):
                    pfx = torch.tensor(pfx, dtype=torch.long)
                if not isinstance(tgt, torch.Tensor):
                    tgt = torch.tensor(tgt, dtype=torch.long)

                if self.nll_type == "mc":
                    ll = -self._eval_target_nll_mc(pfx, tgt)
                    if self.log_type == "union":
                        ll = ll / (len(tgt) + len(pfx))
                else:
                    raise NotImplementedError(f"nll_type {self.nll_type} not implemented.")

                out.append((float(ll), False))

        torch.cuda.empty_cache()
        return out

    def loglikelihood_rolling(self, requests: List[Instance]) -> List[float]:
        raise NotImplementedError("loglikelihood_rolling not supported for discrete diffusion.")

    def generate_until(self, requests: List[Instance], disable_tqdm: bool = False) -> List[str]:
        raise NotImplementedError("generate_until not supported for pruning comparison; use multiple-choice tasks.")


def _wrap_dream_for_lm_eval(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    batch_size: int,
    mc_num: int,
    device: str,
) -> DreamLM:
    """Wrap an in-memory pruned model into DreamLM without reloading from disk."""
    return DreamLM(
        model=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        mc_num=mc_num,
        device=device,
        add_bos_token=True,
    )


# ======================================================================== #
#  Dream Perplexity Evaluation (Continuous Diffusion ELBO)                 #
# ======================================================================== #

def evaluate_perplexity_dream(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    dataset: str = "wikitext2",
    seq_len: int = 512,
    device: str = "cuda",
    mc_num: int = 16,
    mc_batch_size: int = 4,
    sampling_eps: float = 1e-3,
) -> float:
    """
    Compute continuous-time diffusion perplexity for Dream on wikitext2 or c4.
    Properly accounts for Dream's logit shift, BOS/EOS unmasking, and continuous noise schedule.
    """
    loader_map = {
        "wikitext2": _load_wikitext2,
        "c4":        _load_c4,
    }
    if dataset not in loader_map:
        raise ValueError(f"Dataset must be one of {list(loader_map)}")

    mask_id = getattr(tokenizer, "mask_token_id", None) or DREAM_MASK_TOKEN_ID_DEFAULT
    bos_id  = getattr(tokenizer, "bos_token_id", None)  or DREAM_BOS_TOKEN_ID_DEFAULT
    eos_id  = getattr(tokenizer, "eos_token_id", None)  or DREAM_EOS_TOKEN_ID_DEFAULT

    logger.info(f"Computing Dream diffusion perplexity on {dataset} (seq_len={seq_len}, mc_num={mc_num}) ...")
    _, testenc = loader_map[dataset](num_samples=0, seq_len=seq_len, tokenizer=tokenizer, seed=42)
    test_ids = testenc.input_ids if hasattr(testenc, "input_ids") else testenc
    if isinstance(test_ids, dict):
        test_ids = test_ids["input_ids"]

    # Content length inside each chunk (leaving 2 tokens for BOS and EOS)
    content_len = seq_len - 2
    nsamples = test_ids.numel() // content_len
    if nsamples == 0:
        return float("nan")

    # Limit samples for speed during comparison (max 32 chunks)
    max_eval_samples = min(nsamples, 32)
    model.eval()
    total_nll = 0.0
    total_samples = 0

    with torch.no_grad():
        for i in tqdm(range(max_eval_samples), desc=f"PPL/{dataset}", leave=False):
            chunk = test_ids[:, i * content_len : (i + 1) * content_len].to(device)
            # Prepend BOS and append EOS
            seq = torch.cat([
                torch.tensor([[bos_id]], device=device),
                chunk,
                torch.tensor([[eos_id]], device=device),
            ], dim=1)  # shape (1, seq_len)

            L = seq.shape[1]
            mc_nll_sum = 0.0
            num_batches = max(1, mc_num // mc_batch_size)

            for _ in range(num_batches):
                batch = seq.repeat(mc_batch_size, 1)  # (B, L)
                b = mc_batch_size

                u0 = torch.rand(1, device=device, dtype=torch.float32)
                indices = torch.arange(b, device=device).float()
                t = (u0 + indices / b) % 1
                p_mask = (1.0 - sampling_eps) * t + sampling_eps
                p_mask = p_mask[:, None].repeat(1, L)

                mask_indices = torch.rand((b, L), device=device) < p_mask
                mask_indices[:, 0] = False
                mask_indices[:, -1] = False

                noisy_batch = torch.where(mask_indices, mask_id, batch)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(noisy_batch)
                    logits = out.logits if hasattr(out, "logits") else out
                    logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

                if mask_indices.any():
                    ce_loss = F.cross_entropy(
                        logits[mask_indices], batch[mask_indices], reduction="none"
                    ) / p_mask[mask_indices]
                    # Average per content token across batch
                    batch_nll = ce_loss.sum().item() / (b * content_len)
                else:
                    batch_nll = 0.0

                mc_nll_sum += batch_nll

            avg_sample_nll = mc_nll_sum / num_batches
            total_nll += avg_sample_nll
            total_samples += 1

    mean_nll = total_nll / total_samples if total_samples > 0 else float("nan")
    ppl = math.exp(mean_nll) if not math.isnan(mean_nll) else float("nan")
    logger.info(f"Perplexity [{dataset}]: {ppl:.2f} (mean NLL={mean_nll:.4f})")
    return ppl


# ======================================================================== #
#  Pruning Strategy Registry                                               #
# ======================================================================== #

def _make_strategies(total_timesteps: int = 1000) -> List[Dict]:
    """Return all temporal score aggregation strategies."""
    strategies = [
        {"name": "sum", "method": "sum", "kwargs": {}},
        {"name": "mean", "method": "mean", "kwargs": {}},
        {"name": "log_decay_a0_1", "method": "log_decay", "kwargs": {"alpha_min": 0.0, "alpha_max": 1.0}},
        {"name": "log_decay_a1_0", "method": "log_decay", "kwargs": {"alpha_min": 1.0, "alpha_max": 0.0}},
        {"name": "log_decay_reversed", "method": "sum", "kwargs": {}, "_custom": "log_reversed"},
        {"name": "sqrt_decay", "method": "sum", "kwargs": {}, "_custom": "sqrt_decay"},
        {"name": "linear_ramp", "method": "sum", "kwargs": {}, "_custom": "linear_ramp"},
        {"name": "inv_linear", "method": "sum", "kwargs": {}, "_custom": "inv_linear"},
        {"name": "inv_quadratic", "method": "sum", "kwargs": {}, "_custom": "inv_quadratic"},
        {"name": "exp_decay", "method": "sum", "kwargs": {}, "_custom": "exp_decay"},
        {"name": "cosine_decay", "method": "sum", "kwargs": {}, "_custom": "cosine_decay"},
        {"name": "gaussian_bandpass", "method": "sum", "kwargs": {}, "_custom": "gaussian_bandpass"},
        {"name": "triangular_window", "method": "sum", "kwargs": {}, "_custom": "triangular_window"},
        {"name": "mask_entropy", "method": "sum", "kwargs": {}, "_custom": "mask_entropy"},
        {"name": "snr_weighted", "method": "sum", "kwargs": {}, "_custom": "snr_weighted"},
        {"name": "max_pooling", "method": "sum", "kwargs": {}, "_custom": "max_pooling"},
        {"name": "softmax_weighted", "method": "sum", "kwargs": {}, "_custom": "softmax_weighted"},
        {"name": "topk_mean_25", "method": "sum", "kwargs": {}, "_custom": "topk_mean_25"},
        {"name": "mean_plus_1p0std", "method": "sum", "kwargs": {}, "_custom": "mean_var", "_mv_lambda": 1.0, "_mv_mode": "add"},
        {"name": "mean_minus_0p5std", "method": "sum", "kwargs": {}, "_custom": "mean_var", "_mv_lambda": 0.5, "_mv_mode": "subtract"},
        {"name": "inv_linear_mean_plus_1p0std", "method": "sum", "kwargs": {}, "_custom": "mean_var", "_mv_lambda": 1.0, "_mv_mode": "add", "_mv_weight_tag": "inv_linear"},
        {"name": "inv_linear_mean_minus_0p5std", "method": "sum", "kwargs": {}, "_custom": "mean_var", "_mv_lambda": 0.5, "_mv_mode": "subtract", "_mv_weight_tag": "inv_linear"},
        {"name": "robust_rank_q90_l025", "method": "sum", "kwargs": {}, "_custom": "robust_rank_risk", "_robust_q": 0.90, "_robust_lambda": 0.25},
        {"name": "robust_rank_q80_l050", "method": "sum", "kwargs": {}, "_custom": "robust_rank_risk", "_robust_q": 0.80, "_robust_lambda": 0.50},
    ]
    return strategies


def _build_custom_weights(tag: str, timesteps: List[int], total_timesteps: int = 1000) -> Dict[int, float]:
    """Compute normalized scalar weights w(t) for each calibration timestep."""
    T_max = max(total_timesteps, max(timesteps))
    raw: Dict[int, float] = {}

    for t in timesteps:
        t_f = float(t)
        if tag == "log_reversed":
            w = math.log(1.0 + t_f)
        elif tag == "sqrt_decay":
            w = math.sqrt(max(1.0, T_max - t_f + 1.0))
        elif tag == "linear_ramp":
            w = max(0.01, t_f / T_max)
        elif tag == "inv_linear":
            w = max(0.01, 1.0 - t_f / T_max)
        elif tag == "inv_quadratic":
            w = max(0.001, (1.0 - t_f / T_max) ** 2)
        elif tag == "exp_decay":
            w = math.exp(-2.0 * t_f / T_max)
        elif tag == "cosine_decay":
            w = 0.5 * (1.0 + math.cos(math.pi * t_f / T_max))
        elif tag == "gaussian_bandpass":
            sigma = 0.2 * T_max
            mu = 0.5 * T_max
            w = math.exp(-0.5 * ((t_f - mu) / sigma) ** 2)
        elif tag == "triangular_window":
            w = max(0.0, 1.0 - abs(t_f - 0.5 * T_max) / (0.5 * T_max))
        elif tag == "mask_entropy":
            p = max(1e-4, min(1.0 - 1e-4, t_f / T_max))
            w = -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)
        elif tag == "snr_weighted":
            w = (T_max - t_f) / (t_f + 10.0)
        else:
            w = 1.0
        raw[t] = max(1e-8, float(w))

    total = sum(raw.values())
    return {t: v / total for t, v in raw.items()}


def _compute_raw_scores_from_kfac(
    kfac_store: Dict[str, Dict[int, Dict[str, Optional[torch.Tensor]]]],
    model: nn.Module,
    total_timesteps: int = 1000,
) -> PruningScoreStore:
    """Compute raw Kronecker-OBD scores per (layer, timestep) from KFAC statistics."""
    weights_by_name: Dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weights_by_name[name] = module.weight.detach()

    store = PruningScoreStore()

    for layer_name, per_t in kfac_store.items():
        W = weights_by_name.get(layer_name)
        if W is None:
            continue
        is_col = _is_down_proj_layer(layer_name) or _is_attn_out_layer(layer_name)

        for t, stats in per_t.items():
            if is_col:
                score = _kfac_obd_col_scores(W, stats)
            else:
                score = _kfac_obd_row_scores(W, stats)
            store.add(layer_name, int(t), score.cpu())

    return store


def _aggregate_mean_variance(
    raw_scores: Dict[str, Dict[int, torch.Tensor]],
    lam: float = 1.0,
    mode: str = "add",
    weight_tag: Optional[str] = None,
    total_timesteps: int = 1000,
) -> Dict[str, torch.Tensor]:
    """Aggregate per-timestep scores with mean +/- lambda * std."""
    agg: Dict[str, torch.Tensor] = {}
    for layer_name, t_dict in raw_scores.items():
        if not t_dict:
            continue
        sorted_ts = sorted(t_dict.keys())
        stacked = torch.stack([t_dict[t].float() for t in sorted_ts], dim=0)

        if weight_tag is not None:
            w_dict = _build_custom_weights(weight_tag, sorted_ts, total_timesteps)
            weights = torch.tensor([w_dict[t] for t in sorted_ts], dtype=torch.float32)
            weights = weights.view(-1, *([1] * (stacked.dim() - 1)))
            mean = (stacked * weights).sum(dim=0)
            variance = (weights * (stacked - mean.unsqueeze(0)) ** 2).sum(dim=0)
            std = torch.sqrt(torch.clamp(variance, min=1e-12))
        else:
            mean = stacked.mean(dim=0)
            std = stacked.std(dim=0, unbiased=True)

        if mode == "add":
            agg[layer_name] = torch.clamp(mean + lam * std, min=0.0)
        else:
            agg[layer_name] = torch.clamp(mean - lam * std, min=0.0)
    return agg


def _aggregate_custom_non_linear(
    raw_scores: Dict[str, Dict[int, torch.Tensor]],
    custom_tag: str,
) -> Dict[str, torch.Tensor]:
    """Aggregate per-timestep scores with max-pooling, softmax, or top-k mean."""
    agg: Dict[str, torch.Tensor] = {}
    for layer_name, t_dict in raw_scores.items():
        if not t_dict:
            continue
        stacked = torch.stack(list(t_dict.values()), dim=0).float()
        if custom_tag == "max_pooling":
            agg[layer_name] = stacked.max(dim=0).values
        elif custom_tag == "softmax_weighted":
            weights = torch.softmax(stacked, dim=0)
            agg[layer_name] = (stacked * weights).sum(dim=0)
        elif custom_tag == "topk_mean_25":
            k = max(1, int(math.ceil(stacked.shape[0] * 0.25)))
            topk_vals = torch.topk(stacked, k=k, dim=0, largest=True).values
            agg[layer_name] = topk_vals.mean(dim=0)
    return agg


def _aggregate_robust_rank_risk(
    raw_scores: Dict[str, Dict[int, torch.Tensor]],
    q: float = 0.90,
    lam: float = 0.25,
) -> Dict[str, torch.Tensor]:
    """Robust Fisher aggregation across timesteps."""
    agg: Dict[str, torch.Tensor] = {}
    for layer_name, t_dict in raw_scores.items():
        if not t_dict:
            continue
        sorted_ts = sorted(t_dict.keys())
        stacked = torch.stack([t_dict[t].float() for t in sorted_ts], dim=0)
        mean_score = stacked.mean(dim=0)
        k = max(1, int(math.ceil(stacked.shape[0] * (1.0 - q))))
        risk_score = torch.topk(stacked, k=k, dim=0, largest=True).values.mean(dim=0)
        agg[layer_name] = (1.0 - lam) * mean_score + lam * risk_score
    return agg


def _aggregate_store(
    store: PruningScoreStore,
    strategy: Dict,
    total_timesteps: int = 1000,
) -> Dict[str, torch.Tensor]:
    """Dispatch aggregation strategy to produce final 1-D scores per layer."""
    custom_tag = strategy.get("_custom")

    if custom_tag == "mean_var":
        return _aggregate_mean_variance(
            store._raw,
            lam=strategy.get("_mv_lambda", 1.0),
            mode=strategy.get("_mv_mode", "add"),
            weight_tag=strategy.get("_mv_weight_tag", None),
            total_timesteps=total_timesteps,
        )

    if custom_tag in ("max_pooling", "softmax_weighted", "topk_mean_25"):
        return _aggregate_custom_non_linear(store._raw, custom_tag)

    if custom_tag == "robust_rank_risk":
        return _aggregate_robust_rank_risk(
            store._raw,
            q=strategy.get("_robust_q", 0.90),
            lam=strategy.get("_robust_lambda", 0.25),
        )

    if custom_tag is not None:
        timesteps = sorted(next(iter(store._raw.values())).keys())
        weights = _build_custom_weights(custom_tag, timesteps, total_timesteps)
        store.aggregate(method="weighted", custom_weights=weights)
        return store.all_aggregated()

    store.aggregate(method=strategy["method"], total_timesteps=total_timesteps, **strategy.get("kwargs", {}))
    return store.all_aggregated()


# ======================================================================== #
#  Coupled & Global Pruning Logic                                          #
# ======================================================================== #

def _zero_rows(module: nn.Module, keep_mask: torch.Tensor) -> None:
    prune_mask = ~keep_mask
    with torch.no_grad():
        module.weight[prune_mask, :] = 0.0
        if getattr(module, "bias", None) is not None:
            module.bias[prune_mask] = 0.0


def _zero_cols(module: nn.Module, keep_mask: torch.Tensor) -> None:
    prune_mask = ~keep_mask
    with torch.no_grad():
        module.weight[:, prune_mask] = 0.0


def _apply_coupled_structured_pruning(
    model: nn.Module,
    scores: Dict[str, torch.Tensor],
    prunable_layers: List[Tuple[str, nn.Module]],
    target_sparsity: float,
    coupling_mode: str = "geometric",
    attn_coupling_mode: str = "head",
) -> Dict[str, float]:
    """Apply coupled structured pruning across MLP and Attention layers."""
    resolved_sparsities: Dict[str, float] = {}
    blocks: Dict[str, List] = defaultdict(list)
    for name, module in prunable_layers:
        prefix = _get_block_prefix(name)
        blocks[prefix].append((name, module))

    processed: set = set()

    for prefix, block_layers in blocks.items():
        # 1. MLP Channels Coupling
        up_layers   = [(n, m) for n, m in block_layers if _is_up_proj_layer(n)]
        down_layers = [(n, m) for n, m in block_layers if _is_down_proj_layer(n)]

        if up_layers and down_layers:
            all_up   = [scores.get(n) for n, _ in up_layers   if scores.get(n) is not None]
            all_down = [scores.get(n) for n, _ in down_layers if scores.get(n) is not None]

            if all_up and all_down:
                u_1d = [s.mean(dim=1) if s.dim() == 2 else s for s in all_up]
                d_1d = [s.mean(dim=0) if s.dim() == 2 else s for s in all_down]

                if coupling_mode == "sum":
                    coupled = torch.stack(u_1d).sum(dim=0) + torch.stack(d_1d).sum(dim=0)
                else:
                    avg_up   = torch.stack(u_1d).mean(dim=0)
                    avg_down = torch.stack(d_1d).mean(dim=0)
                    if avg_up.shape == avg_down.shape:
                        if coupling_mode == "geometric":
                            coupled = torch.sqrt(torch.clamp(avg_up * avg_down, min=1e-12))
                        elif coupling_mode == "harmonic":
                            coupled = (2.0 * avg_up * avg_down) / (avg_up + avg_down + 1e-12)
                        else:
                            coupled = 0.5 * (avg_up + avg_down)
                    else:
                        coupled = avg_up

                d_ff = coupled.numel()
                k = max(1, int(math.ceil(d_ff * target_sparsity)))
                keep_count = max(1, d_ff - k)
                top_idx = torch.topk(coupled, k=keep_count, largest=True).indices
                mask_1d = torch.zeros(d_ff, dtype=torch.bool, device=coupled.device)
                mask_1d[top_idx] = True

                for u_n, u_m in up_layers:
                    _zero_rows(u_m, mask_1d)
                    processed.add(u_n)
                    resolved_sparsities[u_n] = target_sparsity
                for d_n, d_m in down_layers:
                    _zero_cols(d_m, mask_1d)
                    processed.add(d_n)
                    resolved_sparsities[d_n] = target_sparsity

        # 2. Attention Coupling
        if attn_coupling_mode in ("head", "channel"):
            q_layers = [(n, m) for n, m in block_layers if _is_q_proj_layer(n)]
            k_layers = [(n, m) for n, m in block_layers if _is_k_proj_layer(n)]
            v_layers = [(n, m) for n, m in block_layers if _is_v_proj_layer(n)]
            o_layers = [(n, m) for n, m in block_layers if _is_attn_out_layer(n)]

            if q_layers and o_layers:
                q_name, q_module = q_layers[0]
                o_name, o_module = o_layers[0]
                q_score = scores.get(q_name)
                o_score = scores.get(o_name)

                if q_score is not None and o_score is not None:
                    q_score_1d = q_score.mean(dim=1) if q_score.dim() == 2 else q_score
                    o_score_1d = o_score.mean(dim=0) if o_score.dim() == 2 else o_score
                    d_model = q_score_1d.numel()

                    cfg = getattr(model, "config", None)
                    n_heads = getattr(cfg, "num_attention_heads", 28)
                    n_kv_heads = getattr(cfg, "num_key_value_heads", 4)
                    head_dim = d_model // n_heads
                    g = max(1, n_heads // n_kv_heads)

                    effective_attn_mode = attn_coupling_mode
                    if attn_coupling_mode == "channel" and n_heads != n_kv_heads:
                        logger.warning(
                            f"  [AttnPruning] attn_coupling_mode='channel' is invalid for GQA "
                            f"(n_heads={n_heads} != n_kv_heads={n_kv_heads}). "
                            f"Falling back to 'head' coupling mode to prevent attention coordinate corruption."
                        )
                        effective_attn_mode = "head"

                    if effective_attn_mode == "head":
                        k_score_1d = scores.get(k_layers[0][0]) if k_layers and scores.get(k_layers[0][0]) is not None else None
                        v_score_1d = scores.get(v_layers[0][0]) if v_layers and scores.get(v_layers[0][0]) is not None else None
                        if k_score_1d is not None and k_score_1d.dim() == 2:
                            k_score_1d = k_score_1d.mean(dim=1)
                        if v_score_1d is not None and v_score_1d.dim() == 2:
                            v_score_1d = v_score_1d.mean(dim=1)

                        head_damages = torch.zeros(n_heads, device=q_score.device)
                        for h in range(n_heads):
                            s_idx = h * head_dim
                            e_idx = (h + 1) * head_dim
                            dq = q_score_1d[s_idx:e_idx].sum()
                            do = o_score_1d[s_idx:e_idx].sum()
                            h_kv = h // g
                            kv_s = h_kv * head_dim
                            kv_e = (h_kv + 1) * head_dim
                            dk = k_score_1d[kv_s:kv_e].sum() / float(g) if k_score_1d is not None else 0.0
                            dv = v_score_1d[kv_s:kv_e].sum() / float(g) if v_score_1d is not None else 0.0
                            head_damages[h] = dq + do + dk + dv

                        k_heads = max(1, int(math.ceil(n_heads * target_sparsity)))
                        keep_heads = max(1, n_heads - k_heads)
                        top_heads = torch.topk(head_damages, k=keep_heads, largest=True).indices
                        head_keep = torch.zeros(n_heads, dtype=torch.bool, device=q_score.device)
                        head_keep[top_heads] = True

                        q_o_mask = head_keep.repeat_interleave(head_dim)
                        kv_head_keep = head_keep.view(n_kv_heads, g).any(dim=1)
                        kv_mask = kv_head_keep.repeat_interleave(head_dim)

                        for q_n, q_m in q_layers:
                            _zero_rows(q_m, q_o_mask)
                            processed.add(q_n)
                            resolved_sparsities[q_n] = target_sparsity
                        for k_n, k_m in k_layers:
                            _zero_rows(k_m, kv_mask)
                            processed.add(k_n)
                            resolved_sparsities[k_n] = target_sparsity
                        for v_n, v_m in v_layers:
                            _zero_rows(v_m, kv_mask)
                            processed.add(v_n)
                            resolved_sparsities[v_n] = target_sparsity
                        for o_n, o_m in o_layers:
                            _zero_cols(o_m, q_o_mask)
                            processed.add(o_n)
                            resolved_sparsities[o_n] = target_sparsity

                    elif effective_attn_mode == "channel":
                        channel_damages = q_score_1d + o_score_1d
                        k_prune = max(1, int(math.ceil(d_model * target_sparsity)))
                        keep_count = max(1, d_model - k_prune)
                        top_idx = torch.topk(channel_damages, k=keep_count, largest=True).indices
                        mask_1d = torch.zeros(d_model, dtype=torch.bool, device=q_score.device)
                        mask_1d[top_idx] = True

                        for q_n, q_m in q_layers:
                            _zero_rows(q_m, mask_1d)
                            processed.add(q_n)
                            resolved_sparsities[q_n] = target_sparsity
                        for k_n, k_m in k_layers:
                            _zero_rows(k_m, mask_1d[:k_m.weight.shape[0]])
                            processed.add(k_n)
                            resolved_sparsities[k_n] = target_sparsity
                        for v_n, v_m in v_layers:
                            _zero_rows(v_m, mask_1d[:v_m.weight.shape[0]])
                            processed.add(v_n)
                            resolved_sparsities[v_n] = target_sparsity
                        for o_n, o_m in o_layers:
                            _zero_cols(o_m, mask_1d)
                            processed.add(o_n)
                            resolved_sparsities[o_n] = target_sparsity

    # Fallback: prune any remaining unpaired linear layers
    for name, module in prunable_layers:
        if name not in processed and name in scores:
            sc = scores[name]
            sc_1d = sc.mean(dim=1) if sc.dim() == 2 else sc
            n_units = sc_1d.numel()
            k = max(1, int(math.ceil(n_units * target_sparsity)))
            keep_count = max(1, n_units - k)
            top_idx = torch.topk(sc_1d, k=keep_count, largest=True).indices
            mask = torch.zeros(n_units, dtype=torch.bool, device=sc.device)
            mask[top_idx] = True
            _zero_rows(module, mask)
            resolved_sparsities[name] = target_sparsity

    return resolved_sparsities


def _apply_global_sparsity_pruning(
    model: nn.Module,
    scores: Dict[str, torch.Tensor],
    prunable_layers: List[Tuple[str, nn.Module]],
    global_sparsity: float,
    coupling_mode: str = "geometric",
    attn_coupling_mode: str = "head",
) -> Dict[str, float]:
    """Apply global threshold structured pruning across the entire model."""
    resolved_sparsities: Dict[str, float] = {}
    layer_scores_1d: Dict[str, torch.Tensor] = {}

    for name, _ in prunable_layers:
        agg = scores.get(name)
        if agg is None:
            continue
        is_col = _is_down_proj_layer(name) or _is_attn_out_layer(name)
        score_1d = agg.mean(dim=0).float() if (agg.dim() == 2 and is_col) \
            else agg.mean(dim=1).float() if agg.dim() == 2 \
            else agg.float()
        layer_scores_1d[name] = score_1d

    if not layer_scores_1d:
        logger.warning("[GlobalSparsity] No scores available.")
        return resolved_sparsities

    cfg = getattr(model, "config", None)
    n_heads = getattr(cfg, "num_attention_heads", 28)
    n_kv_heads = getattr(cfg, "num_key_value_heads", 4)
    g = max(1, n_heads // n_kv_heads)

    blocks: Dict[str, List] = defaultdict(list)
    for name, module in prunable_layers:
        blocks[_get_block_prefix(name)].append((name, module))

    group_records: List[Dict] = []
    accounted: set = set()

    for prefix, block_layers in blocks.items():
        up_layers   = [(n, m) for n, m in block_layers if _is_up_proj_layer(n)]
        down_layers = [(n, m) for n, m in block_layers if _is_down_proj_layer(n)]

        if up_layers and down_layers:
            all_up   = [layer_scores_1d[n] for n, _ in up_layers   if n in layer_scores_1d]
            all_down = [layer_scores_1d[n] for n, _ in down_layers if n in layer_scores_1d]

            if all_up and all_down:
                if coupling_mode == "sum":
                    eff = torch.stack(all_up).sum(dim=0) + torch.stack(all_down).sum(dim=0)
                else:
                    avg_up   = torch.stack(all_up).mean(dim=0)
                    avg_down = torch.stack(all_down).mean(dim=0)
                    if avg_up.shape == avg_down.shape:
                        if coupling_mode == "geometric":
                            eff = torch.sqrt(torch.clamp(avg_up * avg_down, min=1e-12))
                        elif coupling_mode == "harmonic":
                            eff = (2.0 * avg_up * avg_down) / (avg_up + avg_down + 1e-12)
                        else:
                            eff = 0.5 * (avg_up + avg_down)
                    else:
                        eff = avg_up

                group_records.append({
                    "group_key": f"{prefix}_mlp",
                    "effective_score": eff,
                    "group_type": "mlp",
                    "layers": up_layers + down_layers,
                    "up_layers": up_layers,
                    "down_layers": down_layers,
                })
                for n, _ in up_layers + down_layers:
                    accounted.add(n)

        # Attention groups
        if attn_coupling_mode in ("head", "channel"):
            q_layers = [(n, m) for n, m in block_layers if _is_q_proj_layer(n)]
            k_layers = [(n, m) for n, m in block_layers if _is_k_proj_layer(n)]
            v_layers = [(n, m) for n, m in block_layers if _is_v_proj_layer(n)]
            o_layers = [(n, m) for n, m in block_layers if _is_attn_out_layer(n)]

            if q_layers and o_layers:
                q_name, _ = q_layers[0]
                o_name, _ = o_layers[0]
                q_s = layer_scores_1d.get(q_name)
                o_s = layer_scores_1d.get(o_name)

                if q_s is not None and o_s is not None:
                    d_model = q_s.numel()
                    if attn_coupling_mode == "head":
                        head_dim = d_model // n_heads
                        head_damages = torch.zeros(n_heads, device=q_s.device)
                        k_s = layer_scores_1d.get(k_layers[0][0]) if k_layers else None
                        v_s = layer_scores_1d.get(v_layers[0][0]) if v_layers else None

                        for h in range(n_heads):
                            s_idx = h * head_dim
                            e_idx = (h + 1) * head_dim
                            dq = q_s[s_idx:e_idx].mean()
                            do = o_s[s_idx:e_idx].mean()
                            h_kv = h // g
                            kv_s = h_kv * head_dim
                            kv_e = (h_kv + 1) * head_dim
                            dk = k_s[kv_s:kv_e].mean() if k_s is not None else 0.0
                            dv = v_s[kv_s:kv_e].mean() if v_s is not None else 0.0
                            head_damages[h] = 0.5 * (dq + do + dk + dv)

                        group_records.append({
                            "group_key": f"{prefix}_attn_head",
                            "effective_score": head_damages,
                            "group_type": "head",
                            "q_layers": q_layers,
                            "k_layers": k_layers,
                            "v_layers": v_layers,
                            "o_layers": o_layers,
                            "head_dim": head_dim,
                            "n_heads": n_heads,
                            "n_kv_heads": n_kv_heads,
                            "g": g,
                            "param_cost": (2 * d_model * head_dim) + (2 * d_model * head_dim / g),
                        })
                    else:
                        eff = q_s + o_s
                        group_records.append({
                            "group_key": f"{prefix}_attn_channel",
                            "effective_score": eff,
                            "group_type": "channel",
                            "q_layers": q_layers,
                            "k_layers": k_layers,
                            "v_layers": v_layers,
                            "o_layers": o_layers,
                            "param_cost": 2 * d_model,
                        })
                    for n, _ in q_layers + k_layers + v_layers + o_layers:
                        accounted.add(n)

        # MLP groups param_cost tag
        for rec in group_records:
            if rec["group_type"] == "mlp" and "param_cost" not in rec:
                # MLP channel removes 3 * hidden_size parameters (gate, up, down)
                rec["param_cost"] = 3 * block_layers[0][1].weight.shape[1] if block_layers else 3 * 3584

    # Remaining unpaired layers
    for name, module in prunable_layers:
        if name not in accounted and name in layer_scores_1d:
            group_records.append({
                "group_key": name,
                "effective_score": layer_scores_1d[name],
                "group_type": "individual",
                "layer_name": name,
                "module": module,
                "param_cost": module.weight.shape[1] if hasattr(module, "weight") else 1,
            })

    # Parameter-weighted global threshold pooling
    flat_items = []
    for rec in group_records:
        cost = rec.get("param_cost", 1)
        for val in rec["effective_score"]:
            flat_items.append((val.item(), cost))

    flat_items.sort(key=lambda x: x[0])
    total_prunable_params = sum(cost for _, cost in flat_items)
    target_params_to_prune = total_prunable_params * global_sparsity

    accum = 0.0
    cutoff_idx = 0
    for idx, (score_val, cost) in enumerate(flat_items):
        accum += cost
        if accum >= target_params_to_prune:
            cutoff_idx = idx
            break

    threshold = flat_items[cutoff_idx][0]

    # Apply masks
    for rec in group_records:
        gtype = rec["group_type"]
        eff = rec["effective_score"]
        keep_mask = eff > threshold
        if not keep_mask.any():
            keep_mask[eff.argmax()] = True

        frac_pruned = float((~keep_mask).sum().item()) / float(eff.numel())

        if gtype == "mlp":
            for u_n, u_m in rec["up_layers"]:
                _zero_rows(u_m, keep_mask)
                resolved_sparsities[u_n] = frac_pruned
            for d_n, d_m in rec["down_layers"]:
                _zero_cols(d_m, keep_mask)
                resolved_sparsities[d_n] = frac_pruned

        elif gtype == "head":
            head_dim = rec["head_dim"]
            n_kv_heads = rec["n_kv_heads"]
            g_factor = rec["g"]
            q_o_mask = keep_mask.repeat_interleave(head_dim)
            kv_head_keep = keep_mask.view(n_kv_heads, g_factor).any(dim=1)
            kv_mask = kv_head_keep.repeat_interleave(head_dim)

            for q_n, q_m in rec["q_layers"]:
                _zero_rows(q_m, q_o_mask)
                resolved_sparsities[q_n] = frac_pruned
            for k_n, k_m in rec["k_layers"]:
                _zero_rows(k_m, kv_mask)
                resolved_sparsities[k_n] = frac_pruned
            for v_n, v_m in rec["v_layers"]:
                _zero_rows(v_m, kv_mask)
                resolved_sparsities[v_n] = frac_pruned
            for o_n, o_m in rec["o_layers"]:
                _zero_cols(o_m, q_o_mask)
                resolved_sparsities[o_n] = frac_pruned

        elif gtype == "channel":
            for q_n, q_m in rec["q_layers"]:
                _zero_rows(q_m, keep_mask)
                resolved_sparsities[q_n] = frac_pruned
            for k_n, k_m in rec["k_layers"]:
                _zero_rows(k_m, keep_mask[:k_m.weight.shape[0]])
                resolved_sparsities[k_n] = frac_pruned
            for v_n, v_m in rec["v_layers"]:
                _zero_rows(v_m, keep_mask[:v_m.weight.shape[0]])
                resolved_sparsities[v_n] = frac_pruned
            for o_n, o_m in rec["o_layers"]:
                _zero_cols(o_m, keep_mask)
                resolved_sparsities[o_n] = frac_pruned

        elif gtype == "individual":
            _zero_rows(rec["module"], keep_mask)
            resolved_sparsities[rec["layer_name"]] = frac_pruned

    return resolved_sparsities


# ======================================================================== #
#  Weight Snapshot & Helper Functions                                      #
# ======================================================================== #

def _snapshot_weights(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Take a memory-efficient CPU clone of all linear layer weights and biases."""
    snapshot: Dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            snapshot[f"{name}.weight"] = module.weight.detach().cpu().clone()
            if getattr(module, "bias", None) is not None:
                snapshot[f"{name}.bias"] = module.bias.detach().cpu().clone()
    return snapshot


def _restore_weights(model: nn.Module, snapshot: Dict[str, torch.Tensor]) -> None:
    """Restore clean weights onto the model in-place."""
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            w_key = f"{name}.weight"
            if w_key in snapshot:
                module.weight.data.copy_(snapshot[w_key].to(module.weight.device))
            b_key = f"{name}.bias"
            if b_key in snapshot and getattr(module, "bias", None) is not None:
                module.bias.data.copy_(snapshot[b_key].to(module.bias.device))


def _get_prunable_layers(
    model: nn.Module,
    layers_to_prune: List[str],
    layers_to_skip: List[str],
) -> List[Tuple[str, nn.Module]]:
    """Return all Linear modules matching inclusion/exclusion patterns."""
    prunable = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if layers_to_skip and any(skip in name for skip in layers_to_skip):
            continue
        if layers_to_prune:
            if any(p in name for p in layers_to_prune):
                prunable.append((name, module))
        else:
            prunable.append((name, module))
    return prunable


def _measure_sparsity(model: nn.Module) -> float:
    """Measure total fractional sparsity (exact zero weights / total weights)."""
    total_zeros = 0
    total_elements = 0
    for module in model.modules():
        if isinstance(module, nn.Linear):
            total_zeros += int((module.weight == 0).sum().item())
            total_elements += module.weight.numel()
    return float(total_zeros / total_elements) if total_elements > 0 else 0.0


def _clone_raw_store(store: PruningScoreStore) -> PruningScoreStore:
    new_store = PruningScoreStore()
    new_store._raw = defaultdict(dict, {
        ln: dict(ts_dict) for ln, ts_dict in store._raw.items()
    })
    new_store._timesteps = list(store._timesteps)
    new_store._layer_order = list(store._layer_order)
    return new_store


def _print_summary(results: Dict[str, Any], eval_datasets: List[str], lm_tasks: List[str]) -> None:
    """Print an ASCII summary table of strategy comparisons."""
    logger.info("=" * 90)
    logger.info("  DREAM PRUNING RESULTS SUMMARY")
    logger.info("=" * 90)
    header = f"{'Strategy':<28} " + " ".join([f"{f'ppl_{d}':>10}" for d in eval_datasets])
    for task in lm_tasks:
        header += f" {task[:8]:>8}"
    header += "  Sparsity"
    logger.info(header)
    logger.info("-" * len(header))

    for strat_name, metrics in results.items():
        row = f"{strat_name:<28} "
        for d in eval_datasets:
            ppl = metrics.get(f"perplexity_{d}", float("nan"))
            row += f"{ppl:>10.2f} " if not math.isnan(ppl) else f"{'nan':>10} "
        for task in lm_tasks:
            acc = metrics.get(f"acc_{task}", float("nan"))
            row += f"{acc:>8.4f} " if not math.isnan(acc) else f"{'nan':>8} "
        sp = metrics.get("actual_sparsity", float("nan")) * 100
        row += f" {sp:>8.2f}%"
        logger.info(row)
    logger.info("=" * 90)


def _plot_comparison(results: Dict[str, Any], output_path: str, eval_datasets: List[str], lm_tasks: List[str]) -> None:
    """Generate and save comparative bar charts of perplexity and downstream accuracy."""
    if not _HAS_MATPLOTLIB:
        return

    strat_names = list(results.keys())
    if not strat_names:
        return

    n_cols = len(eval_datasets) + (1 if lm_tasks else 0)
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, max(6, len(strat_names) * 0.4)), squeeze=False)
    y_pos = np.arange(len(strat_names))

    col_idx = 0
    # Plot perplexity
    for d in eval_datasets:
        vals = [results[s].get(f"perplexity_{d}", float("nan")) for s in strat_names]
        ax = axes[0][col_idx]
        ax.barh(y_pos, vals, color="salmon", alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(strat_names, fontsize=8)
        ax.set_xlabel(f"Perplexity ({d}) [Lower is Better]")
        ax.set_title(f"Dream Diffusion PPL: {d}")
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        col_idx += 1

    # Plot average downstream task accuracy
    if lm_tasks:
        ax = axes[0][col_idx]
        avg_accs = []
        for s in strat_names:
            accs = [results[s].get(f"acc_{task}", float("nan")) for task in lm_tasks]
            valid_accs = [a for a in accs if not math.isnan(a)]
            avg_accs.append(np.mean(valid_accs) if valid_accs else float("nan"))
        ax.barh(y_pos, avg_accs, color="steelblue", alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(strat_names, fontsize=8)
        ax.set_xlabel("Mean Accuracy [Higher is Better]")
        ax.set_title("Downstream Tasks Accuracy")
        ax.grid(axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    logger.info(f"Plot saved to: {output_path}")


# ======================================================================== #
#  CLI Arguments                                                           #
# ======================================================================== #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare pruning aggregation strategies on Dream-7B-Base "
                    "using pre-computed KFAC stores and official Dream evaluation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", default="Dream-org/Dream-v0-Base-7B",
                   help="HuggingFace model ID or local checkpoint path.")
    p.add_argument("--kfac_store", required=True,
                   help="Path to .pt file containing pre-computed KFAC activations and gradients.")
    p.add_argument("--scores_pkl", default=None,
                   help="Optional path to pre-computed PruningScoreStore (.pkl) to bypass score computation.")
    p.add_argument("--sparsity", type=float, default=0.3,
                   help="Per-layer target sparsity.")
    p.add_argument("--global_sparsity", type=float, default=None,
                   help="Global score threshold target sparsity across the entire model.")
    p.add_argument("--total_timesteps", type=int, default=1000,
                   help="Total diffusion timesteps T for weight schedules.")
    p.add_argument("--eval_datasets", nargs="+", default=["wikitext2", "c4"],
                   help="Perplexity evaluation datasets (wikitext2, c4).")
    p.add_argument("--eval_seq_len", type=int, default=512,
                   help="Sequence length for continuous diffusion perplexity evaluation.")
    p.add_argument("--output_dir", default="./strategy_comparison_results_dream",
                   help="Directory for results JSON and plots.")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strategies", nargs="*", default=None,
                   help="Subset of strategy names to run (default: all registered).")
    p.add_argument("--coupling_mode", default="geometric", choices=["arithmetic", "geometric", "harmonic", "sum"],
                   help="Coupling mode for MLP.")
    p.add_argument("--attn_coupling_mode", default="head", choices=["head", "channel", "none"],
                   help="Coupling mode for Attention layers (supports Dream GQA head-wise pruning).")
    p.add_argument("--layers_to_prune", nargs="*", default=[],
                   help="Substring patterns of layer names to prune (empty = prune all prunable linear layers).")
    p.add_argument("--layers_to_skip", nargs="*", default=[],
                   help="Substring patterns of layer names to skip.")
    p.add_argument("--mc_num", type=int, default=32,
                   help="Monte Carlo masking iterations for Dream MC evaluation.")
    p.add_argument("--lm_eval_steps", type=int, default=None,
                   help="Compatibility argument for diffusion steps.")
    p.add_argument("--mc_batch_size", type=int, default=32,
                   help="Batch size for MC evaluation (must divide mc_num).")
    p.add_argument("--lm_eval_tasks", nargs="+",
                   default=["arc_easy", "winogrande", "piqa", "arc_challenge"],
                   help="lm-eval multiple-choice tasks to evaluate.")
    p.add_argument("--lm_eval_limit", type=lambda x: None if x.lower() == "none" else int(x), default=100,
                   help="Max samples per lm-eval task (None = full evaluation).")
    p.add_argument("--add_bos_token", action="store_true", default=True,
                   help="Prepend BOS token (<|beginoftext|>) during evaluation (required by Dream).")
    p.add_argument("--save_model", action="store_true", default=False,
                   help="Save pruned model checkpoint for each strategy.")
    p.add_argument("--skip_baseline_eval", action="store_true", default=False,
                   help="Skip baseline evaluation (0% sparsity).")
    return p.parse_args()


# ======================================================================== #
#  Main Execution Loop                                                     #
# ======================================================================== #

def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    # 1. Load Model & Tokenizer
    logger.info("=" * 65)
    logger.info("  [1/7] Loading Dream model & tokenizer …")
    logger.info("=" * 65)
    model, tokenizer = load_dream_model_and_tokenizer(
        model_path=args.model,
        dtype=args.dtype,
        device=args.device,
    )

    # 2. Evaluation Helper
    def _run_eval(curr_model: nn.Module) -> Dict[str, Any]:
        metrics: Dict[str, Any] = {}

        # Downstream multiple-choice tasks via DreamLM
        if args.lm_eval_tasks and _HAS_LM_EVAL:
            try:
                lm = _wrap_dream_for_lm_eval(
                    model=curr_model,
                    tokenizer=tokenizer,
                    batch_size=args.mc_batch_size,
                    mc_num=args.mc_num,
                    device=args.device,
                )
                task_res = _lm_eval_lib.simple_evaluate(
                    model=lm,
                    tasks=args.lm_eval_tasks,
                    num_fewshot=0,
                    limit=args.lm_eval_limit,
                    log_samples=False,
                )
                if task_res is not None:
                    for task, res_dict in task_res.get("results", {}).items():
                        acc = res_dict.get("acc,none", res_dict.get("acc", float("nan")))
                        metrics[f"acc_{task}"] = acc
                        logger.info(f"    {task}: acc={acc:.4f}")
            except Exception as exc:
                logger.warning(f"  lm-eval task evaluation error: {exc}")

        # Perplexity evaluation using Dream continuous diffusion ELBO
        for ds in args.eval_datasets:
            try:
                ppl = evaluate_perplexity_dream(
                    model=curr_model,
                    tokenizer=tokenizer,
                    dataset=ds,
                    seq_len=args.eval_seq_len,
                    device=args.device,
                    mc_num=min(args.mc_num, 32),
                    mc_batch_size=min(args.mc_batch_size, 4),
                )
                metrics[f"perplexity_{ds}"] = ppl
            except Exception as exc:
                logger.warning(f"  Perplexity evaluation on {ds} failed: {exc}")
                metrics[f"perplexity_{ds}"] = float("nan")

        return metrics

    # 3. Snapshot Clean Weights
    logger.info("  [2/7] Taking snapshot of clean weights …")
    clean_snapshot = _snapshot_weights(model)

    # 4. Load or Compute Raw Scores
    logger.info("  [3/7] Loading KFAC / score store …")
    master_store: Optional[PruningScoreStore] = None

    if args.scores_pkl and os.path.isfile(args.scores_pkl):
        logger.info(f"    Loading pre-computed score store from {args.scores_pkl} …")
        import pickle
        with open(args.scores_pkl, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, PruningScoreStore):
            master_store = data
        elif isinstance(data, dict) and "raw" in data:
            master_store = PruningScoreStore()
            for l_n, per_t in data["raw"].items():
                for t_val, s_t in per_t.items():
                    master_store.add(l_n, int(t_val), s_t.cpu())
            logger.info(f"    Loaded raw scores for {len(master_store._raw)} layers from dict.")

    prunable_layers = _get_prunable_layers(
        model,
        args.layers_to_prune or [],
        args.layers_to_skip or [],
    )
    expected_layer_names = {n for n, _ in prunable_layers}

    if master_store is not None and args.kfac_store and os.path.isfile(args.kfac_store):
        missing_layers = expected_layer_names - set(master_store._raw.keys())
        if missing_layers:
            logger.warning(
                f"    [ScoreStore] scores_pkl is missing {len(missing_layers)} layers "
                f"(loaded {len(master_store._raw)} / {len(expected_layer_names)} prunable layers). "
                f"Computing missing scores from KFAC store '{args.kfac_store}' ..."
            )
            kfac_data = torch.load(args.kfac_store, map_location="cpu")
            weights_by_name = {n: m.weight.detach() for n, m in model.named_modules() if isinstance(m, nn.Linear)}
            added = 0
            for layer_name in missing_layers:
                per_t = kfac_data.get(layer_name)
                W = weights_by_name.get(layer_name)
                if per_t is None or W is None:
                    continue
                is_col = _is_down_proj_layer(layer_name) or _is_attn_out_layer(layer_name)
                for t, stats in per_t.items():
                    if is_col:
                        score = _kfac_obd_col_scores(W, stats)
                    else:
                        score = _kfac_obd_row_scores(W, stats)
                    master_store.add(layer_name, int(t), score.cpu())
                added += 1
            logger.info(f"    [ScoreStore] Augmented {added} missing layers from KFAC store. Total layers in store: {len(master_store._raw)}.")

    if master_store is None:
        logger.info(f"    Computing raw scores from KFAC store {args.kfac_store} …")
        kfac_data = torch.load(args.kfac_store, map_location="cpu")
        master_store = _compute_raw_scores_from_kfac(kfac_data, model, total_timesteps=args.total_timesteps)
        logger.info(f"    Computed raw scores for {len(master_store._raw)} layers.")

    # 5. Evaluate Baseline (0% Sparsity)
    comparison_results: Dict[str, Any] = {}
    json_path = os.path.join(args.output_dir, "strategy_comparison.json")

    if not args.skip_baseline_eval:
        logger.info("  [4/7] Evaluating unpruned baseline …")
        baseline_eval = _run_eval(model)
        comparison_results["baseline_unpruned"] = {
            **baseline_eval,
            "actual_sparsity": 0.0,
            "aggregation_time": 0.0,
            "pruning_time": 0.0,
        }
    else:
        logger.info("  [4/7] Skipping unpruned baseline evaluation (--skip_baseline_eval).")
        if os.path.isfile(json_path):
            try:
                with open(json_path, "r") as f:
                    prev_data = json.load(f)
                if "baseline_unpruned" in prev_data:
                    comparison_results["baseline_unpruned"] = prev_data["baseline_unpruned"]
                    logger.info("    Carrying over baseline_unpruned from existing strategy_comparison.json.")
            except Exception:
                pass

    # 6. Build Strategies & Run Iterations
    all_strategies = _make_strategies(total_timesteps=args.total_timesteps)
    if args.strategies:
        selected_names = set(args.strategies)
        all_strategies = [s for s in all_strategies if s["name"] in selected_names]

    logger.info(f"  [5/7] Comparing {len(all_strategies)} pruning strategies …")
    prunable_layers = _get_prunable_layers(model, args.layers_to_prune, args.layers_to_skip)
    logger.info(f"    Prunable linear layers: {len(prunable_layers)}")

    for idx, strategy in enumerate(all_strategies, 1):
        strat_name = strategy["name"]
        logger.info("-" * 65)
        logger.info(f"  [{idx}/{len(all_strategies)}] Strategy: {strat_name}")
        logger.info("-" * 65)

        # A. Aggregate scores
        t0_agg = time.time()
        temp_store = _clone_raw_store(master_store)
        aggregated_scores = _aggregate_store(temp_store, strategy, total_timesteps=args.total_timesteps)
        agg_time = time.time() - t0_agg

        # B. Apply Pruning
        t0_prune = time.time()
        if args.global_sparsity is not None:
            resolved_sp = _apply_global_sparsity_pruning(
                model=model,
                scores=aggregated_scores,
                prunable_layers=prunable_layers,
                global_sparsity=args.global_sparsity,
                coupling_mode=args.coupling_mode,
                attn_coupling_mode=args.attn_coupling_mode,
            )
        else:
            resolved_sp = _apply_coupled_structured_pruning(
                model=model,
                scores=aggregated_scores,
                prunable_layers=prunable_layers,
                target_sparsity=args.sparsity,
                coupling_mode=args.coupling_mode,
                attn_coupling_mode=args.attn_coupling_mode,
            )
        prune_time = time.time() - t0_prune
        actual_sparsity = _measure_sparsity(model)
        logger.info(f"    Pruned. Actual global sparsity: {actual_sparsity * 100:.2f}% ({len(resolved_sp)} layers)")

        # C. Evaluate
        eval_metrics = _run_eval(model)
        comparison_results[strat_name] = {
            **eval_metrics,
            "actual_sparsity": actual_sparsity,
            "aggregation_time": agg_time,
            "pruning_time": prune_time,
        }

        # D. Save Checkpoint (Optional)
        if args.save_model:
            save_path = os.path.join(args.output_dir, f"model_{strat_name}")
            os.makedirs(save_path, exist_ok=True)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            logger.info(f"    Saved pruned model to {save_path}")

        # E. Restore Clean Weights
        logger.info("    Restoring clean weights for next strategy …")
        _restore_weights(model, clean_snapshot)

    # 7. Print Summary and Save Artifacts
    logger.info("  [6/7] Generating summary …")
    _print_summary(comparison_results, args.eval_datasets, args.lm_eval_tasks)

    json_path = os.path.join(args.output_dir, "strategy_comparison.json")
    with open(json_path, "w") as f:
        json.dump(comparison_results, f, indent=2)
    logger.info(f"  [7/7] Results saved to: {json_path}")

    plot_path = os.path.join(args.output_dir, "strategy_comparison.png")
    _plot_comparison(comparison_results, plot_path, args.eval_datasets, args.lm_eval_tasks)
    logger.info("Done!")


if __name__ == "__main__":
    main()
