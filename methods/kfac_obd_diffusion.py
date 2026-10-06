"""
Kronecker-OBD Structural Pruner for Discrete Diffusion Language Models
(LLaDA and compatible architectures).

Discrete diffusion forward process
────────────────────────────────────
At timestep t, a fraction r(t) of the input tokens are replaced with
a special [MASK] token.  The model predicts the original token at each
masked position.  The training objective is:

    L(t) = -E [ Σ_{i: mask_i=1}  log p_θ(x0_i | x_t) ]

This is the discrete analogue of the score-matching / denoising loss
used in continuous diffusion.

K-FAC factors collected per (layer, timestep)
──────────────────────────────────────────────
For a Linear layer with input X ∈ R^{d_in} and output H ∈ R^{d_out}:

    A(t) = (1/N) Σ_n  x_n x_n^T      ∈ R^{d_in  × d_in }
    G(t) = (1/N) Σ_n  g_n g_n^T      ∈ R^{d_out × d_out}

where g_n = ∂L/∂H_n (gradient of loss w.r.t. pre-activation output).

Kronecker-OBD saliency scores
───────────────────────────────
Row scores:
    s_row(t) = 0.5 · diag(G(t)) ⊙ diag(W A(t) W^T)

Column scores:
    s_col(t) = 0.5 · diag(A(t)) ⊙ diag(W^T G(t) W)

Aggregated score (used for pruning decision)
─────────────────────────────────────────────
    s = Σ_t  s(t)          (sum across all calibration timesteps)
"""

import logging
import math
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from collectors.diffusion_collector import DiffusionKFACCollector
from config.base_config import PruningConfig, SparsityScope, SparsityType
from core.base_pruner import BasePruner
from core.registry import registry
from data.diffusion_calibration import (
    get_diffusion_calibration_loader,
    get_mask_token_id,
    get_timestep_schedule,
    mask_tokens,
    masking_ratio,
)
from metrics.diffusion_pruning_score_store import PruningScoreStore
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ======================================================================== #
#  Kronecker-OBD saliency score computation                                  #
# ======================================================================== #

def _kfac_obd_row_scores(
    W: torch.Tensor,
    stats: Dict[str, Optional[torch.Tensor]],
) -> torch.Tensor:
    """
    Kronecker-OBD row saliency score:
        s_row = 0.5 * diag(G) * diag(W A W^T)
    diag(W A W^T) is directly accumulated as mean squared output activations.
    """
    dev = W.device
    diag_G = stats["diag_G"].float().to(dev)
    diag_WAW = stats["diag_WAW"].float().to(dev)
    return 0.5 * diag_G * diag_WAW


def _kfac_obd_col_scores(
    W: torch.Tensor,
    stats: Dict[str, Optional[torch.Tensor]],
) -> torch.Tensor:
    """
    Kronecker-OBD column saliency score:
        s_col = 0.5 * diag(A) * diag(W^T G W)
    """
    dev = W.device
    diag_A = stats["diag_A"].float().to(dev)
    diag_WtGW = stats.get("diag_WtGW")
    if diag_WtGW is not None:
        diag_WtGW = diag_WtGW.float().to(dev)
    else:
        diag_G = stats["diag_G"].float().to(dev)
        diag_WtGW = (diag_G.unsqueeze(1) * (W.float() ** 2)).sum(dim=0)
    return 0.5 * diag_A * diag_WtGW


def _kfac_obd_2d_scores(
    W: torch.Tensor,
    stats: Dict[str, Optional[torch.Tensor]],
) -> torch.Tensor:
    """
    Kronecker-OBD elementwise (2D) saliency score:
        s_ij = 0.5 * diag(G)_i * W_{ij}^2 * diag(A)_j
    """
    dev = W.device
    diag_G = stats["diag_G"].float().to(dev)  # (d_out,)
    diag_A = stats["diag_A"].float().to(dev)  # (d_in,)
    W_sq = W.float() ** 2                     # (d_out, d_in)
    return 0.5 * diag_G.unsqueeze(1) * W_sq * diag_A.unsqueeze(0)


# ======================================================================== #
#  LLaDA loss                                                                #
# ======================================================================== #

def _llada_loss(
    model         : nn.Module,
    masked_ids    : torch.Tensor,   # (B, L)  corrupted input
    original_ids  : torch.Tensor,   # (B, L)  clean target
    mask          : Optional[torch.Tensor] = None, 
    device        : Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Compute the discrete diffusion denoising loss for LLaDA.

    The model outputs logits over the vocabulary for every position.
    Loss is cross-entropy only at masked positions.

        L = -Σ_{i: mask_i} log p_θ(x0_i | x_t)

    If no tokens are masked (t=0) or mask is None, falls back to full cross-entropy.
    """
    out = model(masked_ids)
    logits = out.logits if hasattr(out, "logits") else out

    B, L, V      = logits.shape
    logits_flat  = logits.reshape(B * L, V)        
    targets_flat = original_ids.reshape(B * L)      

    if mask is not None and mask.sum() > 0:
        mask_flat = mask.reshape(B * L)             
        loss = F.cross_entropy(
            logits_flat[mask_flat],
            targets_flat[mask_flat],
            reduction="mean",
        )
    else:
        loss = F.cross_entropy(
            logits_flat,
            targets_flat,
            reduction="mean",
        )
    return loss


# ======================================================================== #
#  Main pruner                                                             #
# ======================================================================== #

UP_PROJ_KEYWORDS = ("ff_proj", "up_proj", "gate_proj", "w1", "w3", "fc1", "c_fc")
DOWN_PROJ_KEYWORDS = ("ff_out", "down_proj", "w2", "fc2")
ATTN_Q_KEYWORDS = ("q_proj", "w_q", "query")
ATTN_K_KEYWORDS = ("k_proj", "w_k", "key")
ATTN_V_KEYWORDS = ("v_proj", "w_v", "value")
ATTN_OUT_KEYWORDS = ("attn_out", "o_proj", "w_o", "c_proj_attn", "out_proj")

ALL_BLOCK_KEYWORDS = UP_PROJ_KEYWORDS + DOWN_PROJ_KEYWORDS + ATTN_Q_KEYWORDS + ATTN_K_KEYWORDS + ATTN_V_KEYWORDS + ATTN_OUT_KEYWORDS


def _is_up_proj_layer(name: str, keywords: Tuple[str, ...] = UP_PROJ_KEYWORDS) -> bool:
    name_lower = name.lower()
    return any(kw in name_lower for kw in keywords)


def _is_down_proj_layer(name: str, keywords: Tuple[str, ...] = DOWN_PROJ_KEYWORDS) -> bool:
    name_lower = name.lower()
    return any(kw in name_lower for kw in keywords)


def _is_q_proj_layer(name: str, keywords: Tuple[str, ...] = ATTN_Q_KEYWORDS) -> bool:
    name_lower = name.lower()
    return any(kw in name_lower for kw in keywords)


def _is_k_proj_layer(name: str, keywords: Tuple[str, ...] = ATTN_K_KEYWORDS) -> bool:
    name_lower = name.lower()
    return any(kw in name_lower for kw in keywords)


def _is_v_proj_layer(name: str, keywords: Tuple[str, ...] = ATTN_V_KEYWORDS) -> bool:
    name_lower = name.lower()
    return any(kw in name_lower for kw in keywords)


def _is_attn_out_layer(name: str, keywords: Tuple[str, ...] = ATTN_OUT_KEYWORDS) -> bool:
    name_lower = name.lower()
    return any(kw in name_lower for kw in keywords)


def _get_block_prefix(name: str, keywords: Tuple[str, ...] = ALL_BLOCK_KEYWORDS) -> str:
    name_lower = name.lower()
    for kw in keywords:
        if kw in name_lower:
            idx = name_lower.find(kw)
            return name[:idx].rstrip(".")
    return name


@registry.register("kfac_obd_diffusion")
class KFACOBDDiffusionPruner(BasePruner):
    def __init__(self, model: nn.Module, config: PruningConfig):
        super().__init__(model, config)
        self._collector        : Optional[DiffusionKFACCollector] = None
        self._kfac_store       : Dict[str, Dict[int, Dict[str, Optional[torch.Tensor]]]] = {}
        self.score_store       : PruningScoreStore                        = PruningScoreStore()
        self._timestep_list    : List[int]                                = []
        self.viz_layers        : Optional[List[str]]                      = None
        self.score_dir         : Optional[str]                            = None
        self.mask_token_id     : Optional[int]                            = None
        self.total_timesteps   : int                                      = 1000
        self.num_timesteps     : int                                      = 32
        self.timestep_strategy : str                                      = "uniform"
        self.mask_schedule     : str                                      = "linear"
        self.damp              : float                                    = 1e-3
        self.seed              : int                                      = 42
        self.skip_viz          : bool                                     = False
        self.agg_method        : str                                      = "sum"
        self.alpha_min         : float                                    = 0.0
        self.alpha_max         : float                                    = 1.0

    def _get_arg(self, key: str, default: Any = None) -> Any:
        """
        Extract configuration values dynamically from config fields, supporting:
          1. config.method_kwargs (dict)
          2. config.args (Namespace or dict)
          3. Direct attributes on self.config
          4. Sub-configs: config.calibration, config.sparsity, config.eval, config.data
          5. self.config as dict
        """
        # 1. Check method_kwargs
        method_kwargs = getattr(self.config, "method_kwargs", None)
        if isinstance(method_kwargs, dict) and key in method_kwargs and method_kwargs[key] is not None:
            return method_kwargs[key]

        # 2. Check config.args (if args namespace or dict attached)
        cfg_args = getattr(self.config, "args", None)
        if cfg_args is not None:
            if isinstance(cfg_args, dict) and key in cfg_args and cfg_args[key] is not None:
                return cfg_args[key]
            elif hasattr(cfg_args, key) and getattr(cfg_args, key) is not None:
                return getattr(cfg_args, key)

        # 3. Check direct attribute on self.config
        if hasattr(self.config, key) and getattr(self.config, key) is not None:
            return getattr(self.config, key)

        # 4. Check sub-configs (calibration, sparsity, eval, data)
        for sub_name in ("calibration", "sparsity", "eval", "data"):
            sub_cfg = getattr(self.config, sub_name, None)
            if sub_cfg is not None:
                if isinstance(sub_cfg, dict) and key in sub_cfg and sub_cfg[key] is not None:
                    return sub_cfg[key]
                elif hasattr(sub_cfg, key) and getattr(sub_cfg, key) is not None:
                    return getattr(sub_cfg, key)

        # 5. Dict config
        if isinstance(self.config, dict) and key in self.config and self.config[key] is not None:
            return self.config[key]

        return default

    def _is_up_proj(self, name: str) -> bool:
        keywords = tuple(self._get_arg("up_proj_keywords", UP_PROJ_KEYWORDS))
        return _is_up_proj_layer(name, keywords)

    def _is_down_proj(self, name: str) -> bool:
        keywords = tuple(self._get_arg("down_proj_keywords", DOWN_PROJ_KEYWORDS))
        return _is_down_proj_layer(name, keywords)

    def _is_attn_out(self, name: str) -> bool:
        keywords = tuple(self._get_arg("attn_out_keywords", ATTN_OUT_KEYWORDS))
        return _is_attn_out_layer(name, keywords)

    def _is_q_proj(self, name: str) -> bool:
        keywords = tuple(self._get_arg("attn_q_keywords", ATTN_Q_KEYWORDS))
        return _is_q_proj_layer(name, keywords)

    def _is_k_proj(self, name: str) -> bool:
        keywords = tuple(self._get_arg("attn_k_keywords", ATTN_K_KEYWORDS))
        return _is_k_proj_layer(name, keywords)

    def _is_v_proj(self, name: str) -> bool:
        keywords = tuple(self._get_arg("attn_v_keywords", ATTN_V_KEYWORDS))
        return _is_v_proj_layer(name, keywords)

    def _get_block_prefix_for_layer(self, name: str) -> str:
        up_kw = tuple(self._get_arg("up_proj_keywords", UP_PROJ_KEYWORDS))
        down_kw = tuple(self._get_arg("down_proj_keywords", DOWN_PROJ_KEYWORDS))
        q_kw = tuple(self._get_arg("attn_q_keywords", ATTN_Q_KEYWORDS))
        k_kw = tuple(self._get_arg("attn_k_keywords", ATTN_K_KEYWORDS))
        v_kw = tuple(self._get_arg("attn_v_keywords", ATTN_V_KEYWORDS))
        o_kw = tuple(self._get_arg("attn_out_keywords", ATTN_OUT_KEYWORDS))
        return _get_block_prefix(name, up_kw + down_kw + q_kw + k_kw + v_kw + o_kw)

    def _layer_sparsity(self, layer_name: str) -> float:
        """Resolve the target sparsity for a given layer."""
        sparsity_cfg = getattr(self.config, "sparsity", None)
        if sparsity_cfg is not None:
            scope = getattr(sparsity_cfg, "scope", None)
            layerwise_enum = getattr(SparsityScope, "LAYERWISE_CUSTOM", None)
            if scope == layerwise_enum or scope == "layerwise_custom":
                layer_map = getattr(sparsity_cfg, "layer_sparsity_map", {})
                if layer_name in layer_map:
                    return float(layer_map[layer_name])
            target_sp = getattr(sparsity_cfg, "target_sparsity", None)
            if target_sp is not None:
                return float(target_sp)

        target = self._get_arg("sparsity", self._get_arg("target_sparsity", 0.5))
        return float(target)

    # ------------------------------------------------------------------ #
    #  Step 1 – Prepare                                                  #
    # ------------------------------------------------------------------ #
    def prepare(self) -> None:
        """
        Prepare model parameters for gradient-based K-FAC collection and instantiate the collector.
        """
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)

        prunable = self._get_prunable_layers()
        layer_names = [n for n, _ in prunable]

        logger.info(
            f"  [KFACOBDDiff] Target layers for K-FAC collection ({len(layer_names)}):"
        )
        for n in layer_names:
            logger.info(f"    - {n}")

        # Read full_matrix flag (True = also accumulate A/G matrices for EigenDamage)
        self.full_matrix = bool(self._get_arg("full_matrix", False))
        self._kfac_save_path      = self._get_arg("kfac_save_path", None)
        self._full_kfac_save_path = self._get_arg("full_kfac_save_path", None)

        if self.full_matrix:
            logger.info(
                "  [KFACOBDDiff] full_matrix=True: will also accumulate full "
                "A (d_in×d_in) and G (d_out×d_out) matrices for EigenDamage."
            )

        self._collector = DiffusionKFACCollector(
            self.model, layer_names, self.device,
            full_matrix=self.full_matrix,
        )

        # Extract config values using config args
        self.num_timesteps = self._get_arg("num_timesteps", self._get_arg("n_timesteps", 32))
        self.timestep_strategy = self._get_arg("timestep_strategy", self._get_arg("timestep_schedule", "uniform"))
        self.total_timesteps = self._get_arg("total_timesteps", self._get_arg("total_steps", 1000))
        self.mask_schedule = self._get_arg("mask_schedule", "linear")
        self.damp = self._get_arg("damp", 1e-3)
        self.seed = self._get_arg("seed", getattr(self.config, "seed", 42))
        self.skip_viz = self._get_arg("skip_viz", False)
        self.agg_method = self._get_arg("agg_method", self._get_arg("score_agg_method", self._get_arg("agg_strategy", "sum")))
        self.alpha_min = float(self._get_arg("alpha_min", 0.0))
        self.alpha_max = float(self._get_arg("alpha_max", 1.0))

        mask_token_id = self._get_arg("mask_token_id")
        if mask_token_id is None:
            mask_token_id = get_mask_token_id(getattr(self.model, "tokenizer", self.model))
        self.mask_token_id = mask_token_id

        self._timestep_list = get_timestep_schedule(
            total_timesteps = self.total_timesteps,
            num_timesteps   = self.num_timesteps,
            strategy        = self.timestep_strategy,
        )
        logger.info(
            f"  [KFACOBDDiff] Timestep schedule ({self.timestep_strategy}): "
            f"{self._timestep_list}"
        )
        logger.info(
            f"  [KFACOBDDiff] Score aggregation method: {self.agg_method} "
            + (f"(alpha_min={self.alpha_min}, alpha_max={self.alpha_max})" if self.agg_method in ("log_decay", "log_weighted", "weighted", "log") else "")
        )

        score_dir = self._get_arg("score_dir")
        if score_dir is None and not self.skip_viz:
            out_dir = self._get_arg("output_dir", getattr(self.config, "output_dir", None))
            if out_dir:
                score_dir = os.path.join(out_dir, "scores")

        if score_dir and not self.skip_viz:
            self.score_dir = os.path.abspath(score_dir)
            self.viz_layers = self._get_arg("viz_layers", None)
        else:
            self.score_dir = None
            self.viz_layers = None

    # ------------------------------------------------------------------ #
    #  Step 2 – Collect                                                  #
    # ------------------------------------------------------------------ #
    def collect(self, calibration_loader) -> None:
        """
        For each (input_ids, timesteps_batch) from calibration_loader:
          1. Apply noise mask X_t ~ q(X_t | X_0, t).
          2. collector.set_timestep(t_val)
          3. Forward pass -> compute ELBO loss.
          4. backward() -> hooks accumulate G.
          5. collector.snapshot(t_val)
        """
        logger.info("  [KFACOBDDiff] Collecting K-FAC statistics across timesteps ...")
        assert self._collector is not None, "Call prepare() before collect()."

        if self.mask_token_id is None:
            mask_token_id = self._get_arg("mask_token_id")
            if mask_token_id is None:
                mask_token_id = get_mask_token_id(getattr(self.model, "tokenizer", self.model))
            self.mask_token_id = mask_token_id

        total_batches = 0
        pbar = tqdm(calibration_loader, desc="[KFACOBDDiff] Collecting K-FAC", unit="batch", dynamic_ncols=True)
        with self._collector.active():
            for batch in pbar:
                if isinstance(batch, (tuple, list)):
                    input_ids = batch[0]
                    t_batch   = batch[1] if len(batch) > 1 else None
                elif isinstance(batch, dict):
                    input_ids = batch["input_ids"]
                    t_batch   = batch.get("timesteps", None)
                else:
                    input_ids = batch
                    t_batch   = None

                input_ids = input_ids.to(self.device)
                batch_size = input_ids.shape[0]

                if t_batch is not None:
                    t_iter = [t_batch[i].item() for i in range(batch_size)]
                else:
                    t_iter = self._timestep_list

                for t_val in t_iter:
                    t_val = int(t_val)

                    noisy_ids, mask = mask_tokens(
                        input_ids       = input_ids,
                        mask_token_id   = self.mask_token_id,
                        t               = t_val,
                        total_timesteps = self.total_timesteps,
                        mask_schedule   = self.mask_schedule,
                        seed            = self.seed,
                    )

                    self._collector.set_timestep(t_val)

                    try:
                        loss = _llada_loss(
                            model        = self.model,
                            masked_ids   = noisy_ids,
                            original_ids = input_ids,
                            mask         = mask,
                            device       = self.device,
                        )

                        loss.backward()

                        self._collector.snapshot(t_val)
                        self.model.zero_grad(set_to_none=True)

                    except Exception as exc:
                        logger.warning(
                            f"  [KFACOBDDiff] Error at t={t_val}: {exc}. Skipping."
                        )
                        self.model.zero_grad(set_to_none=True)
                        continue

                total_batches += 1
                pbar.set_postfix({"batches": total_batches, "timesteps/batch": len(t_iter)})

        self._kfac_store = self._collector.get_all()
        n_layer_ts = sum(len(ts) for ts in self._kfac_store.values())
        logger.info(
            f"  [KFACOBDDiff] Collection complete. "
            f"(layer × timestep) entries: {n_layer_ts}"
        )

        # Calculate and log the size of _kfac_store
        total_bytes = 0
        for ts_dict in self._kfac_store.values():
            for mode_dict in ts_dict.values():
                for t in mode_dict.values():
                    if t is not None:
                        total_bytes += t.element_size() * t.nelement()
        logger.info(f"  [KFACOBDDiff] _kfac_store memory footprint: {total_bytes / (1024**2):.2f} MB")

        # ── Save diagonal KFAC store ──────────────────────────────────────── #
        diag_save_path = getattr(self, "_kfac_save_path", None)
        if not diag_save_path:
            diag_save_path = "kfac_store_activations_gradients_backup_2048_ctxlength_64timesteps_flare.pt"
        os.makedirs(os.path.dirname(os.path.abspath(diag_save_path)), exist_ok=True)
        torch.save(self._kfac_store, diag_save_path)
        logger.info(f"  [KFACOBDDiff] Diagonal KFAC store saved → {diag_save_path}")

        # ── Save full-matrix KFAC store (EigenDamage) ──────────────────── #
        if getattr(self, "full_matrix", False):
            full_mats = self._collector.get_full_matrices()
            full_bytes = 0
            for layer_mats in full_mats.values():
                for mat in layer_mats.values():
                    if mat is not None:
                        full_bytes += mat.element_size() * mat.nelement()
            logger.info(
                f"  [KFACOBDDiff] Full-matrix store size: "
                f"{full_bytes / (1024**3):.2f} GB  ({len(full_mats)} layers)"
            )
            full_save_path = getattr(self, "_full_kfac_save_path", None)
            if not full_save_path:
                full_save_path = "kfac_store_full_matrices.pt"
            os.makedirs(os.path.dirname(os.path.abspath(full_save_path)), exist_ok=True)
            torch.save(full_mats, full_save_path)
            logger.info(f"  [KFACOBDDiff] Full-matrix KFAC store saved → {full_save_path}")


    # ------------------------------------------------------------------ #
    #  Step 3 – Compute scores                                           #
    # ------------------------------------------------------------------ #
    def compute_scores(self) -> Dict[str, torch.Tensor]:
        """
        For every (layer, timestep):
          - Computes 1D row scores for output-pruned projections (up_proj, gate_proj, q_proj, k_proj, v_proj)
          - Computes 1D column scores for input-pruned projections (down_proj, attn_out)

        These are stored in PruningScoreStore, then aggregated across timesteps.
        Optionally saves the store and generates visualization plots.

        dict  layer_name -> aggregated score tensor
        """
        logger.info("  [KFACOBDDiff] Computing OBD scores ...")
        prunable_layers = self._get_prunable_layers()
        for name, module in tqdm(prunable_layers, desc="[KFACOBDDiff] Computing OBD scores", unit="layer", dynamic_ncols=True):
            W        = module.weight.data.float()   # (d_out, d_in)
            ts_store = self._kfac_store.get(name, {})

            if not ts_store:
                logger.warning(
                    f"  [KFACOBDDiff] No K-FAC data for '{name}'. Skipping."
                )
                continue

            n_scored = 0
            for t in self._timestep_list:
                stats = ts_store.get(t)

                if not stats or stats.get("diag_G") is None:
                    logger.debug(
                        f"    {name} @ t={t}: missing factor – skipped."
                    )
                    continue

                if self._is_down_proj(name) or self._is_attn_out(name):
                    score = _kfac_obd_col_scores(W, stats)
                else:
                    score = _kfac_obd_row_scores(W, stats)

                self.score_store.add(name, t, score)
                n_scored += 1

            logger.debug(
                f"    {name}: scored at {n_scored}/{len(self._timestep_list)} "
                f"timesteps."
            )

        # ── Aggregate across timesteps ─────────────────────────────── #
        # The score store implements sum / mean / log_decay itself; other
        # weightings (snr, inv_linear, exp_decay, ...) share the KFAC-OBS
        # weight builder so both methods weight timesteps identically.
        custom_weights = None
        if self.agg_method == "snr_weighted":   # name used in compare_pruning_strategies.py
            self.agg_method = "snr"
        if self.agg_method not in ("sum", "mean", "log_decay", "log_weighted", "weighted", "log"):
            # Local import: kfac_obs_diffusion imports from this module.
            from methods.kfac_obs_diffusion import _build_timestep_weights
            known = ("inv_linear", "inv_sqrt", "inv_quadratic", "exp_decay", "cosine_decay", "snr")
            if self.agg_method not in known:
                raise ValueError(
                    f"Unknown agg_method '{self.agg_method}' for kfac_obd_diffusion. "
                    f"Choose from: sum, mean, log_decay, {', '.join(known)}"
                )
            custom_weights = _build_timestep_weights(
                self.agg_method, self.score_store._timesteps,
                T_total=self.total_timesteps,
                alpha_min=self.alpha_min, alpha_max=self.alpha_max,
            )
            logger.info(
                f"  [KFACOBDDiff] '{self.agg_method}' timestep weights: "
                f"{ {t: round(w, 4) for t, w in sorted(custom_weights.items())} }"
            )
        self.score_store.aggregate(
            method          = self.agg_method,
            total_timesteps = self.total_timesteps,
            alpha_min       = self.alpha_min,
            alpha_max       = self.alpha_max,
            custom_weights  = custom_weights,
        )

        logger.info(self.score_store.summary())

        # ── Persist + visualise ────────────────────────────────────── #
        if self.score_dir is not None and not self.skip_viz:
            os.makedirs(self.score_dir, exist_ok=True)

            store_path = os.path.join(self.score_dir, "pruning_scores_INVERSE.pkl")
            self.score_store.save(store_path)
            logger.info(f"  [KFACOBDDiff] Score store saved: {store_path}")

        return self.score_store.all_aggregated()

    # ------------------------------------------------------------------ #
    #  Step 4 – Apply pruning                                            #
    # ------------------------------------------------------------------ #
    def apply_pruning(
        self,
        scores  : Dict[str, torch.Tensor],
        strategy,
    ) -> None:
        """
        Apply structured pruning masks for paired MLP layers (up_proj / ff_proj and
        down_proj / ff_out) and Attention layers (q, k, v, attn_out).

        Three phases:
          1. Score structural units per block (MLP intermediate channels;
             attention heads or channels) by coupling the per-layer scores.
          2. Choose which units to keep, according to sparsity scope:
               - layerwise (local / layerwise_custom): each block's MLP and
                 attention are pruned to the target independently;
               - global: all MLP channels across blocks are ranked jointly,
                 and all attention units jointly, so the target holds overall
                 while per-block sparsity varies.  Each block keeps at least
                 one unit; `max_layer_sparsity` optionally caps any block.
             Units already pruned (all-zero weights, e.g. from an earlier
             iterative stage) always rank lowest, so they stay pruned and
             count toward the target.
          3. Apply the keep masks, then log a per-block summary.
        """
        prunable_layers = self._get_prunable_layers()

        # Group prunable layers by transformer block prefix
        blocks = defaultdict(list)
        for name, module in prunable_layers:
            prefix = self._get_block_prefix_for_layer(name)
            blocks[prefix].append((name, module))

        processed_layers = set()
        coupling_mode      = self._get_arg("coupling_mode", "geometric")
        attn_coupling_mode = self._get_arg("attn_coupling_mode", "head")

        # ── 1. Unit scores per block ───────────────────────────────── #
        mlp_groups : List[Dict[str, Any]] = []
        attn_groups: List[Dict[str, Any]] = []
        for prefix, block_layers in blocks.items():
            g = self._mlp_unit_group(prefix, block_layers, scores, coupling_mode)
            if g is not None:
                mlp_groups.append(g)
                processed_layers.update(n for n, _ in g["up"] + g["down"])
            if attn_coupling_mode in ("head", "channel"):
                a = self._attn_unit_group(prefix, block_layers, scores, attn_coupling_mode)
                if a is not None:
                    attn_groups.append(a)
                    processed_layers.update(n for n, _ in a["q"] + a["k"] + a["v"] + a["o"])

        # ── 2. Select units to keep ────────────────────────────────── #
        scope = self._scope_name()
        logger.info(
            f"  [KFACOBDDiff] Sparsity scope: {scope} "
            f"(MLP groups={len(mlp_groups)}, attention groups={len(attn_groups)}, "
            f"attention unit={attn_coupling_mode})"
        )
        for pool in (mlp_groups, attn_groups):
            if not pool:
                continue
            if scope == "global":
                self._select_global(pool)
            else:
                self._select_layerwise(pool)

        # ── 3. Apply masks ─────────────────────────────────────────── #
        for g in mlp_groups:
            self._apply_mlp_group(g)
        for a in attn_groups:
            self._apply_attn_group(a)

        self._log_unit_summary(mlp_groups, attn_groups)

        # Fallback for unpaired layers
        for name, module in prunable_layers:
            if name in processed_layers:
                continue
            agg = scores.get(name)
            if agg is None:
                continue
            W_shape = module.weight.shape
            score_2d = agg if (agg.dim() == 2 and agg.shape == W_shape) else agg.unsqueeze(1).expand(W_shape)
            mask = strategy.compute_mask(score_2d, name)
            self._apply_mask(module, mask)
            actual_sp = (~mask).float().mean().item()
            logger.info(
                f"  [KFACOBDDiff] {name}: pruned to {actual_sp:.1%} sparsity"
            )

    # ------------------------------------------------------------------ #
    #  apply_pruning helpers                                             #
    # ------------------------------------------------------------------ #
    def _scope_name(self) -> str:
        scope = getattr(getattr(self.config, "sparsity", None), "scope", None)
        value = getattr(scope, "value", scope)
        return "global" if value == "global" else "layerwise"

    @staticmethod
    def _to_1d(score: torch.Tensor, dim: int) -> torch.Tensor:
        return score.mean(dim=dim) if score.dim() == 2 else score

    def _mlp_unit_group(self, prefix, block_layers, scores, coupling_mode) -> Optional[Dict[str, Any]]:
        """Coupled per-channel scores for one block's MLP (None if not prunable)."""
        up_layers   = [(n, m) for n, m in block_layers if self._is_up_proj(n)]
        down_layers = [(n, m) for n, m in block_layers if self._is_down_proj(n)]
        if not (up_layers and down_layers):
            return None
        all_up_scores   = [scores.get(n) for n, _ in up_layers if scores.get(n) is not None]
        all_down_scores = [scores.get(n) for n, _ in down_layers if scores.get(n) is not None]
        if not (all_up_scores and all_down_scores):
            return None

        u_scores_1d = [self._to_1d(s, 1) for s in all_up_scores]
        d_scores_1d = [self._to_1d(s, 0) for s in all_down_scores]
        if coupling_mode == "sum":
            coupled_score = torch.stack(u_scores_1d).sum(dim=0) + torch.stack(d_scores_1d).sum(dim=0)
        else:
            avg_up   = torch.stack(u_scores_1d).mean(dim=0)
            avg_down = torch.stack(d_scores_1d).mean(dim=0)
            if coupling_mode == "geometric":
                coupled_score = torch.sqrt(torch.clamp(avg_up * avg_down, min=1e-12))
            elif coupling_mode == "harmonic":
                coupled_score = (2.0 * avg_up * avg_down) / (avg_up + avg_down + 1e-12)
            else:
                coupled_score = 0.5 * (avg_up + avg_down)

        # A channel is alive if any up-projection row is non-zero.
        alive = torch.zeros(coupled_score.numel(), dtype=torch.bool, device=coupled_score.device)
        for _, u_module in up_layers:
            alive |= (u_module.weight.data != 0).any(dim=1).to(alive.device)

        return {
            "prefix"  : prefix,
            "kind"    : "channel",
            "score"   : coupled_score.float(),
            "alive"   : alive,
            "sparsity": self._layer_sparsity(up_layers[0][0]),
            "up"      : up_layers,
            "down"    : down_layers,
        }

    def _attn_unit_group(self, prefix, block_layers, scores, attn_coupling_mode) -> Optional[Dict[str, Any]]:
        """Per-head or per-channel attention scores for one block (None if not prunable)."""
        q_layers = [(n, m) for n, m in block_layers if self._is_q_proj(n)]
        k_layers = [(n, m) for n, m in block_layers if self._is_k_proj(n)]
        v_layers = [(n, m) for n, m in block_layers if self._is_v_proj(n)]
        o_layers = [(n, m) for n, m in block_layers if self._is_attn_out(n)]
        if not (q_layers and o_layers):
            return None
        q_name, q_module = q_layers[0]
        o_name, o_module = o_layers[0]
        q_score = scores.get(q_name)
        o_score = scores.get(o_name)
        if q_score is None or o_score is None:
            return None

        q_score_1d = self._to_1d(q_score, 1)
        o_score_1d = self._to_1d(o_score, 0)
        k_score_1d = None
        if k_layers and scores.get(k_layers[0][0]) is not None:
            k_score_1d = self._to_1d(scores.get(k_layers[0][0]), 1)
        v_score_1d = None
        if v_layers and scores.get(v_layers[0][0]) is not None:
            v_score_1d = self._to_1d(scores.get(v_layers[0][0]), 1)
        d_model = q_score_1d.numel()

        # Channel alive if its q row or o column is non-zero.
        alive_ch = (
            (q_module.weight.data != 0).any(dim=1) | (o_module.weight.data != 0).any(dim=0)
        ).to(q_score_1d.device)

        group: Dict[str, Any] = {
            "prefix"  : prefix,
            "sparsity": self._layer_sparsity(q_name),
            "q": q_layers, "k": k_layers, "v": v_layers, "o": o_layers,
        }

        if attn_coupling_mode == "head":
            # NOTE: GQA/MQA – K/V heads are shared by g = n_heads / n_kv_heads
            # query heads; their scores are split evenly across the group and a
            # KV head is kept if any query head in its group is kept.
            cfg = getattr(self.model, "config", None)
            n_heads = getattr(cfg, "n_heads", getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 32)))
            n_kv_heads = getattr(cfg, "n_kv_heads", getattr(cfg, "num_key_value_heads", n_heads))
            if n_kv_heads is None:
                n_kv_heads = n_heads
            head_dim = d_model // n_heads
            g = max(1, n_heads // n_kv_heads)

            head_damages = torch.zeros(n_heads, device=q_score_1d.device, dtype=torch.float32)
            for h_idx in range(n_heads):
                c_start, c_end = h_idx * head_dim, (h_idx + 1) * head_dim
                dq = q_score_1d[c_start:c_end].sum()
                do = o_score_1d[c_start:c_end].sum()
                h_kv = h_idx // g
                kv_start, kv_end = h_kv * head_dim, (h_kv + 1) * head_dim
                dk = k_score_1d[kv_start:kv_end].sum() / float(g) if k_score_1d is not None else 0.0
                dv = v_score_1d[kv_start:kv_end].sum() / float(g) if v_score_1d is not None else 0.0
                head_damages[h_idx] = dq + dk + dv + do

            group.update({
                "kind"      : "head",
                "score"     : head_damages,
                "alive"     : alive_ch.view(n_heads, head_dim).any(dim=1),
                "head_dim"  : head_dim,
                "n_kv_heads": n_kv_heads,
                "g"         : g,
            })
        else:
            channel_damages = (q_score_1d + o_score_1d).float()
            if k_score_1d is not None and k_score_1d.shape == q_score_1d.shape:
                channel_damages += k_score_1d
            if v_score_1d is not None and v_score_1d.shape == q_score_1d.shape:
                channel_damages += v_score_1d
            group.update({"kind": "channel", "score": channel_damages, "alive": alive_ch})
        return group

    @staticmethod
    def _ranking_score(group: Dict[str, Any]) -> torch.Tensor:
        """Scores with already-pruned units forced to the bottom."""
        s = group["score"].float().clone()
        s[~group["alive"].to(s.device)] = float("-inf")
        return s

    def _select_layerwise(self, pool: List[Dict[str, Any]]) -> None:
        """Prune each group to its own target sparsity."""
        for grp in pool:
            n = grp["score"].numel()
            n_prune    = max(1, int(math.ceil(n * grp["sparsity"])))
            keep_count = max(1, n - n_prune)
            keep_idx   = torch.topk(self._ranking_score(grp), k=keep_count, largest=True).indices
            keep = torch.zeros(n, dtype=torch.bool, device=grp["score"].device)
            keep[keep_idx] = True
            grp["keep"] = keep

    def _select_global(self, pool: List[Dict[str, Any]]) -> None:
        """Rank units of all groups in the pool jointly and prune the lowest."""
        target = float(pool[0]["sparsity"])
        max_sp = self._get_arg("max_layer_sparsity", None)
        sizes  = [grp["score"].numel() for grp in pool]
        total  = sum(sizes)

        ranked = []
        for grp, n in zip(pool, sizes):
            s = self._ranking_score(grp).cpu()
            # Protect each group's best units so no block is emptied (or, with
            # max_layer_sparsity, pruned beyond the cap).
            n_protect = 1
            if max_sp is not None:
                n_protect = max(1, int(math.ceil(n * (1.0 - float(max_sp)))))
            s[torch.topk(s, k=min(n_protect, n), largest=True).indices] = float("inf")
            ranked.append(s)
        flat = torch.cat(ranked)

        n_prune   = int(math.ceil(total * target))
        prunable  = int((flat != float("inf")).sum().item())   # everything not protected
        if n_prune > prunable:
            logger.warning(
                f"  [KFACOBDDiff] Global target {target:.2%} needs {n_prune} units but only "
                f"{prunable} are prunable under the per-block limits; pruning {prunable}."
            )
            n_prune = prunable

        prune_idx = torch.topk(flat, k=n_prune, largest=False).indices
        keep_flat = torch.ones(total, dtype=torch.bool)
        keep_flat[prune_idx] = False

        offset = 0
        for grp, n in zip(pool, sizes):
            grp["keep"] = keep_flat[offset:offset + n].to(grp["score"].device)
            offset += n

    def _apply_mlp_group(self, grp: Dict[str, Any]) -> None:
        mask_1d = grp["keep"]
        for u_name, u_module in grp["up"]:
            mask_up = mask_1d.to(u_module.weight.device).unsqueeze(1).expand_as(u_module.weight)
            self._apply_mask(u_module, mask_up)
            if u_module.bias is not None:
                with torch.no_grad():
                    u_module.bias.data *= mask_1d.to(device=u_module.bias.device, dtype=u_module.bias.dtype)
            logger.info(
                f"  [KFACOBDDiff] {u_name} (Coupled Row): "
                f"pruned to {(~mask_up).float().mean().item():.1%} sparsity"
            )
        for d_name, d_module in grp["down"]:
            mask_down = mask_1d.to(d_module.weight.device).unsqueeze(0).expand_as(d_module.weight)
            self._apply_mask(d_module, mask_down)
            logger.info(
                f"  [KFACOBDDiff] {d_name} (Coupled Col): "
                f"pruned to {(~mask_down).float().mean().item():.1%} sparsity"
            )

    def _apply_attn_group(self, grp: Dict[str, Any]) -> None:
        keep = grp["keep"]
        if grp["kind"] == "head":
            head_dim, g, n_kv_heads = grp["head_dim"], grp["g"], grp["n_kv_heads"]
            q_o_mask_1d = keep.repeat_interleave(head_dim)
            kv_head_keep = torch.stack([keep[h * g:(h + 1) * g].any() for h in range(n_kv_heads)])
            kv_mask_1d = kv_head_keep.repeat_interleave(head_dim)
            row_masks = {"q": q_o_mask_1d, "k": kv_mask_1d, "v": kv_mask_1d}
            o_mask_1d, tag = q_o_mask_1d, "Head"
        else:
            row_masks = {"q": keep, "k": keep, "v": keep}
            o_mask_1d, tag = keep, "Channel"

        for key in ("q", "k", "v"):
            for n, m in grp[key]:
                mask_1d = row_masks[key][:m.weight.shape[0]].to(m.weight.device)
                mask = mask_1d.unsqueeze(1).expand_as(m.weight)
                self._apply_mask(m, mask)
                logger.info(
                    f"  [KFACOBDDiff] {n} (Coupled {tag} Row): "
                    f"pruned to {(~mask).float().mean().item():.1%} sparsity"
                )
        for n, m in grp["o"]:
            mask = o_mask_1d.to(m.weight.device).unsqueeze(0).expand_as(m.weight)
            self._apply_mask(m, mask)
            logger.info(
                f"  [KFACOBDDiff] {n} (Coupled {tag} Col): "
                f"pruned to {(~mask).float().mean().item():.1%} sparsity"
            )

    def _log_unit_summary(self, mlp_groups: List[Dict[str, Any]], attn_groups: List[Dict[str, Any]]) -> None:
        """Per-block table of pruned units: cumulative and newly pruned this step."""
        if not mlp_groups and not attn_groups:
            return

        def _counts(grp):
            keep, alive = grp["keep"].cpu(), grp["alive"].cpu()
            n = keep.numel()
            return n, int((~keep).sum()), int((~keep & alive).sum())

        def _block_key(prefix):
            # MLP and attention prefixes can differ (e.g. 'layers.3' vs
            # 'layers.3.self_attn'); key rows by block index when present.
            m = re.search(r"\.(?:blocks|layers|h)\.(\d+)", "." + prefix)
            return (0, int(m.group(1))) if m else (1, prefix)

        rows = {}
        for grp in mlp_groups:
            rows.setdefault(_block_key(grp["prefix"]), {})["mlp"] = _counts(grp)
        for grp in attn_groups:
            rows.setdefault(_block_key(grp["prefix"]), {})["attn"] = _counts(grp)
        attn_unit = attn_groups[0]["kind"] + "s" if attn_groups else "units"

        def _cell(c):
            if c is None:
                return f"{'-':>28s}"
            n, pruned, new = c
            return f"{pruned:>6,}/{n:<6,} {pruned / n:>6.1%} (+{new:,})".rjust(28)

        logger.info(f"  [KFACOBDDiff] Units pruned per block (total pruned / units, sparsity, +new this step)")
        logger.info(f"    {'block':<10s} {'MLP channels':>28s} {'attention ' + attn_unit:>28s}")
        tot = {"mlp": [0, 0, 0], "attn": [0, 0, 0]}
        for key in sorted(rows):
            r = rows[key]
            label = str(key[1])
            logger.info(f"    {label:<10s} {_cell(r.get('mlp'))} {_cell(r.get('attn'))}")
            for key in ("mlp", "attn"):
                if key in r:
                    tot[key] = [a + b for a, b in zip(tot[key], r[key])]
        logger.info(
            f"    {'TOTAL':<10s} "
            f"{_cell(tuple(tot['mlp']) if tot['mlp'][0] else None)} "
            f"{_cell(tuple(tot['attn']) if tot['attn'][0] else None)}"
        )


    # ------------------------------------------------------------------ #
    #  Step 5 – Post-process                                             #
    # ------------------------------------------------------------------ #
    def post_process(self) -> None:
        """
        Post-process cleanup after pruning.
        """
        pass

    # ------------------------------------------------------------------ #
    #  Step 6 – Cleanup                                                  #
    # ------------------------------------------------------------------ #
    def cleanup(self) -> None:
        self._kfac_store.clear()
        self.score_store = PruningScoreStore()
        self.state.clear()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        logger.info("  [KFACOBDDiff] Cleanup complete.")
