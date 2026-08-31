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
from visualization.score_visualizer import save_all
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
    2D Kronecker-OBD saliency score for every weight entry W_ij:
        S_ij = 0.5 * diag(G)_i * diag(A)_j * W_ij^2
    """
    dev = W.device
    Wf  = W.float()
    diag_G = stats["diag_G"].float().to(dev).unsqueeze(1)    # (d_out, 1)
    diag_A = stats["diag_A"].float().to(dev).unsqueeze(0)    # (1, d_in)
    return 0.5 * diag_G * diag_A * (Wf ** 2)                 # (d_out, d_in)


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
DOWN_PROJ_KEYWORDS = ("ff_out", "down_proj", "w2", "fc2", "c_proj")


def _is_up_proj_layer(name: str, keywords: Tuple[str, ...] = UP_PROJ_KEYWORDS) -> bool:
    name_lower = name.lower()
    return any(kw in name_lower for kw in keywords)


def _is_down_proj_layer(name: str, keywords: Tuple[str, ...] = DOWN_PROJ_KEYWORDS) -> bool:
    name_lower = name.lower()
    return any(kw in name_lower for kw in keywords)


def _get_block_prefix(name: str, keywords: Tuple[str, ...] = UP_PROJ_KEYWORDS + DOWN_PROJ_KEYWORDS) -> str:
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

    def _get_block_prefix_for_layer(self, name: str) -> str:
        up_kw = tuple(self._get_arg("up_proj_keywords", UP_PROJ_KEYWORDS))
        down_kw = tuple(self._get_arg("down_proj_keywords", DOWN_PROJ_KEYWORDS))
        return _get_block_prefix(name, up_kw + down_kw)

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

        self._collector = DiffusionKFACCollector(
            self.model, layer_names, self.device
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
        
        # Save to disk before pruning
        save_path = "kfac_store_activations_gradients_backup_2048_ctxlength_256timesteps.pt"
        torch.save(self._kfac_store, save_path)
        logger.info(f"  [KFACOBDDiff] Saved _kfac_store to {save_path}")

    # ------------------------------------------------------------------ #
    #  Step 3 – Compute scores                                           #
    # ------------------------------------------------------------------ #
    def compute_scores(self) -> Dict[str, torch.Tensor]:
        """
        For every (layer, timestep):
          - Structured pruning: computes 1D row scores for up-projections and 
            1D column scores for down-projections.
          - Unstructured/Semi-structured pruning: computes 2D weight entry scores.

        These are stored in PruningScoreStore, then aggregated:
        Optionally saves the store and generates all visualisation plots.

        dict  layer_name -> aggregated score tensor
        """
        logger.info("  [KFACOBDDiff] Computing OBD scores ...")
        sparsity_type = self._get_arg(
            "sparsity_type",
            getattr(getattr(self.config, "sparsity", None), "sparsity_type", SparsityType.STRUCTURED)
        )
        if isinstance(sparsity_type, str):
            is_structured = sparsity_type.lower() == "structured"
        else:
            is_structured = sparsity_type == SparsityType.STRUCTURED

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

                if is_structured:
                    if self._is_down_proj(name):
                        score = _kfac_obd_col_scores(W, stats)
                    else:
                        score = _kfac_obd_row_scores(W, stats)
                else:
                    score = _kfac_obd_2d_scores(W, stats)

                self.score_store.add(name, t, score)
                n_scored += 1

            logger.debug(
                f"    {name}: scored at {n_scored}/{len(self._timestep_list)} "
                f"timesteps."
            )

        # ── Aggregate across timesteps ─────────────────────────────── #
        self.score_store.aggregate(
            method          = self.agg_method,
            total_timesteps = self.total_timesteps,
            alpha_min       = self.alpha_min,
            alpha_max       = self.alpha_max,
        )

        logger.info(self.score_store.summary())

        # ── Persist + visualise ────────────────────────────────────── #
        if self.score_dir is not None and not self.skip_viz:
            os.makedirs(self.score_dir, exist_ok=True)

            store_path = os.path.join(self.score_dir, "pruning_scores_INVERSE.pkl")
            self.score_store.save(store_path)
            logger.info(f"  [KFACOBDDiff] Score store saved: {store_path}")

            viz_dir = os.path.join(self.score_dir, "visualizations")
            save_all(
                self.score_store,
                output_dir         = viz_dir,
                layers_for_heatmap = self.viz_layers,
            )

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
        Apply pruning masks. For structured pruning, uses Coupled Masking for
        paired MLP layers (up_proj / ff_proj and down_proj / ff_out): computes a 
        single 1D neuron mask from combined saliency scores and applies it to 
        rows of up-projections and columns of down-projections simultaneously.
        """
        sparsity_type = self._get_arg(
            "sparsity_type",
            getattr(getattr(self.config, "sparsity", None), "sparsity_type", SparsityType.STRUCTURED)
        )
        if isinstance(sparsity_type, str):
            is_structured = sparsity_type.lower() == "structured"
        else:
            is_structured = sparsity_type == SparsityType.STRUCTURED

        # ── Coupled Masking for Structured Pruning ──────────────────────────── #
        if is_structured:
            prunable_layers = self._get_prunable_layers()

            # Group prunable layers by transformer block prefix
            blocks = defaultdict(list)
            for name, module in prunable_layers:
                prefix = self._get_block_prefix_for_layer(name)
                blocks[prefix].append((name, module))

            processed_layers = set()

            for prefix, block_layers in blocks.items():
                up_layers = [(n, m) for n, m in block_layers if self._is_up_proj(n)]
                down_layers = [(n, m) for n, m in block_layers if self._is_down_proj(n)]

                if up_layers and down_layers:
                    all_up_scores = [scores.get(n) for n, _ in up_layers if scores.get(n) is not None]
                    all_down_scores = [scores.get(n) for n, _ in down_layers if scores.get(n) is not None]

                    if all_up_scores and all_down_scores:
                        u_scores_1d = [s.mean(dim=1) if s.dim() == 2 else s for s in all_up_scores]
                        d_scores_1d = [s.mean(dim=0) if s.dim() == 2 else s for s in all_down_scores]

                        avg_up_score = torch.stack(u_scores_1d).mean(dim=0)
                        avg_down_score = torch.stack(d_scores_1d).mean(dim=0)

                        if avg_up_score.shape == avg_down_score.shape:
                            # Combined 1D score for intermediate neurons
                            coupled_score = 0.5 * (avg_up_score + avg_down_score)
                            d_ff           = coupled_score.numel()
                            layer_sparsity = self._layer_sparsity(up_layers[0][0])
                            k              = max(1, int(math.ceil(d_ff * layer_sparsity)))
                            keep_count = max(1, d_ff - k)
                            top_idx    = torch.topk(coupled_score, k=keep_count, largest=True).indices
                            mask_1d    = torch.zeros(d_ff, dtype=torch.bool, device=coupled_score.device)
                            mask_1d[top_idx] = True   # (d_ff,) keep mask

                            # Apply to up-projections (rows)
                            for u_name, u_module in up_layers:
                                W_u = u_module.weight
                                mask_up = mask_1d.unsqueeze(1).expand_as(W_u)
                                self._apply_mask(u_module, mask_up)
                                if u_module.bias is not None:
                                    with torch.no_grad():
                                        u_module.bias.data *= mask_1d.to(
                                            device=u_module.bias.device,
                                            dtype=u_module.bias.dtype
                                        )
                                actual_sp = (~mask_up).float().mean().item()
                                logger.info(
                                    f"  [KFACOBDDiff] {u_name} (Coupled Row): "
                                    f"pruned to {actual_sp:.1%} sparsity"
                                )
                                processed_layers.add(u_name)

                            # Apply to down-projections (cols)
                            for d_name, d_module in down_layers:
                                W_d = d_module.weight
                                mask_down = mask_1d.unsqueeze(0).expand_as(W_d)
                                self._apply_mask(d_module, mask_down)
                                actual_sp = (~mask_down).float().mean().item()
                                logger.info(
                                    f"  [KFACOBDDiff] {d_name} (Coupled Col): "
                                    f"pruned to {actual_sp:.1%} sparsity"
                                )
                                processed_layers.add(d_name)

            # Fallback for unpaired or attention layers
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
            return

        # ── Fallback for Unstructured / Semi-Structured Modes ──────────────── #
        for name, module in self._get_prunable_layers():
            agg = scores.get(name)
            if agg is None:
                logger.warning(
                    f"  [KFACOBDDiff] No aggregated score for '{name}'. Skipping."
                )
                continue

            W_shape  = module.weight.shape              # (d_out, d_in)
            score_2d = agg if (agg.dim() == 2 and agg.shape == W_shape) else agg.unsqueeze(1).expand(W_shape)

            mask = strategy.compute_mask(score_2d, name)
            self._apply_mask(module, mask)

            actual_sparsity = (~mask).float().mean().item()
            logger.info(
                f"  [KFACOBDDiff] {name}: "
                f"pruned to {actual_sparsity:.1%} sparsity"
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


# Is the score for structural and non-structural pruning correct?
# Up projection score (row based score) is the one that decides which neuron to prune. Down projection score executes it.
# Do we use the W_down Column Score to decide which columns to delete?
# No. We blindly delete the exact columns that correspond to the neurons the Up Projection told us to kill.