"""
kfac_obs_diffusion.py
=====================
Kronecker-Factored Optimal Brain Surgeon (KFAC-OBS) Structural Pruner
for Discrete Diffusion Language Models (LLaDA and compatible architectures).

Theory
------
Unlike KFAC-OBD which uses diagonal Kronecker approximations, KFAC-OBS computes
the exact OBS saliency and weight reconstruction using the full Kronecker-factored
inverse Hessian.

The Fisher / Gauss-Newton Hessian for a Linear layer W (d_out x d_in) is:
    H ≈ A ⊗ G      (d_in·d_out x d_in·d_out)

where:
    A = (1/N) Σ_n  x_n x_n^T      in R^{d_in  x d_in }   (input covariance)
    G = (1/N) Σ_n  g_n g_n^T      in R^{d_out x d_out}   (gradient covariance)

Kronecker-OBS Saliency & Weight Reconstruction
-----------------------------------------------
Removing ROW r  (output neuron r, structured output pruning):
    Saliency:  L_r = 0.5 * θ_r^T A θ_r / [G^{-1}]_{rr}
    Update:    ΔW = -(G^{-1} e_r ⊗ θ_r) / [G^{-1}]_{rr}
                 → in matrix form:
                   ΔW_{ij} = -G^{-1}_{ir} * W_{rj} / [G^{-1}]_{rr}  for i≠r

Removing COLUMN c  (input neuron c, structured input pruning):
    Saliency:  L_c = 0.5 * θ_c^T G θ_c / [A^{-1}]_{cc}
    Update:    ΔW = -(θ_c ⊗ A^{-1} e_c) / [A^{-1}]_{cc}
                 → in matrix form:
                   ΔW_{ij} = -W_{ic} * A^{-1}_{cj} / [A^{-1}]_{cc}  for j≠c
"""

import logging
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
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
from methods.kfac_obd_diffusion import (
    _llada_loss,
    _kfac_obd_row_scores,
    _kfac_obd_col_scores,
    _kfac_obd_2d_scores,
    UP_PROJ_KEYWORDS,
    DOWN_PROJ_KEYWORDS,
    _is_up_proj_layer,
    _is_down_proj_layer,
    _get_block_prefix,
)
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ======================================================================== #
#  Timestep weighting helpers                                               #
# ======================================================================== #

def _build_timestep_weights(
    tag       : str,
    timesteps : List[int],
    T_total   : int   = 1000,
    alpha_min : float = 0.0,
    alpha_max : float = 1.0,
) -> Dict[int, float]:
    """Compute normalised per-timestep weights for score aggregation."""
    T_max = float(max(timesteps)) if timesteps else float(T_total)
    w: Dict[int, float] = {}

    for t in timesteps:
        r = max(0.0, 1.0 - float(t) / T_max)
        if tag == "sum":
            w[t] = 1.0
        elif tag == "mean":
            w[t] = 1.0 / max(len(timesteps), 1)
        elif tag == "inv_linear":
            w[t] = r
        elif tag == "inv_sqrt":
            w[t] = math.sqrt(r)
        elif tag == "inv_quadratic":
            w[t] = r * r
        elif tag == "exp_decay":
            w[t] = math.exp(-2.0 * float(t) / T_max)
        elif tag == "cosine_decay":
            w[t] = 0.5 * (1.0 + math.cos(math.pi * float(t) / T_max))
        elif tag in ("log_decay", "log_weighted", "weighted", "log"):
            log_T   = math.log(T_total) if T_total > 1 else 1.0
            t_term  = max(1.0, float(T_total - t + 1))
            w[t]    = alpha_min + ((alpha_max - alpha_min) / log_T) * math.log(t_term)
        elif tag == "snr":
            w[t] = max(0.0, float(T_max - t) / (float(t) + 10.0))
        else:
            logger.warning(f"[KFAC-OBS] Unknown weight tag '{tag}', falling back to 'sum'.")
            w[t] = 1.0

    total = sum(w.values()) or 1.0
    return {t: v / total for t, v in w.items()}


# ======================================================================== #
#  KFAC-OBS Pruner                                                           #
# ======================================================================== #

@registry.register("kfac_obs_diffusion")
class KFACOBSDiffusionPruner(BasePruner):
    """
    KFAC-OBS Structural Pruner for Discrete Diffusion LMs.
    """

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
        self.agg_method        : str                                      = "log_decay"
        self.alpha_min         : float                                    = 0.0
        self.alpha_max         : float                                    = 1.0

    def _get_arg(self, key: str, default: Any = None) -> Any:
        method_kwargs = getattr(self.config, "method_kwargs", None)
        if isinstance(method_kwargs, dict) and key in method_kwargs and method_kwargs[key] is not None:
            return method_kwargs[key]
        cfg_args = getattr(self.config, "args", None)
        if cfg_args is not None:
            if isinstance(cfg_args, dict) and key in cfg_args and cfg_args[key] is not None:
                return cfg_args[key]
            elif hasattr(cfg_args, key) and getattr(cfg_args, key) is not None:
                return getattr(cfg_args, key)
        if hasattr(self.config, key) and getattr(self.config, key) is not None:
            return getattr(self.config, key)
        for sub_name in ("calibration", "sparsity", "eval", "data"):
            sub_cfg = getattr(self.config, sub_name, None)
            if sub_cfg is not None:
                if isinstance(sub_cfg, dict) and key in sub_cfg and sub_cfg[key] is not None:
                    return sub_cfg[key]
                elif hasattr(sub_cfg, key) and getattr(sub_cfg, key) is not None:
                    return getattr(sub_cfg, key)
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
        target = self._get_arg("sparsity", self._get_arg("target_sparsity", 0.3))
        return float(target)

    def prepare(self) -> None:
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)

        prunable = self._get_prunable_layers()
        layer_names = [n for n, _ in prunable]

        logger.info(
            f"  [KFAC-OBS] Target layers for K-FAC collection ({len(layer_names)}):"
        )
        for n in layer_names:
            logger.info(f"    - {n}")

        self._collector = DiffusionKFACCollector(
            self.model, layer_names, self.device
        )

        self.total_timesteps   = int(self._get_arg("total_timesteps",   self._get_arg("total_steps", 1000)))
        self.num_timesteps     = int(self._get_arg("num_timesteps",     self._get_arg("n_timesteps", 32)))
        self.timestep_strategy = str(self._get_arg("timestep_strategy", self._get_arg("timestep_schedule", "uniform")))
        self.mask_schedule     = str(self._get_arg("mask_schedule",     "linear"))
        self.damp              = float(self._get_arg("damp",            1e-3))
        self.seed              = int(self._get_arg("seed",              getattr(self.config, "seed", 42)))
        self.skip_viz          = bool(self._get_arg("skip_viz",          False))
        self.agg_method        = str(self._get_arg("agg_method",        self._get_arg("score_agg_method", self._get_arg("agg_strategy", "log_decay"))))
        self.alpha_min         = float(self._get_arg("alpha_min",       0.0))
        self.alpha_max         = float(self._get_arg("alpha_max",       1.0))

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
            f"  [KFAC-OBS] Prepared: {len(layer_names)} layers, "
            f"{len(self._timestep_list)} timesteps ({self.timestep_strategy}), "
            f"damp={self.damp}"
        )
        logger.info(
            f"  [KFAC-OBS] Score aggregation method: {self.agg_method} "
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

    def collect(self, calibration_loader) -> None:
        logger.info("  [KFAC-OBS] Collecting K-FAC statistics across timesteps ...")
        assert self._collector is not None, "Call prepare() before collect()."

        if self.mask_token_id is None:
            mask_token_id = self._get_arg("mask_token_id")
            if mask_token_id is None:
                mask_token_id = get_mask_token_id(getattr(self.model, "tokenizer", self.model))
            self.mask_token_id = mask_token_id

        total_batches = 0
        pbar = tqdm(calibration_loader, desc="[KFAC-OBS] Collecting K-FAC", unit="batch", dynamic_ncols=True)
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
                        del loss, noisy_ids, mask

                    except Exception as exc:
                        logger.warning(
                            f"  [KFAC-OBS] Error at t={t_val}: {exc}. Skipping."
                        )
                        self.model.zero_grad(set_to_none=True)
                        continue

                total_batches += 1
                pbar.set_postfix({"batches": total_batches, "timesteps/batch": len(t_iter)})
                if torch.cuda.is_available() and total_batches % 4 == 0:
                    torch.cuda.empty_cache()

        self._kfac_store = self._collector.get_all()
        n_layer_ts = sum(len(ts) for ts in self._kfac_store.values())
        logger.info(
            f"  [KFAC-OBS] Collection complete. "
            f"(layer × timestep) entries: {n_layer_ts}"
        )

        total_bytes = 0
        for ts_dict in self._kfac_store.values():
            for mode_dict in ts_dict.values():
                for t in mode_dict.values():
                    if t is not None:
                        total_bytes += t.element_size() * t.nelement()
        logger.info(f"  [KFAC-OBS] _kfac_store memory footprint: {total_bytes / (1024**2):.2f} MB")

        save_path = "kfac_obs_store_activations_gradients_backup_2048_ctxlength_32timesteps.pt"
        torch.save(self._kfac_store, save_path)
        logger.info(f"  [KFAC-OBS] Saved _kfac_store to {save_path}")

    def compute_scores(self) -> Dict[str, torch.Tensor]:
        logger.info("  [KFAC-OBS] Computing OBS scores ...")
        sparsity_type = self._get_arg(
            "sparsity_type",
            getattr(getattr(self.config, "sparsity", None), "sparsity_type", SparsityType.STRUCTURED)
        )
        if isinstance(sparsity_type, str):
            is_structured = sparsity_type.lower() == "structured"
        else:
            is_structured = sparsity_type == SparsityType.STRUCTURED

        prunable_layers = self._get_prunable_layers()
        for name, module in tqdm(prunable_layers, desc="[KFAC-OBS] Computing OBS scores", unit="layer", dynamic_ncols=True):
            W        = module.weight.data.float()
            ts_store = self._kfac_store.get(name, {})

            if not ts_store:
                logger.warning(
                    f"  [KFAC-OBS] No K-FAC data for '{name}'. Skipping."
                )
                continue

            n_scored = 0
            for t in self._timestep_list:
                stats = ts_store.get(t)

                if not stats or stats.get("diag_G") is None:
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
                f"    {name}: scored at {n_scored}/{len(self._timestep_list)} timesteps."
            )

        if self.agg_method in ("sum", "mean", "log_decay", "log_weighted", "weighted", "log"):
            self.score_store.aggregate(
                method          = self.agg_method,
                total_timesteps = self.total_timesteps,
                alpha_min       = self.alpha_min,
                alpha_max       = self.alpha_max,
            )
        else:
            w_dict = _build_timestep_weights(
                tag       = self.agg_method,
                timesteps = self._timestep_list,
                T_total   = self.total_timesteps,
                alpha_min = self.alpha_min,
                alpha_max = self.alpha_max,
            )
            self.score_store.aggregate(
                custom_weights  = w_dict,
                total_timesteps = self.total_timesteps,
            )

        logger.info(self.score_store.summary())

        if self.score_dir is not None and not self.skip_viz:
            os.makedirs(self.score_dir, exist_ok=True)
            store_path = os.path.join(self.score_dir, "pruning_scores.pkl")
            self.score_store.save(store_path)
            logger.info(f"  [KFAC-OBS] Score store saved: {store_path}")
            viz_dir = os.path.join(self.score_dir, "visualizations")
            save_all(
                self.score_store,
                output_dir         = viz_dir,
                layers_for_heatmap = self.viz_layers,
            )

        return self.score_store.all_aggregated()

    def apply_pruning(
        self,
        scores        : Dict[str, torch.Tensor],
        strategy      = None,
        coupling_mode : str = "geometric",
    ) -> None:
        sparsity_type = self._get_arg(
            "sparsity_type",
            getattr(getattr(self.config, "sparsity", None), "sparsity_type", SparsityType.STRUCTURED)
        )
        if isinstance(sparsity_type, str):
            is_structured = sparsity_type.lower() == "structured"
        else:
            is_structured = sparsity_type == SparsityType.STRUCTURED

        if is_structured:
            prunable_layers = self._get_prunable_layers()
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
                            if coupling_mode == "geometric":
                                coupled_score = torch.sqrt(torch.clamp(avg_up_score * avg_down_score, min=1e-12))
                            elif coupling_mode == "harmonic":
                                coupled_score = (2.0 * avg_up_score * avg_down_score) / (avg_up_score + avg_down_score + 1e-12)
                            else:
                                coupled_score = 0.5 * (avg_up_score + avg_down_score)

                            d_ff           = coupled_score.numel()
                            layer_sparsity = self._layer_sparsity(up_layers[0][0])
                            k              = max(1, int(math.ceil(d_ff * layer_sparsity)))
                            keep_count     = max(1, d_ff - k)
                            top_idx        = torch.topk(coupled_score, k=keep_count, largest=True).indices
                            mask_1d        = torch.zeros(d_ff, dtype=torch.bool, device=coupled_score.device)
                            mask_1d[top_idx] = True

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
                                    f"  [KFAC-OBS] {u_name} (Coupled Row): "
                                    f"pruned to {actual_sp:.1%} sparsity"
                                )
                                processed_layers.add(u_name)

                            for d_name, d_module in down_layers:
                                W_d = d_module.weight
                                mask_down = mask_1d.unsqueeze(0).expand_as(W_d)
                                self._apply_mask(d_module, mask_down)
                                actual_sp = (~mask_down).float().mean().item()
                                logger.info(
                                    f"  [KFAC-OBS] {d_name} (Coupled Col): "
                                    f"pruned to {actual_sp:.1%} sparsity"
                                )
                                processed_layers.add(d_name)

            for name, module in prunable_layers:
                if name in processed_layers:
                    continue
                agg = scores.get(name)
                if agg is None:
                    continue
                W_shape = module.weight.shape
                score_2d = agg if (agg.dim() == 2 and agg.shape == W_shape) else agg.unsqueeze(1).expand(W_shape)
                if strategy is not None:
                    mask = strategy.compute_mask(score_2d, name)
                else:
                    d_num = score_2d.numel()
                    layer_sp = self._layer_sparsity(name)
                    k = max(1, int(math.ceil(d_num * layer_sp)))
                    top_idx = torch.topk(score_2d.flatten(), k=max(1, d_num - k), largest=True).indices
                    mask = torch.zeros_like(score_2d, dtype=torch.bool)
                    mask.flatten()[top_idx] = True
                self._apply_mask(module, mask)
                actual_sp = (~mask).float().mean().item()
                logger.info(
                    f"  [KFAC-OBS] {name}: pruned to {actual_sp:.1%} sparsity"
                )
            return

        for name, module in self._get_prunable_layers():
            agg = scores.get(name)
            if agg is None:
                continue

            W_shape  = module.weight.shape
            score_2d = agg if (agg.dim() == 2 and agg.shape == W_shape) else agg.unsqueeze(1).expand(W_shape)

            if strategy is not None:
                mask = strategy.compute_mask(score_2d, name)
            else:
                d_num = score_2d.numel()
                layer_sp = self._layer_sparsity(name)
                k = max(1, int(math.ceil(d_num * layer_sp)))
                top_idx = torch.topk(score_2d.flatten(), k=max(1, d_num - k), largest=True).indices
                mask = torch.zeros_like(score_2d, dtype=torch.bool)
                mask.flatten()[top_idx] = True

            self._apply_mask(module, mask)

            actual_sparsity = (~mask).float().mean().item()
            logger.info(
                f"  [KFAC-OBS] {name}: pruned to {actual_sparsity:.1%} sparsity"
            )

    def post_process(self) -> None:
        pass

    def cleanup(self) -> None:
        self._kfac_store.clear()
        self.score_store = PruningScoreStore()
        self.state.clear()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("  [KFAC-OBS] Cleanup complete.")
