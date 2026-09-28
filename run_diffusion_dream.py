"""
run_diffusion_dream.py

Dedicated entry point for Kronecker-OBD structural pruning of Dream Diffusion Language Models
(e.g., Dream-org/Dream-v0-Base-7B and Dream-org/Dream-v0-Instruct-7B).

Core Differences from LLaDA:
----------------------------
1. Denoising Loss & Gradient Alignment:
   Dream's raw output logits are offset by 1 position:
       logits = model(masked_ids).logits
       logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
   Without this shift, cross-entropy compares token i+1 predictions against token i,
   corrupting the backward pass and producing noisy gradient covariance matrices G(t).

2. Protected Tokens:
   BOS (<|beginoftext|> = 151665) and EOS (<|endoftext|> = 151643) are explicitly unmasked
   during calibration and evaluation:
       mask[:, 0] = False
       mask[:, -1] = False

3. Special Tokens:
   - mask_token_id: 151666 (<|mask|>)
   - bos_token_id:  151665 (<|beginoftext|>)
   - eos_token_id:  151643 (<|endoftext|>)

4. GQA Attention Pruning:
   Dream-7B uses Grouped Query Attention (28 query heads, 4 KV heads).
   Head-wise pruning groups g = 28 // 4 = 7 query heads per KV head to preserve GQA validity.

5. Evaluation:
   - Continuous-time diffusion ELBO perplexity on wikitext2 and c4.
   - Downstream multiple-choice evaluation (arc_easy, arc_challenge, piqa, winogrande) via DreamLM.

Usage:
------
# 1. Full end-to-end KFAC collection, pruning, and evaluation:
python run_diffusion_dream.py \\
    --model Dream-org/Dream-v0-Base-7B \\
    --output_dir ./dream_pruned_30 \\
    --global_sparsity 0.30 \\
    --attn_coupling_mode head \\
    --coupling_mode geometric \\
    --agg_method log_decay \\
    --cal_dataset c4 \\
    --cal_samples 128 \\
    --eval_tasks arc_easy arc_challenge piqa winogrande \\
    --eval_limit 100

# 2. Prune using an existing pre-computed KFAC store:
python run_diffusion_dream.py \\
    --model Dream-org/Dream-v0-Base-7B \\
    --kfac_store activations_gradients_pt_files/kfac_store_activations_gradients_backup_2048_ctxlength_64timesteps_dream_base.pt \\
    --global_sparsity 0.30 \\
    --output_dir ./dream_pruned_from_store \\
    --eval_tasks arc_easy arc_challenge piqa winogrande
"""

import argparse
import copy
import json
import logging
import math
import os
import random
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

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.base_config import (
    CalibrationConfig,
    EvalConfig,
    PruningConfig,
    SparsityConfig,
    SparsityScope,
    SparsityType,
)
from collectors.diffusion_collector import DiffusionKFACCollector
from data.calibration import _load_wikitext2, _load_c4
from data.diffusion_calibration import (
    get_diffusion_calibration_loader,
    get_timestep_schedule,
    mask_tokens,
)
from export.serializer import Serializer
from metrics.diffusion_pruning_score_store import PruningScoreStore
from metrics.efficiency import EfficiencyMetrics
from metrics.sparsity import SparsityMetrics
from utils.logging_utils import setup_logging
from visualization.score_visualizer import save_all

# Import methods helpers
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

# Import Dream evaluation helpers from compare_pruning_strategies_dream
from compare_pruning_strategies_dream import (
    DreamLM,
    _wrap_dream_for_lm_eval,
    evaluate_perplexity_dream,
    load_dream_model_and_tokenizer,
    DREAM_MASK_TOKEN_ID_DEFAULT,
    DREAM_BOS_TOKEN_ID_DEFAULT,
    DREAM_EOS_TOKEN_ID_DEFAULT,
    _apply_coupled_structured_pruning,
    _apply_global_sparsity_pruning,
    _get_prunable_layers,
    _measure_sparsity,
)

try:
    import lm_eval as _lm_eval_lib
    _HAS_LM_EVAL = True
except ImportError:
    _lm_eval_lib = None
    _HAS_LM_EVAL = False

logger = logging.getLogger(__name__)


# ======================================================================== #
#  Dream Denoising Loss                                                    #
# ======================================================================== #

def _dream_loss(
    model: nn.Module,
    masked_ids: torch.Tensor,
    original_ids: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Compute discrete diffusion denoising loss for Dream.
    Crucial fix: Applies Dream logit shift so position i accurately predicts token i.
    """
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(masked_ids)
        logits = out.logits if hasattr(out, "logits") else out
        # Shift logits: logits[:, i] aligns with token i
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

    B, L, V = logits.shape
    logits_flat = logits.reshape(B * L, V)
    targets_flat = original_ids.reshape(B * L)

    if mask is not None and mask.sum() > 0:
        mask_flat = mask.reshape(B * L)
        loss = F.cross_entropy(logits_flat[mask_flat], targets_flat[mask_flat], reduction="mean")
    else:
        loss = F.cross_entropy(logits_flat, targets_flat, reduction="mean")

    return loss


# ======================================================================== #
#  Dream K-FAC OBD Pruner                                                  #
# ======================================================================== #

class DreamKFACOBDPruner:
    """
    Kronecker-OBD Structural Pruner tailored for Dream Diffusion Language Models.
    Manages timestep-aware K-FAC collection with shifted denoising loss and protected BOS/EOS tokens.
    """

    def __init__(self, model: nn.Module, config: PruningConfig):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)

        mkwargs = config.method_kwargs or {}
        self.mask_token_id = getattr(config, "mask_token_id", None) or DREAM_MASK_TOKEN_ID_DEFAULT
        self.total_timesteps = mkwargs.get("total_timesteps", 1000)
        self.num_timesteps = mkwargs.get("num_timesteps", 32)
        self.timestep_strategy = mkwargs.get("timestep_strategy", "uniform")
        self.mask_schedule = mkwargs.get("mask_schedule", "linear")
        self.damp = mkwargs.get("damp", 1e-3)
        self.agg_method = mkwargs.get("agg_method", "sum")
        self.alpha_min = mkwargs.get("alpha_min", 0.0)
        self.alpha_max = mkwargs.get("alpha_max", 1.0)
        self.score_dir = getattr(config, "score_dir", None)
        self.skip_viz = getattr(config, "skip_viz", False)

        self._collector: Optional[DiffusionKFACCollector] = None
        self._kfac_store: Dict[str, Dict[int, Dict[str, Optional[torch.Tensor]]]] = {}
        self.score_store: PruningScoreStore = PruningScoreStore()
        self._timestep_list: List[int] = []

    def prepare(self) -> None:
        """Prepare model parameters for gradient-based K-FAC collection and instantiate the collector."""
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)

        self._timestep_list = get_timestep_schedule(
            total_timesteps=self.total_timesteps,
            num_timesteps=self.num_timesteps,
            strategy=self.timestep_strategy,
        )
        prunable = _get_prunable_layers(
            self.model,
            self.config.layers_to_prune or [],
            self.config.layers_to_skip or [],
        )
        layer_names = [name for name, _ in prunable]

        self._collector = DiffusionKFACCollector(
            model=self.model,
            layer_names=layer_names,
            device=self.device,
            full_matrix=False,
        )
        logger.info(f"  [DreamPruner] Prepared collector for {len(layer_names)} layers across {len(self._timestep_list)} timesteps.")

    def collect(self, calibration_loader) -> None:
        """Collect K-FAC statistics across timesteps with Dream-aligned loss and protected BOS/EOS."""
        logger.info("  [DreamPruner] Collecting K-FAC statistics across timesteps ...")
        assert self._collector is not None, "Call prepare() before collect()."

        pbar = tqdm(calibration_loader, desc="[DreamPruner] Collecting K-FAC", unit="batch", dynamic_ncols=True)
        with self._collector.active():
            for batch in pbar:
                if isinstance(batch, (tuple, list)):
                    input_ids = batch[0]
                elif isinstance(batch, dict):
                    input_ids = batch["input_ids"]
                else:
                    input_ids = batch

                input_ids = input_ids.to(self.device)

                for t_val in self._timestep_list:
                    t_val = int(t_val)
                    noisy_ids, mask = mask_tokens(
                        input_ids=input_ids,
                        mask_token_id=self.mask_token_id,
                        t=t_val,
                        total_timesteps=self.total_timesteps,
                        mask_schedule=self.mask_schedule,
                        seed=self.config.seed,
                    )

                    # Dream invariant: BOS (pos 0) and EOS (pos -1) must never be masked
                    mask[:, 0] = False
                    mask[:, -1] = False
                    noisy_ids[:, 0] = input_ids[:, 0]
                    noisy_ids[:, -1] = input_ids[:, -1]

                    self._collector.set_timestep(t_val)

                    try:
                        loss = _dream_loss(
                            model=self.model,
                            masked_ids=noisy_ids,
                            original_ids=input_ids,
                            mask=mask,
                            device=self.device,
                        )
                        loss.backward()
                        self._collector.snapshot(t_val)
                        self.model.zero_grad(set_to_none=True)
                    except Exception as exc:
                        logger.warning(f"  [DreamPruner] Error at t={t_val}: {exc}. Skipping.")
                        self.model.zero_grad(set_to_none=True)
                        continue

        self._kfac_store = self._collector.get_all()
        n_layer_ts = sum(len(ts) for ts in self._kfac_store.values())
        logger.info(f"  [DreamPruner] K-FAC collection complete. (layer × timestep) entries: {n_layer_ts}")

    def compute_scores(self) -> Dict[str, torch.Tensor]:
        """Compute Kronecker-OBD scores per timestep and aggregate across timesteps."""
        logger.info("  [DreamPruner] Computing Kronecker-OBD scores from KFAC store ...")
        weights_by_name = {n: m.weight.detach() for n, m in self.model.named_modules() if isinstance(m, nn.Linear)}

        for layer_name, per_t in self._kfac_store.items():
            W = weights_by_name.get(layer_name)
            if W is None:
                continue
            is_col = _is_down_proj_layer(layer_name) or _is_attn_out_layer(layer_name)
            for t, stats in per_t.items():
                if is_col:
                    score = _kfac_obd_col_scores(W, stats)
                else:
                    score = _kfac_obd_row_scores(W, stats)
                self.score_store.add(layer_name, int(t), score.cpu())

        # Aggregate across timesteps
        logger.info(f"  [DreamPruner] Aggregating scores using strategy '{self.agg_method}' ...")
        if self.agg_method == "log_decay":
            self.score_store.aggregate(
                method="log_decay",
                total_timesteps=self.total_timesteps,
                alpha_min=self.alpha_min,
                alpha_max=self.alpha_max,
            )
        else:
            self.score_store.aggregate(method=self.agg_method, total_timesteps=self.total_timesteps)

        if self.score_dir:
            try:
                os.makedirs(self.score_dir, exist_ok=True)
                store_save_path = os.path.join(self.score_dir, "pruning_scores.pkl")
                self.score_store.save(store_save_path)
                logger.info(f"  [DreamPruner] Saved score store ({len(self.score_store._raw)} layers) to '{store_save_path}'.")
                if not self.skip_viz:
                    save_all(self.score_store, output_dir=self.score_dir)
            except Exception as e:
                logger.warning(f"Could not persist score store or visualisations: {e}")

        return self.score_store.all_aggregated()

    def apply_pruning(
        self,
        scores: Dict[str, torch.Tensor],
        sparsity: float,
        global_sparsity: Optional[float] = None,
        coupling_mode: str = "geometric",
        attn_coupling_mode: str = "head",
    ) -> Dict[str, float]:
        """Apply coupled or global structured pruning."""
        prunable_layers = _get_prunable_layers(
            self.model,
            self.config.layers_to_prune or [],
            self.config.layers_to_skip or [],
        )
        if global_sparsity is not None:
            logger.info(f"  [DreamPruner] Applying global threshold pruning (target: {global_sparsity * 100:.1f}%) ...")
            return _apply_global_sparsity_pruning(
                model=self.model,
                scores=scores,
                prunable_layers=prunable_layers,
                global_sparsity=global_sparsity,
                coupling_mode=coupling_mode,
                attn_coupling_mode=attn_coupling_mode,
            )
        else:
            logger.info(f"  [DreamPruner] Applying coupled structured pruning (target: {sparsity * 100:.1f}%) ...")
            return _apply_coupled_structured_pruning(
                model=self.model,
                scores=scores,
                prunable_layers=prunable_layers,
                target_sparsity=sparsity,
                coupling_mode=coupling_mode,
                attn_coupling_mode=attn_coupling_mode,
            )

    def cleanup(self) -> None:
        if self._collector is not None:
            self._collector._remove_hooks()


# ======================================================================== #
#  Evaluation Runner for Dream                                             #
# ======================================================================== #

def evaluate_dream_model(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    eval_datasets: List[str],
    eval_tasks: List[str],
    seq_len: int = 512,
    device: str = "cuda",
    mc_num: int = 128,
    mc_batch_size: int = 32,
    eval_limit: Optional[int] = 100,
) -> Dict[str, Any]:
    """Evaluate Dream model on continuous diffusion perplexity and downstream tasks."""
    results: Dict[str, Any] = {}

    # 1. Downstream tasks (arc_easy, arc_challenge, piqa, winogrande)
    if eval_tasks and _HAS_LM_EVAL:
        logger.info(f"Evaluating downstream tasks: {eval_tasks} (limit={eval_limit}) ...")
        try:
            lm = _wrap_dream_for_lm_eval(
                model=model,
                tokenizer=tokenizer,
                batch_size=mc_batch_size,
                mc_num=mc_num,
                device=device,
            )
            task_res = _lm_eval_lib.simple_evaluate(
                model=lm,
                tasks=eval_tasks,
                num_fewshot=0,
                limit=eval_limit,
                log_samples=False,
            )
            if task_res is not None:
                for task, res_dict in task_res.get("results", {}).items():
                    acc = res_dict.get("acc,none", res_dict.get("acc", float("nan")))
                    results[f"acc_{task}"] = acc
                    logger.info(f"    {task}: acc = {acc:.4f}")
        except Exception as exc:
            logger.warning(f"Downstream task evaluation failed: {exc}")

    # 2. Diffusion continuous ELBO perplexity
    for ds in eval_datasets:
        try:
            ppl = evaluate_perplexity_dream(
                model=model,
                tokenizer=tokenizer,
                dataset=ds,
                seq_len=seq_len,
                device=device,
                mc_num=min(mc_num, 32),
                mc_batch_size=min(mc_batch_size, 4),
            )
            results[f"perplexity_{ds}"] = ppl
        except Exception as exc:
            logger.warning(f"Perplexity evaluation on {ds} failed: {exc}")
            results[f"perplexity_{ds}"] = float("nan")

    return results


# ======================================================================== #
#  CLI Arguments                                                           #
# ======================================================================== #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Dedicated Kronecker-OBD structural pruning pipeline for Dream Diffusion LMs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model
    model_g = p.add_argument_group("Model")
    model_g.add_argument("--model", default="Dream-org/Dream-v0-Base-7B",
                         help="HuggingFace model ID or local checkpoint path.")
    model_g.add_argument("--output_dir", default="./dream_pruned",
                         help="Directory where pruned model and results are saved.")
    model_g.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    model_g.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    model_g.add_argument("--trust_remote_code", action="store_true", default=True)

    # Sparsity & Coupling
    sparse_g = p.add_argument_group("Sparsity")
    sparse_g.add_argument("--sparsity", type=float, default=0.3,
                          help="Per-layer target pruning ratio.")
    sparse_g.add_argument("--global_sparsity", type=float, default=None,
                          help="When set, prune bottom X%% globally across the entire model.")
    sparse_g.add_argument("--coupling_mode", default="geometric",
                          choices=["arithmetic", "geometric", "harmonic", "sum"],
                          help="MLP up_proj and down_proj coupling function.")
    sparse_g.add_argument("--attn_coupling_mode", default="head",
                          choices=["head", "channel", "none"],
                          help="Attention coupling mode. 'head' preserves GQA validity for Dream.")

    # Calibration & Diffusion Schedule
    cal_g = p.add_argument_group("Calibration data")
    cal_g.add_argument("--cal_dataset", default="c4", choices=["c4", "wikitext2"],
                       help="Dataset used to collect K-FAC statistics.")
    cal_g.add_argument("--cal_samples", type=int, default=128,
                       help="Number of calibration token sequences.")
    cal_g.add_argument("--cal_batch_size", type=int, default=4)
    cal_g.add_argument("--seq_len", type=int, default=512,
                       help="Sequence length for calibration sequences.")

    diff_g = p.add_argument_group("Diffusion schedule")
    diff_g.add_argument("--num_timesteps", type=int, default=32,
                        help="Number of denoising timesteps for K-FAC collection.")
    diff_g.add_argument("--timestep_strategy", default="uniform", choices=["uniform", "log", "quadratic"])
    diff_g.add_argument("--total_timesteps", type=int, default=1000)
    diff_g.add_argument("--mask_schedule", default="linear", choices=["linear", "cosine", "sqrt"])
    diff_g.add_argument("--mask_token_id", type=int, default=DREAM_MASK_TOKEN_ID_DEFAULT)
    diff_g.add_argument("--agg_method", default="log_decay",
                        help="Temporal score aggregation method (sum, mean, log_decay, inv_linear, etc.).")
    diff_g.add_argument("--alpha_min", type=float, default=0.0)
    diff_g.add_argument("--alpha_max", type=float, default=1.0)

    # K-FAC & Storage
    kfac_g = p.add_argument_group("K-FAC")
    kfac_g.add_argument("--damp", type=float, default=1e-3, help="Hessian damping coefficient.")
    kfac_g.add_argument("--kfac_store", default=None,
                        help="Path to pre-computed KFAC store (.pt) to bypass collection.")
    kfac_g.add_argument("--scores_pkl", default=None,
                        help="Path to pre-computed PruningScoreStore (.pkl) to bypass collection and scoring.")
    kfac_g.add_argument("--kfac_save_path", default=None,
                        help="Path to save collected K-FAC store. Defaults to <output_dir>/kfac_store.pt.")

    # Layer selection
    layer_g = p.add_argument_group("Layer selection")
    layer_g.add_argument("--layers_to_prune", nargs="*", default=[], help="Substring patterns of layers to prune.")
    layer_g.add_argument("--layers_to_skip", nargs="*", default=[], help="Substring patterns of layers to skip.")

    # Visualization
    viz_g = p.add_argument_group("Visualisation")
    viz_g.add_argument("--score_dir", default=None)
    viz_g.add_argument("--skip_viz", action="store_true")

    # Evaluation
    eval_g = p.add_argument_group("Evaluation")
    eval_g.add_argument("--eval_datasets", nargs="+", default=["wikitext2", "c4"])
    eval_g.add_argument("--eval_tasks", nargs="*", default=["arc_easy", "winogrande", "piqa", "arc_challenge"])
    eval_g.add_argument("--eval_seq_len", type=int, default=512)
    eval_g.add_argument("--eval_limit", type=lambda x: None if x.lower() == "none" else int(x), default=100)
    eval_g.add_argument("--mc_num", type=int, default=128)
    eval_g.add_argument("--lm_eval_steps", type=int, default=None, help="Alias for --mc_num.")
    eval_g.add_argument("--mc_batch_size", type=int, default=32)
    eval_g.add_argument("--skip_baseline_eval", action="store_true", default=False)

    # Misc
    misc_g = p.add_argument_group("Misc")
    misc_g.add_argument("--seed", type=int, default=42)
    misc_g.add_argument("--no_save", action="store_true", help="Do not save pruned checkpoint to disk.")
    misc_g.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    misc_g.add_argument("--log_file", default=None)

    return p.parse_args()


# ======================================================================== #
#  Main Execution                                                          #
# ======================================================================== #

def main() -> None:
    args = parse_args()
    if args.lm_eval_steps is not None:
        args.mc_num = args.lm_eval_steps
    setup_logging(level=args.log_level, log_file=args.log_file)
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    logger.info("=" * 65)
    logger.info("  DREAM DISCRETE DIFFUSION PRUNING PIPELINE")
    logger.info("=" * 65)
    logger.info(f"  Model              : {args.model}")
    logger.info(f"  Output Dir         : {args.output_dir}")
    logger.info(f"  Sparsity           : {args.global_sparsity if args.global_sparsity is not None else args.sparsity:.1%} ({'global' if args.global_sparsity else 'local'})")
    logger.info(f"  Attn Coupling      : {args.attn_coupling_mode} (GQA)")
    logger.info(f"  MLP Coupling       : {args.coupling_mode}")
    logger.info(f"  Device / Dtype     : {args.device} / {args.dtype}")
    logger.info("=" * 65)

    # 1. Load Model & Tokenizer
    logger.info("[1/7] Loading Dream model and tokenizer ...")
    model, tokenizer = load_dream_model_and_tokenizer(
        model_path=args.model,
        dtype=args.dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    model.tokenizer = tokenizer

    # 2. Baseline Evaluation
    baseline_results: Dict[str, Any] = {}
    if not args.skip_baseline_eval:
        logger.info("[2/7] Baseline evaluation (unpruned model) ...")
        baseline_results = evaluate_dream_model(
            model=model,
            tokenizer=tokenizer,
            eval_datasets=args.eval_datasets,
            eval_tasks=args.eval_tasks,
            seq_len=args.eval_seq_len,
            device=args.device,
            mc_num=args.mc_num,
            mc_batch_size=args.mc_batch_size,
            eval_limit=args.eval_limit,
        )
        baseline_results["sparsity"] = 0.0

    # 3. Build Config & Pruner
    config = PruningConfig(
        model_name_or_path=args.model,
        device=args.device,
        dtype=args.dtype,
        seed=args.seed,
        sparsity=SparsityConfig(
            target_sparsity=args.global_sparsity if args.global_sparsity is not None else args.sparsity,
            sparsity_type=SparsityType.STRUCTURED,
            scope=SparsityScope.GLOBAL if args.global_sparsity is not None else SparsityScope.LOCAL,
        ),
        calibration=CalibrationConfig(
            dataset=args.cal_dataset,
            num_samples=args.cal_samples,
            seq_len=args.seq_len,
            batch_size=args.cal_batch_size,
            seed=args.seed,
        ),
        eval=EvalConfig(
            datasets=args.eval_datasets,
            tasks=args.eval_tasks,
            seq_len=args.eval_seq_len,
            limit=args.eval_limit,
        ),
        layers_to_prune=args.layers_to_prune,
        layers_to_skip=args.layers_to_skip,
        method_kwargs={
            "damp": args.damp,
            "total_timesteps": args.total_timesteps,
            "num_timesteps": args.num_timesteps,
            "timestep_strategy": args.timestep_strategy,
            "mask_schedule": args.mask_schedule,
            "agg_method": args.agg_method,
            "alpha_min": args.alpha_min,
            "alpha_max": args.alpha_max,
        },
    )

    pruner = DreamKFACOBDPruner(model=model, config=config)
    pruner.score_dir = args.score_dir or os.path.join(args.output_dir, "scores")
    pruner.skip_viz = args.skip_viz

    # 4. Acquire K-FAC Statistics & Compute Scores
    scores: Optional[Dict[str, torch.Tensor]] = None

    if args.scores_pkl and os.path.isfile(args.scores_pkl):
        logger.info(f"[3/7] Loading pre-computed scores from {args.scores_pkl} ...")
        import pickle
        with open(args.scores_pkl, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, PruningScoreStore):
            pruner.score_store = data
        elif isinstance(data, dict) and "raw" in data:
            for l_n, per_t in data["raw"].items():
                for t_val, s_t in per_t.items():
                    pruner.score_store.add(l_n, int(t_val), s_t.cpu())
            pruner.score_store.aggregate(method=args.agg_method, total_timesteps=args.total_timesteps)

        prunable = _get_prunable_layers(
            model,
            args.layers_to_prune or [],
            args.layers_to_skip or [],
        )
        expected_layer_names = {n for n, _ in prunable}
        missing_layers = expected_layer_names - set(pruner.score_store._raw.keys())
        if missing_layers and args.kfac_store and os.path.isfile(args.kfac_store):
            logger.warning(
                f"[3/7] scores_pkl is missing {len(missing_layers)} layers "
                f"(loaded {len(pruner.score_store._raw)} / {len(expected_layer_names)} prunable layers). "
                f"Computing missing scores from KFAC store '{args.kfac_store}' ..."
            )
            kfac_data = torch.load(args.kfac_store, map_location="cpu")
            weights_by_name = {n: m.weight.detach() for n, m in model.named_modules() if isinstance(m, nn.Linear)}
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
                    pruner.score_store.add(layer_name, int(t), score.cpu())
            pruner.score_store.aggregate(method=args.agg_method, total_timesteps=args.total_timesteps)
            logger.info(f"[3/7] Score store now populated with {len(pruner.score_store._raw)} layers.")

        scores = pruner.score_store.all_aggregated()

    elif args.kfac_store and os.path.isfile(args.kfac_store):
        logger.info(f"[3/7] Loading KFAC store from {args.kfac_store} ...")
        pruner._kfac_store = torch.load(args.kfac_store, map_location="cpu")
        scores = pruner.compute_scores()

    else:
        logger.info("[3/7] Preparing pruner and calibration loader for KFAC collection ...")
        pruner.prepare()
        cal_loader = get_diffusion_calibration_loader(
            dataset_name=args.cal_dataset,
            num_samples=args.cal_samples,
            seq_len=args.seq_len,
            batch_size=args.cal_batch_size,
            seed=args.seed,
            tokenizer=tokenizer,
        )
        logger.info("[4/7] Collecting K-FAC statistics across timesteps ...")
        pruner.collect(cal_loader)

        # Save KFAC store
        save_kfac_path = args.kfac_save_path or os.path.join(args.output_dir, "kfac_store.pt")
        logger.info(f"Saving K-FAC store to '{save_kfac_path}' ...")
        torch.save(pruner._kfac_store, save_kfac_path)

        scores = pruner.compute_scores()

    # 5. Apply Structural Pruning
    logger.info("[5/7] Applying Dream structural pruning ...")
    resolved_sparsities = pruner.apply_pruning(
        scores=scores,
        sparsity=args.sparsity,
        global_sparsity=args.global_sparsity,
        coupling_mode=args.coupling_mode,
        attn_coupling_mode=args.attn_coupling_mode,
    )
    actual_sparsity = _measure_sparsity(model)
    logger.info(f"Pruning applied. Actual global sparsity: {actual_sparsity * 100:.2f}% across {len(resolved_sparsities)} layers.")
    pruner.cleanup()

    # 6. Post-Prune Evaluation
    logger.info("[6/7] Post-pruning evaluation ...")
    pruned_results = evaluate_dream_model(
        model=model,
        tokenizer=tokenizer,
        eval_datasets=args.eval_datasets,
        eval_tasks=args.eval_tasks,
        seq_len=args.eval_seq_len,
        device=args.device,
        mc_num=args.mc_num,
        mc_batch_size=args.mc_batch_size,
        eval_limit=args.eval_limit,
    )
    pruned_results["actual_sparsity"] = actual_sparsity
    pruned_results["layer_sparsities"] = resolved_sparsities

    # 7. Save Checkpoint & Results
    logger.info("[7/7] Saving results and checkpoint ...")
    if not args.no_save:
        logger.info(f"Saving pruned model to '{args.output_dir}' ...")
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)

    results_file = os.path.join(args.output_dir, "results.json")
    with open(results_file, "w") as f:
        json.dump({"baseline": baseline_results, "pruned": pruned_results}, f, indent=2)
    logger.info(f"Summary JSON saved to {results_file}")

    # Print summary
    logger.info("=" * 65)
    logger.info("  PRUNING SUMMARY")
    logger.info("=" * 65)
    for ds in args.eval_datasets:
        b_ppl = baseline_results.get(f"perplexity_{ds}", float("nan"))
        p_ppl = pruned_results.get(f"perplexity_{ds}", float("nan"))
        logger.info(f"  PPL {ds:<12}: baseline = {b_ppl:>8.2f}  -->  pruned = {p_ppl:>8.2f}")
    for task in args.eval_tasks:
        b_acc = baseline_results.get(f"acc_{task}", float("nan"))
        p_acc = pruned_results.get(f"acc_{task}", float("nan"))
        logger.info(f"  ACC {task:<12}: baseline = {b_acc:>8.4f}  -->  pruned = {p_acc:>8.4f}")
    logger.info(f"  Global Sparsity : {actual_sparsity * 100:.2f}%")
    logger.info("=" * 65)
    logger.info("Done.")


if __name__ == "__main__":
    main()
