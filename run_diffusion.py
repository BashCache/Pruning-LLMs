# run_diffusion.py

"""
Entry point for the Kronecker-OBD structural pruning pipeline
targeting discrete diffusion language models (LLaDA and compatible).

Example
-------
# Minimal run
python run_diffusion.py \
    --model  GSAI-ML/LLaDA-8B-Instruct \
    --output_dir ./llada_pruned

# Full control
python run_diffusion.py \
    --model              GSAI-ML/LLaDA-8B-Instruct \
    --output_dir         ./llada_pruned \
    --sparsity           0.3 \
    --sparsity_type      structured \
    --cal_dataset        c4 \
    --cal_samples        128 \
    --cal_batch_size     4 \
    --seq_len            128 \
    --num_timesteps      32 \
    --timestep_strategy  uniform \
    --total_timesteps    1000 \
    --mask_schedule      linear \
    --agg_method         log_decay \
    --alpha_min          0.0 \
    --alpha_max          1.0 \
    --damp               1e-3 \
    --score_dir          ./llada_scores \
    --eval_datasets      wikitext2 c4 \
    --seed               42 \
    --log_level          INFO
"""

import argparse
import logging
import os
import random
import sys
from typing import List, Optional

import numpy as np
import torch

# ── make sure project root is on sys.path ─────────────────────────────── #
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ── project imports ────────────────────────────────────────────────────── #
from config.base_config import (
    CalibrationConfig,
    EvalConfig,
    PruningConfig,
    SparsityConfig,
    SparsityScope,
    SparsityType,
)
from core.registry import registry
from data.diffusion_calibration import get_diffusion_calibration_loader
from data.evaluation import Evaluator
from export.serializer import Serializer
from metrics.efficiency import EfficiencyMetrics
from metrics.sparsity import SparsityMetrics
from strategies import get_strategy
from utils.logging_utils import setup_logging
from utils.model_utils import load_llada_model_and_tokenizer

# Register all methods (including kfac_obd_diffusion)
import methods  # noqa: F401

logger = logging.getLogger(__name__)



# ======================================================================== #
#  CLI                                                                       #
# ======================================================================== #

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Kronecker-OBD structural pruning for discrete diffusion "
            "language models (LLaDA)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Model ─────────────────────────────────────────────────────────── #
    model_g = p.add_argument_group("Model")
    model_g.add_argument(
        "--model",
        required=True,
        metavar="PATH_OR_HF_ID",
        help="HuggingFace model id or local path to the LLaDA checkpoint.",
    )
    model_g.add_argument(
        "--method",
        default="kfac_obd_diffusion",
        choices=["kfac_obd_diffusion", "kfac_obd_trajectory", "kfac_obs_diffusion", "kfac_obd_iterative"],
        help=(
            "Pruning method to use. "
            "'kfac_obd_diffusion' = independent noise sampling (teacher forcing); "
            "'kfac_obd_trajectory' = inference-trajectory-following collection; "
            "'kfac_obs_diffusion' = full Kronecker-factored OBS with weight reconstruction; "
            "'kfac_obd_iterative' = multi-round iterative K-FAC OBD pruning."
        ),
    )
    model_g.add_argument(
        "--output_dir",
        default="./diffusion_pruned",
        help="Directory where pruned model and results are saved.",
    )
    model_g.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to run pruning on.",
    )
    model_g.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="Model dtype.  bfloat16 is recommended for LLaDA.",
    )
    model_g.add_argument(
        "--trust_remote_code",
        action="store_true",
        default=True,
        help="Pass trust_remote_code=True to from_pretrained().",
    )

    # ── Sparsity ──────────────────────────────────────────────────────── #
    sparse_g = p.add_argument_group("Sparsity")
    sparse_g.add_argument(
        "--sparsity",
        type=float,
        default=0.3,
        metavar="RATIO",
        help="Target pruning ratio, e.g. 0.3 = remove 30 %% of rows.",
    )
    sparse_g.add_argument(
        "--sparsity_type",
        default="structured",
        choices=["structured", "unstructured", "semi_structured"],
        help=(
            "Pruning granularity.  'structured' is recommended for "
            "diffusion models (removes entire rows / neurons)."
        ),
    )
    sparse_g.add_argument(
        "--sparsity_scope",
        default="global",
        choices=["global", "layerwise", "local", "layerwise_custom"],
        help=(
            "'global': rank MLP channels (and attention heads/channels) of all "
            "blocks jointly, so per-block sparsity varies while the overall "
            "target is met.  'layerwise' (= 'local'): prune every block to the "
            "target.  'layerwise_custom': per-layer targets from the config map."
        ),
    )
    sparse_g.add_argument(
        "--max_layer_sparsity",
        type=float,
        default=None,
        metavar="RATIO",
        help=(
            "With --sparsity_scope global: cap on the fraction of units removed "
            "from any single block (default: no cap; each block keeps >= 1 unit)."
        ),
    )
    sparse_g.add_argument(
        "--structured_dim",
        type=int,
        default=0,
        choices=[0, 1, -1],
        help=(
            "Dimension to prune: 0 = rows (output neurons), "
            "1 = columns (input neurons), -1 = both (joint 2D structured)."
        ),
    )
    sparse_g.add_argument(
        "--coupling_mode",
        default=None,
        choices=["geometric", "sum", "harmonic", "mean"],
        help="MLP up/down channel score coupling (pruner default: geometric).",
    )
    sparse_g.add_argument(
        "--attn_coupling_mode",
        default=None,
        choices=["head", "channel", "none"],
        help="Attention Q/K/V/O coupling granularity (pruner default: head).",
    )
    sparse_g.add_argument(
        "--num_rounds",
        type=int,
        default=1,
        help="Number of iterative pruning rounds (default: 1 for single-shot, >1 for iterative).",
    )
    sparse_g.add_argument(
        "--n",
        type=int,
        default=2,
        help="N for N:M semi-structured sparsity.",
    )
    sparse_g.add_argument(
        "--m",
        type=int,
        default=4,
        help="M for N:M semi-structured sparsity.",
    )

    # ── Calibration data ──────────────────────────────────────────────── #
    cal_g = p.add_argument_group("Calibration data")
    cal_g.add_argument(
        "--cal_dataset",
        default="c4",
        choices=["c4", "wikitext2"],
        help="Text corpus used to collect K-FAC statistics.",
    )
    cal_g.add_argument(
        "--cal_samples",
        type=int,
        default=128,
        metavar="N",
        help="Number of token sequences used for calibration.",
    )
    cal_g.add_argument(
        "--cal_batch_size",
        type=int,
        default=4,
        metavar="B",
    )
    cal_g.add_argument(
        "--seq_len",
        type=int,
        default=128,
        metavar="L",
        help="Token sequence length for calibration sequences.",
    )

    # ── Diffusion / noise schedule ────────────────────────────────────── #
    diff_g = p.add_argument_group("Diffusion schedule")
    diff_g.add_argument(
        "--num_timesteps",
        type=int,
        default=32,
        metavar="T_CAL",
        help=(
            "Number of denoising timesteps at which K-FAC statistics "
            "are collected (e.g. 32 | 64 | 128)."
        ),
    )
    diff_g.add_argument(
        "--timestep_strategy",
        default="uniform",
        choices=["uniform", "log", "quadratic"],
        help="How to space the calibration timesteps across [1, T].",
    )
    diff_g.add_argument(
        "--total_timesteps",
        type=int,
        default=1000,
        metavar="T",
        help="Total number of timesteps T in the diffusion process.",
    )
    diff_g.add_argument(
        "--mask_schedule",
        default="linear",
        choices=["linear", "cosine", "sqrt"],
        help=(
            "Masking ratio schedule r(t).  "
            "'linear' (r=t/T) is the LLaDA default."
        ),
    )
    diff_g.add_argument(
        "--mask_token_id",
        type=int,
        default=None,
        metavar="ID",
        help=(
            "Explicit [MASK] token id.  "
            "If not set, resolved automatically from the tokenizer."
        ),
    )
    diff_g.add_argument(
        "--agg_method",
        default="sum",
        type=str,
        help=(
            "Score aggregation method across timesteps, e.g.: "
            "'sum', 'mean', 'inv_linear', 'inv_quadratic', 'exp_decay', "
            "'cosine_decay', 'log_decay', 'snr', or hybrid '*_mean_plus_std'."
        ),
    )
    diff_g.add_argument(
        "--alpha_min",
        type=float,
        default=0.0,
        metavar="ALPHA_MIN",
        help="Minimum weight for log_decay score aggregation (at t=T).",
    )
    diff_g.add_argument(
        "--alpha_max",
        type=float,
        default=1.0,
        metavar="ALPHA_MAX",
        help="Maximum weight for log_decay score aggregation (at t=1).",
    )
    diff_g.add_argument(
        "--mv_lambda",
        type=float,
        default=0.5,
        help="Lambda scaling factor for mean_plus_std / mean_minus_std hybrid aggregation.",
    )
    diff_g.add_argument(
        "--no_reconstruct",
        action="store_true",
        help="For KFAC-OBS: disable weight reconstruction update Delta W.",
    )

    # ── K-FAC ─────────────────────────────────────────────────────────── #
    kfac_g = p.add_argument_group("K-FAC")
    kfac_g.add_argument(
        "--damp",
        type=float,
        default=1e-3,
        metavar="λ",
        help="Damping coefficient for Hessian inversion.",
    )
    kfac_g.add_argument(
        "--full_matrix",
        action="store_true",
        default=False,
        help=(
            "Also accumulate full K-FAC matrices A (d_in×d_in) and G (d_out×d_out) "
            "aggregated across all calibration timesteps. Required for true "
            "EigenDamage pruning in compare_2.py (--full_kfac_store). "
            "WARNING: adds ~24 GB disk usage for LLaDA-8B."
        ),
    )
    kfac_g.add_argument(
        "--kfac_save_path",
        default=None,
        metavar="PATH",
        help=(
            "Path to save the per-timestep diagonal KFAC store (.pt). "
            "Defaults to <output_dir>/kfac_store_diag.pt."
        ),
    )
    kfac_g.add_argument(
        "--full_kfac_save_path",
        default=None,
        metavar="PATH",
        help=(
            "Path to save the full-matrix KFAC store (.pt) when --full_matrix is set. "
            "Defaults to <output_dir>/kfac_store_full_matrices.pt."
        ),
    )

    # ── Layer selection ───────────────────────────────────────────────── #
    layer_g = p.add_argument_group("Layer selection")
    layer_g.add_argument(
        "--layers_to_prune",
        nargs="*",
        default=[],
        metavar="NAME",
        help=(
            "Substring patterns of layer names to prune.  "
            "Empty = prune all Linear layers."
        ),
    )
    layer_g.add_argument(
        "--layers_to_skip",
        nargs="*",
        default=[],
        metavar="NAME",
        help="Substring patterns of layer names to SKIP (never prune).",
    )

    # ── Score storage and visualisation ──────────────────────────────── #
    viz_g = p.add_argument_group("Scores and visualisation")
    viz_g.add_argument(
        "--score_dir",
        default=None,
        metavar="DIR",
        help=(
            "If provided, OBD scores are saved here together with "
            "all visualisation plots.  "
            "Defaults to <output_dir>/scores."
        ),
    )
    viz_g.add_argument(
        "--skip_viz",
        action="store_true",
        help="Skip all visualisation (useful for headless / CI runs).",
    )

    # ── Evaluation ────────────────────────────────────────────────────── #
    eval_g = p.add_argument_group("Evaluation")
    eval_g.add_argument(
        "--eval_datasets",
        nargs="+",
        default=["wikitext2", "c4"],
        metavar="DS",
        help="Datasets on which perplexity is measured.",
    )
    eval_g.add_argument(
        "--eval_tasks",
        nargs="*",
        default=[],
        metavar="TASK",
        help=(
            "lm-evaluation-harness task names for downstream accuracy.  "
            "Leave empty to skip."
        ),
    )
    eval_g.add_argument(
        "--eval_seq_len",
        type=int,
        default=128,
        metavar="L",
        help="Sequence length used during perplexity evaluation.",
    )
    eval_g.add_argument(
        "--eval_batch_size",
        type=int,
        default=4,
    )
    eval_g.add_argument(
        "--eval_task_mc_num",
        type=int,
        default=128,
        metavar="N",
        help=(
            "Monte Carlo masking samples per lm-eval request for diffusion "
            "models (LLaDA protocol: 128).  Task-eval cost scales linearly."
        ),
    )
    eval_g.add_argument(
        "--eval_limit",
        type=int,
        default=None,
        metavar="N",
        help="Evaluate only the first N examples of each lm-eval task (for quick checks).",
    )
    eval_g.add_argument(
        "--eval_task_mc_batch_size",
        type=int,
        default=8,
        metavar="B",
        help="MC samples per forward pass during task evaluation.",
    )

    # ── Misc ──────────────────────────────────────────────────────────── #
    misc_g = p.add_argument_group("Misc")
    misc_g.add_argument("--seed",      type=int,  default=42)
    misc_g.add_argument("--no_save",   action="store_true",
                        help="Do not save the pruned model to disk.")
    misc_g.add_argument("--log_level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    misc_g.add_argument("--log_file",  default=None,
                        metavar="PATH",
                        help="Optional path to write logs to a file.")

    return p


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


# ======================================================================== #
#  Config builder                                                            #
# ======================================================================== #

def build_config(args: argparse.Namespace) -> PruningConfig:
    """
    Translate CLI arguments into a PruningConfig that the unified
    PruningPipeline understands.
    """
    # ── score_dir default ─────────────────────────────────────────────── #
    score_dir: Optional[str] = args.score_dir
    if score_dir is None and not args.skip_viz:
        score_dir = os.path.join(args.output_dir, "scores")

    # ── method_kwargs (everything LLaDA-specific) ─────────────────────── #

    # Resolve default save paths relative to output_dir
    kfac_save_path      = args.kfac_save_path
    full_kfac_save_path = args.full_kfac_save_path
    if kfac_save_path is None:
        kfac_save_path = os.path.join(args.output_dir, "kfac_store_diag.pt")
    if full_kfac_save_path is None:
        full_kfac_save_path = os.path.join(args.output_dir, "kfac_store_full_matrices.pt")

    method_kwargs = {
        # K-FAC
        "damp"                : args.damp,
        "full_matrix"         : args.full_matrix,
        "kfac_save_path"      : kfac_save_path,
        "full_kfac_save_path" : full_kfac_save_path,
        # Timestep schedule
        "num_timesteps"    : args.num_timesteps,
        "timestep_strategy": args.timestep_strategy,
        "total_timesteps"  : args.total_timesteps,
        "mask_schedule"    : args.mask_schedule,
        # Timestep score aggregation
        "agg_method"       : args.agg_method,
        "strategy"         : args.agg_method,
        "num_rounds"       : args.num_rounds,
        "alpha_min"        : args.alpha_min,
        "alpha_max"        : args.alpha_max,
        "mv_lambda"        : args.mv_lambda,
        "reconstruct"      : not args.no_reconstruct,
        # Structured coupling (None -> pruner default)
        "coupling_mode"     : args.coupling_mode,
        "attn_coupling_mode": args.attn_coupling_mode,
        "max_layer_sparsity": args.max_layer_sparsity,
        # Calibration text data
        "cal_dataset"      : args.cal_dataset,
        "cal_samples"      : args.cal_samples,
        "cal_batch_size"   : args.cal_batch_size,
        "seq_len"          : args.seq_len,
        # Score storage + visualisation
        "score_dir"        : score_dir,
    }

    # Optional explicit mask token id
    if args.mask_token_id is not None:
        method_kwargs["mask_token_id"] = args.mask_token_id

    method_name = "kfac_obd_iterative" if args.num_rounds > 1 else args.method
    return PruningConfig(
        # ── core ──────────────────────────────────────────────────────── #
        method             = method_name,
        model_name_or_path = args.model,
        device             = args.device,
        dtype              = args.dtype,
        seed               = args.seed,
        output_dir         = args.output_dir,
        save_model         = not args.no_save,

        # ── calibration (base pipeline fields) ────────────────────────── #
        calibration = CalibrationConfig(
            dataset     = args.cal_dataset,
            num_samples = args.cal_samples,
            seq_len     = args.seq_len,
            batch_size  = args.cal_batch_size,
            seed        = args.seed,
        ),

        # ── sparsity ──────────────────────────────────────────────────── #
        sparsity = SparsityConfig(
            sparsity_type    = SparsityType(args.sparsity_type),
            scope            = SparsityScope(
                "local" if args.sparsity_scope == "layerwise" else args.sparsity_scope
            ),
            target_sparsity  = args.sparsity,
            structured_dim   = args.structured_dim,
            n                = args.n,
            m                = args.m,
        ),

        # ── evaluation ────────────────────────────────────────────────── #
        eval = EvalConfig(
            datasets   = args.eval_datasets,
            tasks      = args.eval_tasks,
            seq_len    = args.eval_seq_len,
            batch_size = args.eval_batch_size,
            limit              = args.eval_limit,
            task_mc_num        = args.eval_task_mc_num,
            task_mc_batch_size = args.eval_task_mc_batch_size,
        ),

        # ── layer selection ───────────────────────────────────────────── #
        layers_to_prune = args.layers_to_prune,
        layers_to_skip  = args.layers_to_skip,

        # ── method-specific ───────────────────────────────────────────── #
        method_kwargs = method_kwargs,
    )


# ======================================================================== #
#  Model + tokenizer loading (LLaDA-specific)                               #
# ======================================================================== #

def load_llada(args: argparse.Namespace):
    """
    Load the LLaDA model and tokenizer using utils.model_utils.load_llada_model_and_tokenizer.
    Attaches model.tokenizer so that KFACOBDDiffusionPruner.prepare() can resolve it automatically.
    """
    model, tokenizer = load_llada_model_and_tokenizer(
        model_path_or_config=args.model,
        dtype=args.dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    model.tokenizer = tokenizer
    return model, tokenizer



# ======================================================================== #
#  Diffusion-aware calibration loader                                        #
# ======================================================================== #

def build_calibration_loader(args: argparse.Namespace, tokenizer):
    """
    Build a DataLoader of clean token sequences.
    Masking is applied per-timestep inside the pruner, not here.
    """
    return get_diffusion_calibration_loader(
        dataset_name = args.cal_dataset,
        num_samples  = args.cal_samples,
        seq_len      = args.seq_len,
        batch_size   = args.cal_batch_size,
        seed         = args.seed,
        tokenizer    = tokenizer,
    )


# ======================================================================== #
#  Seed                                                                      #
# ======================================================================== #

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.debug(f"Global seed set to {seed}.")


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    _print_banner(args)

    # ── 1. Load model + tokenizer ─────────────────────────────────────── #
    logger.info("=" * 60)
    logger.info("[1/8] Loading model and tokenizer ...")
    model, tokenizer = load_llada(args)

    # ── 2. Build config ───────────────────────────────────────────────── #
    config = build_config(args)

    # ── 3. Baseline evaluation ────────────────────────────────────────── #
    logger.info("[2/8] Baseline evaluation ...")
    evaluator        = Evaluator(model, tokenizer, config)
    baseline_results = {}   # initialized; uncomment below to run baseline eval
    # baseline_results = evaluator.evaluate_all()
    # baseline_results["efficiency"] = EfficiencyMetrics.measure(
    #     model, device=args.device
    # )
    # _log_results("BASELINE", baseline_results)

    # ── 4. Build calibration loader ───────────────────────────────────── #
    logger.info("[3/8] Building calibration data loader ...")
    cal_loader = build_calibration_loader(args, tokenizer)

    # ── 5. Instantiate pruner ─────────────────────────────────────────── #
    method_name = config.method
    logger.info(f"[4/8] Instantiating K-FAC pruner with method {method_name} ...")
    pruner_cls = registry.get(method_name)
    pruner     = pruner_cls(model, config)

    # ── 6-9. Pruning lifecycle ────────────────────────────────────────── #
    if method_name == "kfac_obd_iterative" or hasattr(pruner, "run_iterative_pruning"):
        logger.info(f"[5/8] Running multi-round iterative K-FAC OBD pruning ({args.num_rounds} rounds) ...")
        pruner.run_iterative_pruning(cal_loader)
        pruner.cleanup()
    else:
        logger.info("[5/8] Preparing pruner ...")
        pruner.prepare()

        logger.info("[6/8] Collecting K-FAC statistics across timesteps ...")
        pruner.collect(cal_loader)

        logger.info("[7/8] Computing OBD scores and generating visualisations ...")
        scores = pruner.compute_scores()

        logger.info("[8/8] Applying structural pruning ...")
        strategy = get_strategy(config)
        pruner.apply_pruning(scores, strategy)
        pruner.post_process()
        pruner.cleanup()

    # ── 10. Post-prune evaluation ─────────────────────────────────────── #
    logger.info("Post-pruning evaluation ...")
    pruned_results = evaluator.evaluate_all()
    pruned_results["efficiency"] = EfficiencyMetrics.measure(
        model, device=args.device
    )
    pruned_results["sparsity"] = SparsityMetrics.measure(model)
    _log_results("PRUNED", pruned_results)

    # ── 11. Delta report ──────────────────────────────────────────────── #
    # _report_delta(baseline_results, pruned_results)

    # ── 12. Save ──────────────────────────────────────────────────────── #
    if not args.no_save:
        logger.info(f"Saving pruned model to '{args.output_dir}' ...")
        os.makedirs(args.output_dir, exist_ok=True)
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)

    Serializer.save_results(
        {"baseline": baseline_results, "pruned": pruned_results},
        args.output_dir,
    )

    logger.info("Done.")



# ======================================================================== #
#  Helpers                                                                   #
# ======================================================================== #

def _print_banner(args: argparse.Namespace) -> None:
    lines = [
        "",
        "=" * 65,
        "  LLaDA Discrete Diffusion Pruning  –  Kronecker-OBD",
        "=" * 65,
        f"  Model              : {args.model}",
        f"  Output             : {args.output_dir}",
        f"  Sparsity           : {args.sparsity:.0%}  ({args.sparsity_type}, scope={args.sparsity_scope})",
        f"  Calibration data   : {args.cal_dataset}  "
        f"(n={args.cal_samples}, seq={args.seq_len})",
        f"  Timesteps          : {args.num_timesteps}  "
        f"({args.timestep_strategy})  T={args.total_timesteps}",
        f"  Mask schedule      : {args.mask_schedule}",
        f"  Score aggregation  : {args.agg_method}"
        + (f" (alpha_min={args.alpha_min}, alpha_max={args.alpha_max})" if args.agg_method == "log_decay" else ""),
        f"  Damp               : {args.damp}",
        f"  Score dir          : {args.score_dir or args.output_dir + '/scores'}",
        f"  Device / dtype     : {args.device} / {args.dtype}",
        f"  Seed               : {args.seed}",
        "=" * 65,
        "",
    ]
    for line in lines:
        logger.info(line)


def _log_results(tag: str, results: dict) -> None:
    logger.info(f"  [{tag}]")
    for k, v in results.items():
        if isinstance(v, float):
            logger.info(f"    {k:<40s}: {v:.4f}")
        elif isinstance(v, int):
            logger.info(f"    {k:<40s}: {v}")
        elif isinstance(v, dict):
            pass    # nested dicts (efficiency sub-metrics) – skip verbose


def _report_delta(baseline: dict, pruned: dict) -> None:
    logger.info("")
    logger.info("=" * 65)
    logger.info("  DELTA REPORT")
    logger.info("=" * 65)
    for key in baseline:
        b = baseline.get(key)
        p = pruned.get(key)
        if isinstance(b, (int, float)) and isinstance(p, (int, float)):
            delta = p - b
            pct   = (delta / b * 100) if b != 0 else float("nan")
            logger.info(
                f"  {key:<40s}: "
                f"{b:>10.4f}  ->  {p:>10.4f}  "
                f"(Δ {delta:+.4f}, {pct:+.1f} %)"
            )
    global_sp = pruned.get("sparsity", {}).get("global", float("nan"))
    logger.info(f"  {'Global sparsity':<40s}: {global_sp:.2%}")
    logger.info("=" * 65)


# ======================================================================== #
#  Entry point                                                               #
# ======================================================================== #

def main() -> None:
    args = parse_args()
    setup_logging(level=args.log_level, log_file=args.log_file)
    run(args)


if __name__ == "__main__":
    main()