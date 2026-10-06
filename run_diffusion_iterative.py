# run_diffusion_iterative.py

"""
Iterative Kronecker-OBD pruning for discrete diffusion language models
(LLaDA and compatible), built on top of run_diffusion.py.

Instead of pruning to the final sparsity in one shot, the model is pruned
over K stages with increasing cumulative targets s_1 < s_2 < ... < s_K = s.
At every stage the K-FAC factors are re-collected on the *currently pruned*
model and the OBD scores are recomputed, so later decisions see the
curvature of the network that actually remains.

Each stage runs the normal KFACOBDDiffusionPruner lifecycle
(prepare -> collect -> compute_scores -> apply_pruning).  apply_pruning
selects a cumulative fraction of rows/heads per layer; channels pruned in
earlier stages have zero weights and therefore ~zero OBD score, so they
are naturally re-selected.  In addition, the keep-masks from all previous
stages are re-applied after every stage, so sparsity is guaranteed to be
monotonic even for methods that update weights (e.g. kfac_obs_diffusion
reconstruction).

All CLI flags of run_diffusion.py are accepted.  --sparsity is the FINAL
target; --num_rounds is ignored (each stage is a single round).

Example
-------
# 4 stages to 50 % with geometric spacing (equal fraction of the remaining
# channels removed each stage)
python run_diffusion_iterative.py \
    --model          GSAI-ML/LLaDA-8B-Instruct \
    --output_dir     ./llada_iterative_50 \
    --sparsity       0.5 \
    --num_stages     4 \
    --schedule       geometric \
    --num_timesteps  16 \
    --cal_samples    64

# Explicit cumulative schedule
python run_diffusion_iterative.py \
    --model             GSAI-ML/LLaDA-8B-Instruct \
    --output_dir        ./llada_iterative_custom \
    --sparsity_schedule 0.2 0.35 0.5
"""

import argparse
import copy
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.registry import registry
from data.evaluation import Evaluator
from export.serializer import Serializer
from strategies import get_strategy
from metrics.sparsity import SparsityMetrics
from utils.logging_utils import setup_logging
from utils.pruning_report import build_report, format_report

# Reuse the single-shot pipeline's CLI, config builder and loaders so the
# two entry points cannot drift apart.  Importing run_diffusion also
# registers all methods.
from run_diffusion import (
    _log_results,
    build_calibration_loader,
    build_config,
    build_parser,
    load_llada,
    set_seed,
)

logger = logging.getLogger(__name__)


# ======================================================================== #
#  CLI                                                                       #
# ======================================================================== #

def parse_args() -> argparse.Namespace:
    p = build_parser()
    p.description = (
        "Iterative Kronecker-OBD structural pruning for discrete diffusion "
        "language models (LLaDA).  --sparsity is the final target."
    )

    iter_g = p.add_argument_group("Iterative schedule")
    iter_g.add_argument(
        "--num_stages",
        type=int,
        default=4,
        metavar="K",
        help="Number of prune/re-calibrate stages.",
    )
    iter_g.add_argument(
        "--schedule",
        default="geometric",
        choices=["linear", "geometric", "cubic"],
        help=(
            "Spacing of cumulative targets s_k (k = 1..K, s_K = --sparsity).  "
            "'linear': s_k = s*k/K.  "
            "'geometric': s_k = 1-(1-s)^(k/K), i.e. the same fraction of the "
            "remaining channels is removed each stage.  "
            "'cubic': s_k = s*(1-(1-k/K)^3) (Zhu & Gupta 2017), large steps "
            "early, small steps late."
        ),
    )
    iter_g.add_argument(
        "--sparsity_schedule",
        nargs="+",
        type=float,
        default=None,
        metavar="SP",
        help=(
            "Explicit cumulative targets, e.g. 0.2 0.35 0.5.  Overrides "
            "--sparsity / --num_stages / --schedule."
        ),
    )
    iter_g.add_argument(
        "--resample_calibration",
        action="store_true",
        help=(
            "Draw a fresh calibration set each stage (seed + stage).  "
            "Default: reuse the same calibration sequences at every stage."
        ),
    )
    iter_g.add_argument(
        "--no_enforce_masks",
        action="store_true",
        help=(
            "Do not re-apply previous-stage keep-masks after each stage.  "
            "Only useful for debugging whether a method revives pruned weights."
        ),
    )
    iter_g.add_argument(
        "--eval_every_stage",
        action="store_true",
        help="Run perplexity evaluation after every stage (default: final only).",
    )
    iter_g.add_argument(
        "--eval_tasks_every_stage",
        action="store_true",
        help=(
            "With --eval_every_stage, also run --eval_tasks at intermediate "
            "stages (expensive).  Default: perplexity only until the final stage."
        ),
    )
    iter_g.add_argument(
        "--baseline_eval",
        action="store_true",
        help="Evaluate the unpruned model before the first stage.",
    )
    iter_g.add_argument(
        "--save_each_stage",
        action="store_true",
        help="Save a model checkpoint in <output_dir>/stage_<k> after every stage.",
    )
    iter_g.add_argument(
        "--keep_kfac_stores",
        action="store_true",
        help=(
            "Keep the per-stage K-FAC store files written by collect().  "
            "By default they are deleted after each stage to save disk."
        ),
    )

    args = p.parse_args()
    if args.num_rounds != 1:
        logger.warning("--num_rounds is ignored by the iterative pipeline.")
    args.num_rounds = 1
    return args


# ======================================================================== #
#  Schedule                                                                  #
# ======================================================================== #

def compute_schedule(args: argparse.Namespace) -> List[float]:
    """Return the list of cumulative target sparsities, one per stage."""
    if args.sparsity_schedule:
        sched = [float(s) for s in args.sparsity_schedule]
    else:
        s, K = float(args.sparsity), int(args.num_stages)
        if K < 1:
            raise ValueError("--num_stages must be >= 1.")
        if args.schedule == "linear":
            sched = [s * k / K for k in range(1, K + 1)]
        elif args.schedule == "geometric":
            sched = [1.0 - (1.0 - s) ** (k / K) for k in range(1, K + 1)]
        else:  # cubic
            sched = [s * (1.0 - (1.0 - k / K) ** 3) for k in range(1, K + 1)]

    if not all(0.0 < x < 1.0 for x in sched):
        raise ValueError(f"All cumulative sparsities must be in (0, 1): {sched}")
    if any(b <= a for a, b in zip(sched, sched[1:])):
        raise ValueError(f"Sparsity schedule must be strictly increasing: {sched}")
    return [round(x, 6) for x in sched]


# ======================================================================== #
#  Mask bookkeeping                                                          #
# ======================================================================== #

# Masks are kept bit-packed on the CPU: a bool mask per Linear layer of an
# 8B model would otherwise cost ~7 GB of GPU memory.

def _snapshot_masks(layers) -> Dict[str, np.ndarray]:
    """Packed keep-mask (weight != 0) for every prunable layer."""
    return {
        name: np.packbits((m.weight.data != 0).cpu().numpy().ravel())
        for name, m in layers
    }


def _unpack_mask(packed, weight: torch.Tensor) -> torch.Tensor:
    bits = np.unpackbits(packed, count=weight.numel()).astype(bool)
    return torch.from_numpy(bits).view(weight.shape).to(weight.device)


def _enforce_masks(layers, masks) -> int:
    """Re-zero weights pruned in an earlier stage; return how many had revived."""
    revived = 0
    with torch.no_grad():
        for name, m in layers:
            packed = masks.get(name)
            if packed is None or packed.size != (m.weight.numel() + 7) // 8:
                continue
            keep = _unpack_mask(packed, m.weight)
            revived += ((m.weight.data != 0) & ~keep).sum().item()
            m.weight.data *= keep.to(m.weight.dtype)
    return revived


# ======================================================================== #
#  Pipeline                                                                  #
# ======================================================================== #

def run(args: argparse.Namespace) -> Dict[str, Any]:
    # Imported here rather than at module level: compare_pruning_strategies
    # calls logging.basicConfig() on import, which would otherwise take over
    # the root logger before setup_logging() and ignore --log_level/--log_file.
    from compare_pruning_strategies import _measure_layer_sparsity, _measure_sparsity

    set_seed(args.seed)
    schedule = compute_schedule(args)
    os.makedirs(args.output_dir, exist_ok=True)
    _print_banner(args, schedule)

    # ── 1. Model + tokenizer ──────────────────────────────────────────── #
    logger.info("[setup] Loading model and tokenizer ...")
    model, tokenizer = load_llada(args)
    if args.mask_token_id is not None:
        # Evaluator reads the mask id from model.config; keep it in sync with
        # the id the pruner uses for K-FAC collection.
        model.config.mask_token_id = args.mask_token_id

    final_config = build_config(args)
    evaluator    = Evaluator(model, tokenizer, final_config)
    if args.eval_tasks_every_stage:
        stage_evaluator = evaluator
    else:
        ppl_config = copy.deepcopy(final_config)
        ppl_config.eval.tasks = []
        stage_evaluator = Evaluator(model, tokenizer, ppl_config)

    history: List[Dict[str, Any]] = []
    baseline_results: Dict[str, Any] = {}
    if args.baseline_eval:
        logger.info("[setup] Baseline evaluation ...")
        baseline_results = evaluator.evaluate_all()
        _log_results("BASELINE", baseline_results)
    history.append({"stage": 0, "target_sparsity": 0.0,
                    "prunable_sparsity": 0.0, "eval": baseline_results})

    cal_loader = None if args.resample_calibration else build_calibration_loader(args, tokenizer)

    # Dense-model statistics, so stage 1 also reports what it pruned.
    pruner_layers = registry.get(final_config.method)(model, final_config)._get_prunable_layers()
    prev_report: Optional[Dict[str, Any]] = build_report(
        (n, m.weight.data) for n, m in pruner_layers
    )
    del pruner_layers
    history[0]["prunable_sparsity"] = prev_report["overall"]["sparsity"]

    prev_masks: Dict[str, np.ndarray] = {}
    t_total = time.time()

    # ── 2. Stages ─────────────────────────────────────────────────────── #
    for k, target in enumerate(schedule, start=1):
        t_stage   = time.time()
        stage_dir = os.path.join(args.output_dir, f"stage_{k}")
        os.makedirs(stage_dir, exist_ok=True)

        logger.info("=" * 65)
        logger.info(f"  STAGE {k}/{len(schedule)}  –  cumulative target {target:.2%}")
        logger.info("=" * 65)

        stage_args = copy.copy(args)
        stage_args.sparsity   = target
        stage_args.output_dir = stage_dir
        stage_args.kfac_save_path      = os.path.join(stage_dir, "kfac_store_diag.pt")
        stage_args.full_kfac_save_path = os.path.join(stage_dir, "kfac_store_full_matrices.pt")
        if args.score_dir is not None:
            stage_args.score_dir = os.path.join(args.score_dir, f"stage_{k}")
        config = build_config(stage_args)

        if args.resample_calibration:
            stage_args.seed = args.seed + k
            cal_loader = build_calibration_loader(stage_args, tokenizer)

        pruner = registry.get(config.method)(model, config)
        layers = pruner._get_prunable_layers()

        logger.info(f"  [{k}] Preparing pruner ...")
        pruner.prepare()
        logger.info(f"  [{k}] Collecting K-FAC statistics on the current model ...")
        pruner.collect(cal_loader)
        logger.info(f"  [{k}] Computing OBD scores ...")
        scores = pruner.compute_scores()
        logger.info(f"  [{k}] Applying pruning to {target:.2%} ...")
        pruner.apply_pruning(scores, get_strategy(config))
        pruner.post_process()
        pruner.cleanup()
        del scores, pruner

        if not args.no_enforce_masks:
            if prev_masks:
                revived = _enforce_masks(layers, prev_masks)
                if revived:
                    logger.warning(f"  [{k}] {revived} previously pruned weights were revived; re-zeroed.")
            if k < len(schedule):
                prev_masks = _snapshot_masks(layers)

        if not args.keep_kfac_stores:
            for path in (stage_args.kfac_save_path, stage_args.full_kfac_save_path):
                if os.path.isfile(path):
                    os.remove(path)

        report = build_report(((n, m.weight.data) for n, m in layers), prev=prev_report)
        prev_report = report
        with open(os.path.join(stage_dir, "pruning_stats.json"), "w") as f:
            json.dump(report, f, indent=2)

        entry: Dict[str, Any] = {
            "stage"            : k,
            "target_sparsity"  : target,
            "prunable_sparsity": report["overall"]["sparsity"],
            "delta_sparsity"   : report["overall"]["delta_sparsity"],
            "linear_sparsity"  : _measure_sparsity(model),
            "global_sparsity"  : SparsityMetrics.measure(model)["global"],
            "layer_sparsity"   : _measure_layer_sparsity(model),
            "elapsed_seconds"  : round(time.time() - t_stage, 2),
            "pruning_by_type"  : report["by_type"],
        }
        logger.info(
            f"  [{k}] Done in {entry['elapsed_seconds']:.1f}s, "
            f"linear sparsity (all Linear incl. LM head) {entry['linear_sparsity']:.2%}, "
            f"global sparsity (all parameters) {entry['global_sparsity']:.2%}"
        )
        for line in format_report(report, f"[{k}] Pruning after stage {k} (target {target:.2%})"):
            logger.info(line)

        is_last = k == len(schedule)
        if args.eval_every_stage and not is_last:
            entry["eval"] = stage_evaluator.evaluate_all()
            _log_results(f"STAGE {k}", entry["eval"])

        if args.save_each_stage and not is_last and not args.no_save:
            model.save_pretrained(stage_dir)
            tokenizer.save_pretrained(stage_dir)

        history.append(entry)
        torch.cuda.empty_cache()

    total_elapsed = time.time() - t_total

    # ── 3. Final evaluation ───────────────────────────────────────────── #
    logger.info("Final evaluation ...")
    pruned_results = evaluator.evaluate_all()
    history[-1]["eval"] = dict(pruned_results)
    pruned_results["sparsity"] = {
        "linear"   : _measure_sparsity(model),
        "global"   : SparsityMetrics.measure(model)["global"],
        "per_layer": _measure_layer_sparsity(model),
    }
    _log_results("PRUNED", pruned_results)

    # ── 4. Save ───────────────────────────────────────────────────────── #
    if not args.no_save:
        logger.info(f"Saving pruned model to '{args.output_dir}' ...")
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)

    Serializer.save_results(
        {"baseline": baseline_results, "pruned": pruned_results},
        args.output_dir,
    )
    summary = {
        "args"                 : vars(args),
        "schedule"             : schedule,
        "total_elapsed_seconds": round(total_elapsed, 2),
        "history"              : Serializer._clean(history),
    }
    with open(os.path.join(args.output_dir, "iterative_history.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    _print_summary(history, args.eval_datasets)
    logger.info("Done.")
    return summary


# ======================================================================== #
#  Helpers                                                                   #
# ======================================================================== #

def _print_banner(args: argparse.Namespace, schedule: List[float]) -> None:
    lines = [
        "",
        "=" * 65,
        "  LLaDA Discrete Diffusion Pruning  –  Iterative Kronecker-OBD",
        "=" * 65,
        f"  Model              : {args.model}",
        f"  Method             : {args.method}",
        f"  Output             : {args.output_dir}",
        f"  Sparsity type      : {args.sparsity_type}  (scope={args.sparsity_scope}"
        + (f", max per block {args.max_layer_sparsity:.0%}" if args.max_layer_sparsity is not None else "")
        + ")",
        f"  Schedule           : {[f'{s:.1%}' for s in schedule]}",
        f"  Calibration data   : {args.cal_dataset}  "
        f"(n={args.cal_samples}, seq={args.seq_len}, "
        f"{'resampled' if args.resample_calibration else 'fixed'} per stage)",
        f"  Timesteps          : {args.num_timesteps}  "
        f"({args.timestep_strategy})  T={args.total_timesteps}",
        f"  Score aggregation  : {args.agg_method}",
        f"  Damp               : {args.damp}",
        f"  Device / dtype     : {args.device} / {args.dtype}",
        f"  Seed               : {args.seed}",
        "=" * 65,
        "",
    ]
    for line in lines:
        logger.info(line)


def _print_summary(history: List[Dict[str, Any]], datasets: List[str]) -> None:
    ppl_cols = [f"perplexity_{d}" for d in datasets]
    header = (
        f"  {'Stage':<8s} | {'Target':>8s} | {'Prunable':>9s} | "
        f"{'This step':>9s} | {'Linear':>7s} | {'Global':>7s} | {'Time (s)':>8s}"
    )
    for c in ppl_cols:
        header += f" | {c.replace('perplexity_', 'PPL '):>14s}"
    logger.info("=" * len(header))
    logger.info(header)
    logger.info("  " + "-" * (len(header) - 2))
    for e in history:
        row = (
            f"  {('Stage ' + str(e['stage'])) if e['stage'] else 'Baseline':<8s} | "
            f"{e['target_sparsity']:>8.1%} | {e['prunable_sparsity']:>9.2%} | "
            + (f"{'+' + format(e['delta_sparsity'], '.2%'):>9s} | " if "delta_sparsity" in e else f"{'-':>9s} | ")
            + "".join(
                f"{format(e[key], '.2%') if key in e else '-':>7s} | "
                for key in ("linear_sparsity", "global_sparsity")
            )
            + f"{e.get('elapsed_seconds', 0.0):>8.1f}"
        )
        for c in ppl_cols:
            v = e.get("eval", {}).get(c)
            row += f" | {v:>14.3f}" if isinstance(v, (int, float)) else f" | {'-':>14s}"
        logger.info(row)
    logger.info("=" * len(header))


# ======================================================================== #
#  Entry point                                                               #
# ======================================================================== #

def main() -> None:
    args = parse_args()
    setup_logging(level=args.log_level, log_file=args.log_file)
    run(args)


if __name__ == "__main__":
    main()
