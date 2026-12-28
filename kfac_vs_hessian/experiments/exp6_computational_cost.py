"""
Experiment 6: Computational cost.

Measures calibration time, peak memory (CUDA only; CPU memory is reported as unavailable), and inference latency
on identical hardware across all curvature and pruning methods.

The timed pipeline is the one Exp 3 runs: for curvature methods that is fit + validation
damping sweep + masks + OBS compensation (where it applies), with a per-stage breakdown.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from kfac_vs_hessian.curvature import get_target_blocks
from kfac_vs_hessian.experiments.common import (
    apply_pruning,
    bootstrap_ci,
    compensation_applies,
    build_disjoint_splits,
    build_estimator,
    build_model_and_tokenizer,
    evaluate_loss_and_ppl,
    load_config,
    make_loss_fn,
    make_sampled_loss_fn,
    save_result,
    select_damping_on_validation,
    set_seed,
)
from kfac_vs_hessian.pruning import (
    apply_unstructured_masks,
    curvature_unstructured_masks,
    eigendamage_structured_prune,
    oba_unstructured_masks,
    restore_weights,
    snapshot_weights,
)


ALL_COST_METHODS = [
    "obd",
    "diag_fisher",
    "obs",
    "woodfisher",
    "kfac",
    "ekfac",
    "sparsegpt",
    "eigendamage",
    "oba",
]


def _sync_if_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _measure_peak_memory_mb(fn, device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        out = fn()
        _sync_if_cuda(device)
        dt = time.perf_counter() - t0
        peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        return out, dt, peak_mb, "cuda_bytes"

    # tracemalloc does not see PyTorch's CPU allocations, so it under-reports and is not
    # reported. Peak memory is unavailable on CPU; run on CUDA for memory numbers.
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    return out, dt, None, "unavailable_cpu_torch_allocations_not_tracked"


def run_experiment(cfg: Dict[str, Any], output_path: str | Path | None = None) -> Dict[str, Any]:
    seeds = [int(s) for s in cfg.get("seeds", [cfg.get("seed", 42)])]
    is_diff = bool(cfg["model"].get("is_diffusion", True))
    shift = bool(cfg["model"].get("shift_logits", False))
    device = str(cfg["model"].get("device", "cpu"))
    sp = float(cfg["pruning"].get("default_sparsity", 0.3))
    max_p = int(cfg["layers"].get("explicit_hessian_max_params", 5000))
    alphas = cfg["curvature"].get("damping_alphas", [1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    default_alpha = cfg["curvature"].get("default_alpha")
    loss_fn = make_loss_fn(is_diffusion=is_diff, shift_logits=shift)
    sampled_loss_fn = make_sampled_loss_fn(is_diffusion=is_diff, shift_logits=shift)

    agg: Dict[str, Dict[str, List[float]]] = {}
    per_seed: List[Dict[str, Any]] = []

    for seed in seeds:
        set_seed(seed)
        model, tokenizer = build_model_and_tokenizer(cfg)
        splits = build_disjoint_splits(cfg, tokenizer=tokenizer, seed=seed, model=model)
        blocks = get_target_blocks(
            model,
            in_scope=cfg["layers"].get("in_scope"),
            exclude_patterns=cfg["layers"].get("exclude_patterns"),
        )
        cal_batches = splits["cal"]
        val_batches = splits["val"]
        eval_batches = splits["eval"]
        snap = snapshot_weights(blocks)

        seed_rec: Dict[str, Any] = {"seed": seed, "device": device, "methods": {}}

        for method in ALL_COST_METHODS:
            restore_weights(blocks, snap)
            if method == "obs" and any(b.numel > max_p for b in blocks):
                seed_rec["methods"][method] = {
                    "status": "skipped",
                    "reason": f"block.numel > explicit_max_params ({max_p})",
                }
                continue

            def _cal_and_prune() -> Dict[str, float]:
                stages: Dict[str, float] = {}
                if method == "oba":
                    masks = oba_unstructured_masks(model, blocks, cal_batches, loss_fn, sp)
                    apply_unstructured_masks(blocks, masks)
                elif method == "eigendamage":
                    ests = {
                        b.name: build_estimator("kfac", b, cfg, seed=seed).fit(
                            model, cal_batches, loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn
                        )
                        for b in blocks
                    }
                    eigendamage_structured_prune(blocks, ests, sp)
                else:
                    t0 = time.perf_counter()
                    ests = {
                        b.name: build_estimator(method, b, cfg, seed=seed).fit(
                            model, cal_batches, loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn
                        )
                        for b in blocks
                    }
                    _sync_if_cuda(device)
                    stages["fit_s"] = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    damps = {
                        b.name: select_damping_on_validation(
                            model, ests[b.name], b, val_batches, loss_fn, sp, alphas,
                            default_alpha=default_alpha,
                            compensate=compensation_applies(method, b, max_p),
                        )[0]
                        for b in blocks
                    }
                    _sync_if_cuda(device)
                    stages["damping_sweep_s"] = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    masks = curvature_unstructured_masks(blocks, ests, sp, dampings=damps)
                    _sync_if_cuda(device)
                    stages["masks_s"] = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    apply_pruning(blocks, masks, method, estimators=ests, dampings=damps, max_p=max_p)
                    _sync_if_cuda(device)
                    stages["compensation_and_apply_s"] = time.perf_counter() - t0
                return stages

            stages, cal_time_s, peak_mb, mem_kind = _measure_peak_memory_mb(_cal_and_prune, device=device)

            _sync_if_cuda(device)
            t_inf0 = time.perf_counter()
            evaluate_loss_and_ppl(model, eval_batches, loss_fn)
            _sync_if_cuda(device)
            inf_latency_s = (time.perf_counter() - t_inf0) / max(len(eval_batches), 1)

            seed_rec["methods"][method] = {
                "status": "ok",
                "calibration_time_s": cal_time_s,
                "stage_times_s": stages,
                "peak_memory_mb": peak_mb,
                "memory_metric": mem_kind,
                "inference_latency_per_batch_s": inf_latency_s,
            }
            agg.setdefault(method, {}).setdefault("calibration_time_s", []).append(cal_time_s)
            agg.setdefault(method, {}).setdefault("peak_memory_mb", []).append(peak_mb)
            agg.setdefault(method, {}).setdefault("inference_latency_per_batch_s", []).append(inf_latency_s)

        restore_weights(blocks, snap)
        per_seed.append(seed_rec)

    payload = {
        "experiment": "exp6_computational_cost",
        "seeds": seeds,
        "summary": {
            m: {k: bootstrap_ci(v, seed=seeds[0]) for k, v in d.items()}
            for m, d in agg.items()
        },
        "per_seed": per_seed,
    }
    if output_path is not None:
        save_result(output_path, payload, cfg, seed=seeds[0])
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 6: Computational Cost")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = args.output or str(Path(cfg.get("output_dir", "kfac_vs_hessian/results")) / "exp6_computational_cost.json")
    run_experiment(cfg, output_path=out)
    print(f"[Exp 6] Saved to {out}")


if __name__ == "__main__":
    main()
