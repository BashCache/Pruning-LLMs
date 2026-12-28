"""
Experiment 3: Pruning performance across sparsity levels (no recovery).

Evaluates all methods at multiple sparsity levels, reporting structured and
unstructured tables separately:
  - Perplexity / diffusion negative ELBO likelihood bound (clearly labelled)
  - Downstream task accuracy (when configured and lm_eval is available; else marked skipped)
  - Trapezoidal AUC over sparsity
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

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
    trapezoidal_auc,
)
from kfac_vs_hessian.pruning import (
    apply_unstructured_masks,
    compute_sparsity_stats,
    curvature_structured_masks,
    curvature_unstructured_masks,
    eigendamage_structured_prune,
    oba_structured_masks,
    oba_unstructured_masks,
    restore_weights,
    snapshot_weights,
)


UNSTRUCTURED_METHODS = [
    "obd",
    "diag_fisher",
    "obs",
    "woodfisher",
    "kfac",
    "ekfac",
    "sparsegpt",
    "oba",
]

STRUCTURED_METHODS = [
    "kfac",
    "eigendamage",
    "oba",
]


def _maybe_eval_downstream(model, tokenizer, cfg: Dict[str, Any]) -> Dict[str, Any]:
    from kfac_vs_hessian.experiments.downstream import run_downstream

    return run_downstream(model, tokenizer, cfg, is_diffusion=bool(cfg["model"].get("is_diffusion", True)))


def run_experiment(cfg: Dict[str, Any], output_path: str | Path | None = None) -> Dict[str, Any]:
    seeds = [int(s) for s in cfg.get("seeds", [cfg.get("seed", 42)])]
    is_diff = bool(cfg["model"].get("is_diffusion", True))
    shift = bool(cfg["model"].get("shift_logits", False))
    sparsities = [float(s) for s in cfg["pruning"].get("sparsity_levels", [0.1, 0.3, 0.5])]
    alphas = cfg["curvature"].get("damping_alphas", [1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    max_p = int(cfg["layers"].get("explicit_hessian_max_params", 5000))
    default_alpha = cfg["curvature"].get("default_alpha")
    ppl_label = "diffusion_elbo_ppl" if is_diff else "perplexity"

    loss_fn = make_loss_fn(is_diffusion=is_diff, shift_logits=shift)
    sampled_loss_fn = make_sampled_loss_fn(is_diffusion=is_diff, shift_logits=shift)

    unstructured_agg: Dict[str, Dict[str, List[float]]] = {}
    structured_agg: Dict[str, Dict[str, List[float]]] = {}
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
        baseline_eval = evaluate_loss_and_ppl(model, eval_batches, loss_fn)

        # Fit shared curvature estimators once per seed
        curv_cache: Dict[str, Dict[str, Any]] = {}
        damp_cache: Dict[str, Dict[str, float]] = {}
        curv_methods = ["obs", "obd", "diag_fisher", "woodfisher", "kfac", "ekfac", "sparsegpt"]
        for mname in curv_methods:
            curv_cache[mname] = {}
            damp_cache[mname] = {}
            for b in blocks:
                if mname == "obs" and b.numel > max_p:
                    continue
                if mname == "obd" and b.name in curv_cache.get("obs", {}):
                    est = build_estimator(mname, b, cfg, seed=seed).fit(
                        model, cal_batches, loss_fn=loss_fn,
                        exact_hessian_diag=curv_cache["obs"][b.name].diag(),
                    )
                else:
                    est = build_estimator(mname, b, cfg, seed=seed).fit(
                        model, cal_batches, loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn
                    )
                # Damping chosen once at the default sparsity and reused for all sparsity levels,
                # on the same pipeline that is evaluated (with compensation where it applies).
                lam, _ = select_damping_on_validation(
                    model, est, b, val_batches, loss_fn,
                    float(cfg["pruning"].get("default_sparsity", 0.3)), alphas,
                    default_alpha=default_alpha,
                    compensate=compensation_applies(mname, b, max_p),
                )
                curv_cache[mname][b.name] = est
                damp_cache[mname][b.name] = lam

        seed_rec: Dict[str, Any] = {
            "seed": seed,
            "metric_label": ppl_label,
            "baseline": baseline_eval,
            "unstructured": {},
            "structured": {},
        }

        # --- Unstructured table ---
        for method in UNSTRUCTURED_METHODS:
            if method == "obs" and len(curv_cache["obs"]) < len(blocks):
                seed_rec["unstructured"][method] = {
                    "status": "skipped",
                    "reason": f"some blocks exceed explicit_max_params ({max_p})",
                }
                continue
            ppls: List[float] = []
            sp_actual: List[float] = []
            by_sp: Dict[str, Any] = {}
            for sp in sparsities:
                restore_weights(blocks, snap)
                if method == "oba":
                    masks = oba_unstructured_masks(model, blocks, cal_batches, loss_fn, sp)
                else:
                    masks = curvature_unstructured_masks(
                        blocks, curv_cache[method], sp, dampings=damp_cache[method]
                    )
                # OBS compensation for curvature methods on blocks <= explicit_max_params; larger
                # blocks are pruned by mask only. Which blocks were compensated is recorded.
                comp = apply_pruning(
                    blocks, masks, method,
                    estimators=curv_cache.get(method), dampings=damp_cache.get(method), max_p=max_p,
                )
                ev = evaluate_loss_and_ppl(model, eval_batches, loss_fn)
                st = compute_sparsity_stats(blocks)
                ppls.append(ev["ppl"])
                sp_actual.append(st["overall_block_sparsity"])
                ds = _maybe_eval_downstream(model, tokenizer, cfg)
                if ds.get("status") == "ok":
                    unstructured_agg.setdefault(method, {}).setdefault(f"downstream_mean@{sp}", []).append(ds["mean_accuracy"])
                by_sp[str(sp)] = {
                    "loss": ev["loss"],
                    ppl_label: ev["ppl"],
                    "actual_sparsity": st["overall_block_sparsity"],
                    "downstream": ds,
                    **comp,
                }
                unstructured_agg.setdefault(method, {}).setdefault(f"ppl@{sp}", []).append(ev["ppl"])

            auc = trapezoidal_auc(sp_actual, ppls)
            unstructured_agg.setdefault(method, {}).setdefault("auc_ppl", []).append(auc)
            seed_rec["unstructured"][method] = {"status": "ok", "by_sparsity": by_sp, "auc_ppl": auc}

        # --- Structured table (separate) ---
        for method in STRUCTURED_METHODS:
            ppls = []
            sp_actual = []
            by_sp = {}
            for sp in sparsities:
                restore_weights(blocks, snap)
                if method == "kfac":
                    masks = curvature_structured_masks(blocks, curv_cache["kfac"], sp, dim=0, explicit_max_params=max_p)
                    apply_unstructured_masks(blocks, masks)
                    extra = {}
                elif method == "oba":
                    masks = oba_structured_masks(model, blocks, cal_batches, loss_fn, sp, dim=0)
                    apply_unstructured_masks(blocks, masks)
                    extra = {}
                elif method == "eigendamage":
                    ed_stats = eigendamage_structured_prune(blocks, curv_cache["kfac"], sp)
                    mean_comp = sum(v["net_compression"] for v in ed_stats.values()) / max(len(ed_stats), 1)
                    extra = {"net_compression": mean_comp, "per_block": ed_stats}
                ev = evaluate_loss_and_ppl(model, eval_batches, loss_fn)
                st = compute_sparsity_stats(blocks)
                eff_sp = extra.get("net_compression", st["overall_block_sparsity"])
                ppls.append(ev["ppl"])
                # x-axis = achieved compression (EigenDamage's rank granularity can differ
                # from the nominal level); row masks hit the nominal level up to rounding.
                sp_actual.append(float(eff_sp))
                ds = _maybe_eval_downstream(model, tokenizer, cfg)
                if ds.get("status") == "ok":
                    structured_agg.setdefault(method, {}).setdefault(f"downstream_mean@{sp}", []).append(ds["mean_accuracy"])
                by_sp[str(sp)] = {
                    "loss": ev["loss"],
                    ppl_label: ev["ppl"],
                    "effective_compression": eff_sp,
                    "downstream": ds,
                    **extra,
                }
                structured_agg.setdefault(method, {}).setdefault(f"ppl@{sp}", []).append(ev["ppl"])

            auc = trapezoidal_auc(sp_actual, ppls)
            structured_agg.setdefault(method, {}).setdefault("auc_ppl", []).append(auc)
            seed_rec["structured"][method] = {"status": "ok", "by_sparsity": by_sp, "auc_ppl": auc}

        restore_weights(blocks, snap)
        per_seed.append(seed_rec)

    payload = {
        "experiment": "exp3_pruning_performance",
        "metric_label": ppl_label,
        "seeds": seeds,
        "unstructured_table": {
            m: {k: bootstrap_ci(v, seed=seeds[0]) for k, v in d.items()}
            for m, d in unstructured_agg.items()
        },
        "structured_table": {
            m: {k: bootstrap_ci(v, seed=seeds[0]) for k, v in d.items()}
            for m, d in structured_agg.items()
        },
        "per_seed": per_seed,
    }
    if output_path is not None:
        save_result(output_path, payload, cfg, seed=seeds[0])
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: Pruning Performance")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = args.output or str(Path(cfg.get("output_dir", "kfac_vs_hessian/results")) / "exp3_pruning_performance.json")
    run_experiment(cfg, output_path=out)
    print(f"[Exp 3] Saved to {out}")


if __name__ == "__main__":
    main()
