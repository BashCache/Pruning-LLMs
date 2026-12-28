"""
Experiment 5: Timestep ablation (diffusion language models only).

Compares KFAC variants:
  - Global KFAC: one G and A over all timesteps
  - Per-timestep KFAC: one G_t and A_t per timestep bin
  - Timestep-weighted KFAC: sum_t w_t (G_t kron A_t) with a fixed pre-specified weighting rule

Evaluates metrics of Experiment 1 (curvature fidelity) and Experiment 3 (pruning performance).

Same data for every variant: calibration data are the per-bin noisy batches (every cal
sequence re-noised at each bin's timesteps, one noise seed per bin); the global KFAC is fitted
on the union of exactly those batches. Validation and evaluation sequences are split evenly
across the bins and noised at that bin's timesteps, so the reference Hessian and the
evaluation loss weight the bins uniformly (the "uniform" mixture is therefore the target, and
a non-uniform rule must earn its place on pruning performance).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import torch

from kfac_vs_hessian.curvature import (
    KFACEstimator,
    TimestepWeightedKFACEstimator,
    compute_timestep_weights,
    get_target_blocks,
)
from kfac_vs_hessian.experiments.common import (
    _make_diffusion_batches,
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
    resolve_mask_token_id,
    save_result,
    select_damping_on_validation,
    set_seed,
    trapezoidal_auc,
)
from kfac_vs_hessian.experiments.exp1_curvature_fidelity import (
    compute_probe_metrics,
    make_probes_for_block,
)
from kfac_vs_hessian.experiments.exp4_timestep_analysis import make_timestep_bins
from kfac_vs_hessian.pruning import (
    curvature_unstructured_masks,
    restore_weights,
    snapshot_weights,
)


def run_experiment(cfg: Dict[str, Any], output_path: str | Path | None = None) -> Dict[str, Any]:
    seeds = [int(s) for s in cfg.get("seeds", [cfg.get("seed", 42)])]
    if not cfg["model"].get("is_diffusion", True):
        payload = {"experiment": "exp5_timestep_ablation", "status": "skipped", "reason": "model is not diffusion"}
        if output_path is not None:
            save_result(output_path, payload, cfg, seed=seeds[0])
        return payload

    shift = bool(cfg["model"].get("shift_logits", False))
    total_t = int(cfg["model"].get("total_timesteps", 1000))
    tcfg = cfg.get("timestep_experiments", {})
    num_bins = int(tcfg.get("num_bins", 4))
    ts_per_bin = int(tcfg.get("timesteps_per_bin", 2))
    # Fixed pre-specified weighting rule (never selected on test)
    weighting_rule = str(tcfg.get("weighting_rule", "snr"))
    sparsities = [float(s) for s in cfg["pruning"].get("sparsity_levels", [0.1, 0.3, 0.5])]
    alphas = cfg["curvature"].get("damping_alphas", [1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    default_alpha = cfg["curvature"].get("default_alpha")
    max_p = int(cfg["layers"].get("explicit_hessian_max_params", 5000))

    bins = make_timestep_bins(total_t, num_bins, ts_per_bin)
    bin_weights = compute_timestep_weights(
        weighting_rule,
        [b["center"] for b in bins],
        total_timesteps=total_t,
    )
    center_to_id = {b["center"]: b["bin_id"] for b in bins}
    id_weights = {center_to_id[c]: w for c, w in bin_weights.items()}

    loss_fn = make_loss_fn(is_diffusion=True, shift_logits=shift)
    sampled_loss_fn = make_sampled_loss_fn(is_diffusion=True, shift_logits=shift)

    fid_agg: Dict[str, Dict[str, List[float]]] = {}
    prune_agg: Dict[str, Dict[str, List[float]]] = {}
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
        cal_clean = torch.cat([b["clean_ids"] for b in splits["cal"]], dim=0)
        val_clean = torch.cat([b["clean_ids"] for b in splits["val"]], dim=0)
        eval_clean = torch.cat([b["clean_ids"] for b in splits["eval"]], dim=0)
        mask_id = resolve_mask_token_id(cfg, model=model, tokenizer=tokenizer)
        protect_ends = bool(cfg["model"].get("shift_logits", False))
        bsize = int(cfg["data"].get("batch_size", 2))

        # Per-bin calibration batches, shared by all variants (global = their union).
        cal_by_bin = {
            b["bin_id"]: _make_diffusion_batches(
                cal_clean, mask_id, b["timesteps"], total_t, bsize, seed + 400 + b["bin_id"], protect_ends=protect_ends
            )
            for b in bins
        }
        all_cal_batches = [bt for b in bins for bt in cal_by_bin[b["bin_id"]]]

        def _split_across_bins(clean: torch.Tensor, seed_off: int) -> List[Dict[str, torch.Tensor]]:
            # Disjoint, equal shares of the sequences per bin (no sequence is reused across bins).
            out: List[Dict[str, torch.Tensor]] = []
            for b, chunk in zip(bins, torch.tensor_split(clean, len(bins), dim=0)):
                if chunk.shape[0] == 0:
                    continue
                out.extend(_make_diffusion_batches(
                    chunk, mask_id, b["timesteps"], total_t, bsize, seed + seed_off + b["bin_id"], protect_ends=protect_ends
                ))
            return out

        val_batches = _split_across_bins(val_clean, 200)
        eval_batches = _split_across_bins(eval_clean, 300)

        variants: Dict[str, Dict[str, Any]] = {
            "global_kfac": {},
            "per_timestep_kfac_uniform_avg": {},
            f"timestep_weighted_kfac_{weighting_rule}": {},
        }
        dampings: Dict[str, Dict[str, float]] = {v: {} for v in variants}

        seed_rec: Dict[str, Any] = {
            "seed": seed,
            "weighting_rule": weighting_rule,
            "bin_weights": {str(k): v for k, v in id_weights.items()},
            "fidelity": {},
            "pruning": {},
        }

        for block in blocks:
            probes = make_probes_for_block(block, sparsity=float(cfg["pruning"].get("default_sparsity", 0.3)), n_gaussian=6, seed=seed)
            exact_eval = build_estimator("exact_hessian", block, cfg, seed=seed).fit(model, eval_batches, loss_fn)

            # 1) Global KFAC over all timesteps (the union of the per-bin batches below)
            g_kfac = build_estimator("kfac", block, cfg, seed=seed).fit(
                model, all_cal_batches, loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn
            )
            variants["global_kfac"][block.name] = g_kfac

            # 2) Per-timestep KFAC estimators (one G_t, A_t per bin)
            per_bin_ests: Dict[int, KFACEstimator] = {}
            for binfo in bins:
                bid = binfo["bin_id"]
                est_b = build_estimator("kfac", block, cfg, seed=seed + bid).fit(
                    model, cal_by_bin[bid], loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn
                )
                assert isinstance(est_b, KFACEstimator)
                per_bin_ests[bid] = est_b

            # Uniform average of per-bin Kronecker products represents per-timestep factor bank
            uniform_w = {b["bin_id"]: 1.0 / len(bins) for b in bins}
            variants["per_timestep_kfac_uniform_avg"][block.name] = TimestepWeightedKFACEstimator(
                block, uniform_w, per_bin_ests, reduction=cfg["curvature"].get("reduction", "mean"),
                inv_diag_probes=int(cfg["curvature"].get("inv_diag_probes", 64)), seed=seed,
            )
            variants[f"timestep_weighted_kfac_{weighting_rule}"][block.name] = TimestepWeightedKFACEstimator(
                block, id_weights, per_bin_ests, reduction=cfg["curvature"].get("reduction", "mean"),
                inv_diag_probes=int(cfg["curvature"].get("inv_diag_probes", 64)), seed=seed,
            )

            seed_rec["fidelity"][block.name] = {}
            for vname, est_map in variants.items():
                est = est_map[block.name]
                lam, _ = select_damping_on_validation(
                    model, est, block, val_batches, loss_fn,
                    float(cfg["pruning"].get("default_sparsity", 0.3)), alphas,
                    default_alpha=default_alpha,
                    compensate=compensation_applies("kfac", block, max_p),
                )
                dampings[vname][block.name] = lam
                # Both probe types, as in Exp 1.
                seed_rec["fidelity"][block.name][vname] = {}
                for ptype in ("gaussian", "pruning"):
                    if not probes[ptype]:
                        continue
                    met = compute_probe_metrics(exact_eval, est, probes[ptype], damping=lam)
                    seed_rec["fidelity"][block.name][vname][ptype] = met
                    for mk, mv in met.items():
                        fid_agg.setdefault(vname, {}).setdefault(f"{ptype}/{mk}", []).append(mv)

        # Pruning performance (Experiment 3 metrics) for each KFAC variant
        snap = snapshot_weights(blocks)
        for vname, est_map in variants.items():
            ppls: List[float] = []
            by_sp: Dict[str, Any] = {}
            for sp in sparsities:
                restore_weights(blocks, snap)
                masks = curvature_unstructured_masks(blocks, est_map, sp, dampings=dampings[vname])
                # Same pruning as Exp 3's KFAC row (OBS compensation where it applies).
                comp = apply_pruning(blocks, masks, "kfac", estimators=est_map, dampings=dampings[vname], max_p=max_p)
                ev = evaluate_loss_and_ppl(model, eval_batches, loss_fn)
                ppls.append(ev["ppl"])
                by_sp[str(sp)] = {**ev, **comp}
                prune_agg.setdefault(vname, {}).setdefault(f"ppl@{sp}", []).append(ev["ppl"])
            auc = trapezoidal_auc(sparsities, ppls)
            prune_agg.setdefault(vname, {}).setdefault("auc_ppl", []).append(auc)
            seed_rec["pruning"][vname] = {"by_sparsity": by_sp, "auc_ppl": auc}
        restore_weights(blocks, snap)

        per_seed.append(seed_rec)

    payload = {
        "experiment": "exp5_timestep_ablation",
        "status": "ok",
        "weighting_rule": weighting_rule,
        "seeds": seeds,
        "fidelity_summary": {
            v: {k: bootstrap_ci(vals, seed=seeds[0]) for k, vals in md.items()}
            for v, md in fid_agg.items()
        },
        "pruning_summary": {
            v: {k: bootstrap_ci(vals, seed=seeds[0]) for k, vals in md.items()}
            for v, md in prune_agg.items()
        },
        "per_seed": per_seed,
    }
    if output_path is not None:
        save_result(output_path, payload, cfg, seed=seeds[0])
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 5: Timestep Ablation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = args.output or str(Path(cfg.get("output_dir", "kfac_vs_hessian/results")) / "exp5_timestep_ablation.json")
    run_experiment(cfg, output_path=out)
    print(f"[Exp 5] Saved to {out}")


if __name__ == "__main__":
    main()
