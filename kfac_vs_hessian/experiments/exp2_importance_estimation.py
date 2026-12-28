"""
Experiment 2: Importance estimation.

Compares predicted loss change vs. measured loss change after zeroing weight sets
of several sizes and shapes (random sets, rows, columns) on fixed evaluation data
and fixed noise. Reports:
  - 0.5 * d^T H~ d (second-order only)
  - g^T d + c * 0.5 * d^T H~ d, where c >= 0 is ONE scalar per method and block fitted on the
    VALIDATION exact Hessian over the same test directions (c = argmin sum_d (d^T H d - c d^T H~ d)^2).
    Without c the true-scale gradient term is added to each method's arbitrarily scaled H~
    (SparseGPT's 2E[aa^T] is not even on the loss scale), so methods would be compared at
    different first/second-order balances. The unscaled sum is kept as a diagnostic.
  - OBS-style single-weight score w_i^2 / (2 [(H~ + lam I)^{-1}]_{ii}) on small blocks
  - Spearman, Kendall, top-k overlap, bottom-k overlap
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import torch

from kfac_vs_hessian.curvature import BlockSpec, block_grad, get_target_blocks
from kfac_vs_hessian.experiments.common import (
    bootstrap_ci,
    bottomk_overlap,
    build_disjoint_splits,
    build_estimator,
    build_model_and_tokenizer,
    evaluate_loss_and_ppl,
    kendall_tau,
    load_config,
    make_loss_fn,
    make_sampled_loss_fn,
    save_result,
    select_damping_on_validation,
    set_seed,
    spearman_corr,
    topk_overlap,
)
from kfac_vs_hessian.pruning.base import obs_single_weight_scores, quadratic_set_score


EXP2_METHODS = ["obd", "diag_fisher", "woodfisher", "kfac", "sparsegpt", "ekfac", "obs"]
RANDOM_SET_FRACS = (0.05, 0.15, 0.30)
RANDOM_SETS_PER_SIZE = 6


def _fit_quadratic_scale(exact_q: List[float], approx_q: List[float]) -> float:
    """One scalar c >= 0 minimising sum (q_exact - c q_approx)^2 (clamped: a negative c would
    reward curvature pointing the wrong way)."""
    num = sum(a * b for a, b in zip(exact_q, approx_q))
    den = sum(b * b for b in approx_q)
    return max(num / den, 0.0) if den > 0 else 0.0


def _generate_test_sets(block: BlockSpec, seed: int = 42) -> Dict[str, List[torch.Tensor]]:
    """Build test zeroing masks (True = zeroed) of several shapes & sizes."""
    d_out, d_in = block.shape
    n = block.numel
    gen = torch.Generator(device="cpu").manual_seed(seed + 77)

    # Random sets: RANDOM_SETS_PER_SIZE sets at each of three sizes. Rank metrics are reported
    # per size (within-size ranking) as well as pooled; pooled correlations are dominated by
    # the between-size ordering, which every PSD H~ gets right.
    random_sets: List[torch.Tensor] = []
    for frac in RANDOM_SET_FRACS:
        k = max(1, int(round(frac * n)))
        for _ in range(RANDOM_SETS_PER_SIZE):
            perm = torch.randperm(n, generator=gen)[:k]
            m = torch.zeros(n, dtype=torch.bool)
            m[perm] = True
            random_sets.append(m.reshape(block.shape).to(block.param.device))

    row_sets: List[torch.Tensor] = []
    for r in range(min(d_out, 8)):
        m = torch.zeros(block.shape, dtype=torch.bool, device=block.param.device)
        m[r, :] = True
        row_sets.append(m)

    col_sets: List[torch.Tensor] = []
    for c in range(min(d_in, 8)):
        m = torch.zeros(block.shape, dtype=torch.bool, device=block.param.device)
        m[:, c] = True
        col_sets.append(m)

    return {"random": random_sets, "rows": row_sets, "columns": col_sets}


def _rank_metrics(pred: List[float], meas: List[float]) -> Dict[str, float]:
    k_ov = max(1, len(meas) // 3)
    return {
        "spearman": spearman_corr(pred, meas),
        "kendall": kendall_tau(pred, meas),
        "topk_overlap": topk_overlap(pred, meas, k=k_ov),
        "bottomk_overlap": bottomk_overlap(pred, meas, k=k_ov),
    }


def run_experiment(cfg: Dict[str, Any], output_path: str | Path | None = None) -> Dict[str, Any]:
    seeds = [int(s) for s in cfg.get("seeds", [cfg.get("seed", 42)])]
    is_diff = bool(cfg["model"].get("is_diffusion", True))
    shift = bool(cfg["model"].get("shift_logits", False))
    alphas = cfg["curvature"].get("damping_alphas", [1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    max_p = int(cfg["layers"].get("explicit_hessian_max_params", 5000))
    loss_fn = make_loss_fn(is_diffusion=is_diff, shift_logits=shift)
    sampled_loss_fn = make_sampled_loss_fn(is_diffusion=is_diff, shift_logits=shift)

    agg: Dict[str, Dict[str, Dict[str, Dict[str, List[float]]]]] = {}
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

        base_eval_loss = evaluate_loss_and_ppl(model, eval_batches, loss_fn)["loss"]
        seed_rec: Dict[str, Any] = {"seed": seed, "base_eval_loss": base_eval_loss, "blocks": {}}

        for block in blocks:
            w_orig = block.param.detach().clone()
            g_cal = block_grad(loss_fn, model, cal_batches, block.param, reduction=cfg["curvature"].get("reduction", "mean"))
            exact_val = build_estimator("exact_hessian", block, cfg, seed=seed).fit(model, val_batches, loss_fn)
            test_sets = _generate_test_sets(block, seed=seed)
            # d^T H_val d for every test direction: the target for each method's scale c.
            all_masks = [m for ms in test_sets.values() for m in ms]
            exact_q_val = [quadratic_set_score(exact_val, w_orig, m)[0] for m in all_masks]

            # Measured loss change on fixed evaluation data and noise
            measured: Dict[str, List[float]] = {}
            for shape_name, masks in test_sets.items():
                deltas: List[float] = []
                for m in masks:
                    with torch.no_grad():
                        block.param.copy_(w_orig)
                        block.param.mul_((~m).to(w_orig.dtype))
                    new_loss = evaluate_loss_and_ppl(model, eval_batches, loss_fn)["loss"]
                    deltas.append(new_loss - base_eval_loss)
                with torch.no_grad():
                    block.param.copy_(w_orig)
                measured[shape_name] = deltas

            # Single-weight measured perturbations on small blocks for OBS-style check
            single_meas: List[float] = []
            single_indices: List[int] = []
            if block.numel <= max_p:
                n_single = min(16, block.numel)
                gen = torch.Generator(device="cpu").manual_seed(seed + 91)
                single_indices = torch.randperm(block.numel, generator=gen)[:n_single].tolist()
                for idx in single_indices:
                    with torch.no_grad():
                        block.param.copy_(w_orig)
                        block.param.reshape(-1)[idx] = 0.0
                    new_loss = evaluate_loss_and_ppl(model, eval_batches, loss_fn)["loss"]
                    single_meas.append(new_loss - base_eval_loss)
                with torch.no_grad():
                    block.param.copy_(w_orig)

            seed_rec["blocks"][block.name] = {"methods": {}}
            agg.setdefault(block.name, {})

            for method in EXP2_METHODS:
                if method == "obs" and block.numel > max_p:
                    seed_rec["blocks"][block.name]["methods"][method] = {
                        "status": "skipped",
                        "reason": f"block.numel ({block.numel}) > explicit_max_params ({max_p})",
                    }
                    continue

                est = build_estimator(method, block, cfg, seed=seed).fit(
                    model, cal_batches, loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn
                )
                lam, _ = select_damping_on_validation(
                    model, est, block, val_batches, loss_fn,
                    float(cfg["pruning"].get("default_sparsity", 0.3)), alphas,
                    default_alpha=cfg["curvature"].get("default_alpha"),
                )
                approx_q_val = [quadratic_set_score(est, w_orig, m)[0] for m in all_masks]
                c_scale = _fit_quadratic_scale(exact_q_val, approx_q_val)

                method_rec: Dict[str, Any] = {
                    "status": "ok",
                    "quadratic_scale_c": c_scale,
                    "second_order_only": {},
                    "with_first_order": {},
                    "with_first_order_unscaled_diagnostic": {},
                }
                agg[block.name].setdefault(method, {})
                for shape_name, masks in test_sets.items():
                    pred_2nd: List[float] = []
                    pred_1st2nd: List[float] = []
                    pred_1st2nd_raw: List[float] = []
                    for m in masks:
                        s2, s12 = quadratic_set_score(est, w_orig, m, grad=g_cal)
                        first = s12 - s2
                        pred_2nd.append(s2)
                        pred_1st2nd.append(first + c_scale * s2)
                        pred_1st2nd_raw.append(s12)

                    groups = {shape_name: (pred_2nd, pred_1st2nd, pred_1st2nd_raw, measured[shape_name])}
                    if shape_name == "random":
                        n_per = RANDOM_SETS_PER_SIZE
                        for i, frac in enumerate(RANDOM_SET_FRACS):
                            sl = slice(i * n_per, (i + 1) * n_per)
                            groups[f"random_{int(round(frac * 100))}pct"] = (
                                pred_2nd[sl], pred_1st2nd[sl], pred_1st2nd_raw[sl], measured[shape_name][sl]
                            )
                    for gname, (p2, p12, p12raw, meas) in groups.items():
                        r2 = _rank_metrics(p2, meas)
                        r12 = _rank_metrics(p12, meas)
                        method_rec["second_order_only"][gname] = r2
                        method_rec["with_first_order"][gname] = r12
                        method_rec["with_first_order_unscaled_diagnostic"][gname] = _rank_metrics(p12raw, meas)
                        for k, v in r2.items():
                            agg[block.name][method].setdefault(f"2nd_{gname}_{k}", []).append(v)
                        for k, v in r12.items():
                            agg[block.name][method].setdefault(f"1st2nd_{gname}_{k}", []).append(v)

                if single_indices:
                    obs_scores_mat = obs_single_weight_scores(est, w_orig, damping=lam).reshape(-1)
                    pred_obs = [float(obs_scores_mat[idx].item()) for idx in single_indices]
                    obs_r = _rank_metrics(pred_obs, single_meas)
                    method_rec["obs_single_weight"] = obs_r
                    for k, v in obs_r.items():
                        agg[block.name][method].setdefault(f"obs_single_{k}", []).append(v)

                seed_rec["blocks"][block.name]["methods"][method] = method_rec

        per_seed.append(seed_rec)

    summary = {
        bname: {
            method: {metric: bootstrap_ci(vals, seed=seeds[0]) for metric, vals in mdict.items()}
            for method, mdict in methods.items()
        }
        for bname, methods in agg.items()
    }
    payload = {
        "experiment": "exp2_importance_estimation",
        "seeds": seeds,
        "summary": summary,
        "per_seed": per_seed,
    }
    if output_path is not None:
        save_result(output_path, payload, cfg, seed=seeds[0])
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2: Importance Estimation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = args.output or str(Path(cfg.get("output_dir", "kfac_vs_hessian/results")) / "exp2_importance_estimation.json")
    run_experiment(cfg, output_path=out)
    print(f"[Exp 2] Saved to {out}")


if __name__ == "__main__":
    main()
