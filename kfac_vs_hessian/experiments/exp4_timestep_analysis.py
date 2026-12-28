"""
Experiment 4: Timestep analysis (diffusion language models only).

Repeats Experiment 1 (curvature fidelity) and Experiment 2 (loss degradation /
importance rank correlation) per timestep bin, comparing each bin's approximation
against the exact Hessian of that bin. Skips cleanly if is_diffusion is false.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import torch

from kfac_vs_hessian.curvature import get_target_blocks
from kfac_vs_hessian.experiments.common import (
    _make_diffusion_batches,
    bootstrap_ci,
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
    spearman_corr,
)
from kfac_vs_hessian.experiments.exp1_curvature_fidelity import (
    EXP1_METHODS,
    compute_probe_metrics,
    make_probes_for_block,
)
from kfac_vs_hessian.pruning.base import quadratic_set_score


def make_timestep_bins(total_timesteps: int, num_bins: int, timesteps_per_bin: int) -> List[Dict[str, Any]]:
    """
    Disjoint bins partitioning the integer timesteps 1..T: bin b = {lo_b, ..., hi_b} with
    lo_{b+1} = hi_b + 1 (neighbouring bins used to share their edge timestep). Within a bin,
    timesteps are the midpoints of `timesteps_per_bin` equal sub-intervals, so no bin uses its
    edges and bin 0 does not contain t=1 (at t=1 most sequences have no masked token and get
    a single forced mask). 'center' is the mean of the timesteps actually used.
    """
    T = int(total_timesteps)
    bins = []
    for b in range(num_bins):
        lo = (b * T) // num_bins + 1
        hi = ((b + 1) * T) // num_bins
        width = hi - lo + 1
        k = max(1, int(timesteps_per_bin))
        ts = sorted({int(lo + int((j + 0.5) * width / k)) for j in range(k)})
        ts = [min(max(t, lo), hi) for t in ts]
        bins.append({"bin_id": b, "range": [lo, hi], "center": sum(ts) / len(ts), "timesteps": ts})
    return bins


def run_experiment(cfg: Dict[str, Any], output_path: str | Path | None = None) -> Dict[str, Any]:
    seeds = [int(s) for s in cfg.get("seeds", [cfg.get("seed", 42)])]
    if not cfg["model"].get("is_diffusion", True):
        payload = {"experiment": "exp4_timestep_analysis", "status": "skipped", "reason": "model is not diffusion"}
        if output_path is not None:
            save_result(output_path, payload, cfg, seed=seeds[0])
        return payload

    shift = bool(cfg["model"].get("shift_logits", False))
    total_t = int(cfg["model"].get("total_timesteps", 1000))
    tcfg = cfg.get("timestep_experiments", {})
    num_bins = int(tcfg.get("num_bins", 4))
    ts_per_bin = int(tcfg.get("timesteps_per_bin", 2))
    alphas = cfg["curvature"].get("damping_alphas", [1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    sp = float(cfg["pruning"].get("default_sparsity", 0.3))
    bins = make_timestep_bins(total_t, num_bins, ts_per_bin)

    loss_fn = make_loss_fn(is_diffusion=True, shift_logits=shift)
    sampled_loss_fn = make_sampled_loss_fn(is_diffusion=True, shift_logits=shift)

    agg: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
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

        seed_rec: Dict[str, Any] = {"seed": seed, "bins": {}}
        for binfo in bins:
            bid = str(binfo["bin_id"])
            ts = binfo["timesteps"]
            cal_b = _make_diffusion_batches(
                cal_clean, mask_id, ts, total_t, bsize, seed + 100 + binfo["bin_id"], protect_ends=protect_ends
            )
            val_b = _make_diffusion_batches(
                val_clean, mask_id, ts, total_t, bsize, seed + 200 + binfo["bin_id"], protect_ends=protect_ends
            )
            eval_b = _make_diffusion_batches(
                eval_clean, mask_id, ts, total_t, bsize, seed + 300 + binfo["bin_id"], protect_ends=protect_ends
            )

            base_loss = evaluate_loss_and_ppl(model, eval_b, loss_fn)["loss"]
            seed_rec["bins"][bid] = {"info": binfo, "base_loss": base_loss, "blocks": {}}
            agg.setdefault(bid, {})

            # Focus on first block (or all in-scope blocks)
            for block in blocks:
                probes = make_probes_for_block(block, sparsity=sp, n_gaussian=4, seed=seed)
                exact_eval = build_estimator("exact_hessian", block, cfg, seed=seed).fit(model, eval_b, loss_fn)

                # Measured loss degradation across a few row perturbations in this bin
                w_orig = block.param.detach().clone()
                n_rows = min(block.shape[0], 6)
                row_masks = []
                meas_deltas = []
                for r in range(n_rows):
                    m = torch.zeros(block.shape, dtype=torch.bool, device=w_orig.device)
                    m[r, :] = True
                    row_masks.append(m)
                    with torch.no_grad():
                        block.param.copy_(w_orig)
                        block.param.mul_((~m).to(w_orig.dtype))
                    meas_deltas.append(evaluate_loss_and_ppl(model, eval_b, loss_fn)["loss"] - base_loss)
                with torch.no_grad():
                    block.param.copy_(w_orig)

                seed_rec["bins"][bid]["blocks"][block.name] = {}
                for method in EXP1_METHODS:
                    est = build_estimator(method, block, cfg, seed=seed).fit(
                        model, cal_b, loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn
                    )
                    lam, _ = select_damping_on_validation(
                        model, est, block, val_b, loss_fn, sp, alphas,
                        default_alpha=cfg["curvature"].get("default_alpha"),
                    )
                    # Both probe types, as in Exp 1 (the decision rule is checked on each).
                    fid = compute_probe_metrics(exact_eval, est, probes["gaussian"], damping=lam)
                    fid_p = (
                        compute_probe_metrics(exact_eval, est, probes["pruning"], damping=lam)
                        if probes["pruning"] else {}
                    )
                    preds = [quadratic_set_score(est, w_orig, m)[0] for m in row_masks]
                    sp_corr = spearman_corr(preds, meas_deltas)
                    mean_deg = sum(meas_deltas) / max(len(meas_deltas), 1)

                    seed_rec["bins"][bid]["blocks"][block.name][method] = {
                        **fid,
                        "pruning_probes": fid_p,
                        "row_spearman": sp_corr,
                        "mean_row_loss_degradation": mean_deg,
                    }
                    # Summary: scale-invariant errors are the decision metrics (SKILL.md); raw
                    # hvp_error / quad_rel_error are kept as labelled diagnostics.
                    mrec = agg[bid].setdefault(method, {})
                    for ptype, mdict in (("gaussian", fid), ("pruning", fid_p)):
                        for k in ("scale_invariant_error", "quad_scale_invariant_error", "cosine_similarity"):
                            if k in mdict:
                                mrec.setdefault(f"{ptype}/{k}", []).append(mdict[k])
                        for k in ("hvp_error", "quad_rel_error"):
                            if k in mdict:
                                mrec.setdefault(f"diagnostic_raw/{ptype}/{k}", []).append(mdict[k])
                    mrec.setdefault("row_spearman", []).append(sp_corr)

        per_seed.append(seed_rec)

    summary = {
        bid: {m: {k: bootstrap_ci(v, seed=seeds[0]) for k, v in md.items()} for m, md in bm.items()}
        for bid, bm in agg.items()
    }
    payload = {
        "experiment": "exp4_timestep_analysis",
        "status": "ok",
        "seeds": seeds,
        "bins": bins,
        "summary": summary,
        "per_seed": per_seed,
    }
    if output_path is not None:
        save_result(output_path, payload, cfg, seed=seeds[0])
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: Timestep Analysis")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = args.output or str(Path(cfg.get("output_dir", "kfac_vs_hessian/results")) / "exp4_timestep_analysis.json")
    run_experiment(cfg, output_path=out)
    print(f"[Exp 4] Saved to {out}")


if __name__ == "__main__":
    main()
