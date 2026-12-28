"""
Experiment 1: Curvature fidelity.

Compares OBD, Diagonal Fisher, WoodFisher, KFAC, SparseGPT (ablation), and
EKFAC (reference) against the exact block Hessian on each block using:
  - HVP error: ||Hv - H~v|| / ||Hv||
  - Scale-invariant error: min_c ||Hv - c H~v|| / ||Hv||, plus cosine(Hv, H~v)
  - Quadratic form error: |v'Hv - v'H~v| / |v'Hv| and absolute error |v'Hv - v'H~v|
  - Inverse residual: x = (H~ + lam I)^-1 v, then ||(H + lam I)x - v|| / ||v||

Evaluates both (a) random Gaussian vectors and (b) real pruning perturbations,
sweeps calibration sample count, aggregates across >=3 seeds with bootstrap 95% CI,
and evaluates the Decision Rule.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from kfac_vs_hessian.curvature import BlockSpec, CurvatureEstimator, get_target_blocks
from kfac_vs_hessian.experiments.common import (
    bootstrap_ci,
    build_disjoint_splits,
    build_estimator,
    build_model_and_tokenizer,
    load_config,
    make_loss_fn,
    make_sampled_loss_fn,
    save_result,
    select_damping_on_validation,
    set_seed,
)
from kfac_vs_hessian.pruning.magnitude import magnitude_unstructured_masks


EXP1_METHODS = ["obd", "diag_fisher", "woodfisher", "kfac", "sparsegpt", "ekfac"]


def compute_probe_metrics(
    exact_est: CurvatureEstimator,
    approx_est: CurvatureEstimator,
    probes: List[torch.Tensor],
    damping: float,
    with_inverse: bool = True,
) -> Dict[str, float]:
    hvp_errs: List[float] = []
    scale_inv_errs: List[float] = []
    cosines: List[float] = []
    quad_rel_errs: List[float] = []
    quad_si_errs: List[float] = []
    quad_abs_errs: List[float] = []
    inv_res_errs: List[float] = []
    pairs_v: List[Tuple[torch.Tensor, torch.Tensor]] = []
    pairs_q: List[Tuple[float, float, float]] = []

    for v in probes:
        hv = exact_est.mvp(v).reshape(-1).double()
        htv = approx_est.mvp(v).reshape(-1).double()
        vf = v.reshape(-1).double()

        norm_hv = float(hv.norm().item())
        norm_htv = float(htv.norm().item())
        norm_v = float(vf.norm().item())

        if norm_hv > 1e-12:
            hvp_errs.append(float((hv - htv).norm().item() / norm_hv))
            if norm_htv > 1e-12:
                cosines.append(float(torch.dot(hv, htv).item() / (norm_hv * norm_htv)))
            else:
                cosines.append(0.0)
            pairs_v.append((hv, htv))

        q_exact = float(torch.dot(vf, hv).item())
        q_approx = float(torch.dot(vf, htv).item())
        abs_err = abs(q_exact - q_approx)
        quad_abs_errs.append(abs_err)
        if abs(q_exact) > 1e-9:
            quad_rel_errs.append(abs_err / abs(q_exact))
        pairs_q.append((q_exact, q_approx, abs(q_exact)))

        if with_inverse:
            x = approx_est.inv_mvp(v, damping=damping).reshape(-1).double()
            hx_plus = exact_est.mvp(x.reshape(v.shape)).reshape(-1).double() + damping * x
            if norm_v > 1e-12:
                inv_res_errs.append(float((hx_plus - vf).norm().item() / norm_v))

    # Scale-invariant errors use ONE scalar c per block, pooled over all probes. A per-probe
    # c would make the quadratic error zero by construction (a single scalar fits one number).
    # c is clamped at 0: a negative c would let an approximation that points the WRONG way
    # score as well as a correct one (the error would depend only on |correlation|).
    c_v = c_q = float("nan")
    if pairs_v:
        num = sum(float(torch.dot(hv, htv).item()) for hv, htv in pairs_v)
        den = sum(float(torch.dot(htv, htv).item()) for _, htv in pairs_v)
        c_v = max(num / den, 0.0) if den > 1e-30 else 0.0
        for hv, htv in pairs_v:
            scale_inv_errs.append(float((hv - c_v * htv).norm().item() / float(hv.norm().item())))
    if pairs_q:
        num = sum(qe * qa for qe, qa, _ in pairs_q)
        den = sum(qa * qa for _, qa, _ in pairs_q)
        c_q = max(num / den, 0.0) if den > 1e-30 else 0.0
        for qe, qa, aq in pairs_q:
            if aq > 1e-9:
                quad_si_errs.append(abs(qe - c_q * qa) / aq)

    def _mean(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    return {
        "hvp_error": _mean(hvp_errs),
        "scale_invariant_error": _mean(scale_inv_errs),
        "cosine_similarity": _mean(cosines),
        "quad_rel_error": _mean(quad_rel_errs),
        "quad_scale_invariant_error": _mean(quad_si_errs),
        "quad_abs_error": _mean(quad_abs_errs),
        "inverse_residual": _mean(inv_res_errs),
        "scale_c_hvp": c_v,
        "scale_c_quad": c_q,
    }


def make_probes_for_block(
    block: BlockSpec,
    sparsity: float,
    n_gaussian: int = 8,
    seed: int = 42,
) -> Dict[str, List[torch.Tensor]]:
    gen = torch.Generator(device=block.param.device).manual_seed(seed + 17)
    gaussian = [
        torch.randn(block.shape, generator=gen, device=block.param.device, dtype=block.param.dtype)
        for _ in range(n_gaussian)
    ]
    # Real pruning perturbation vectors: negated pruned weights, zero elsewhere
    pruning_vecs: List[torch.Tensor] = []
    for sp in (min(0.1, sparsity), sparsity, min(0.5, sparsity + 0.2)):
        keep_mask = magnitude_unstructured_masks([block], sparsity=sp)[block.name]
        prune_mask = ~keep_mask
        pert = -block.param.detach() * prune_mask.to(block.param.dtype)
        if pert.norm().item() > 0:
            pruning_vecs.append(pert)
    return {"gaussian": gaussian, "pruning": pruning_vecs}


def evaluate_decision_rule(summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Proposed Decision Rule from SKILL.md:
    KFAC counts as better only if it has lower HVP and quadratic form error than
    OBD, Diagonal Fisher and WoodFisher on most blocks, with non-overlapping intervals.
    Evaluated on both random Gaussian vectors and real pruning perturbations.
    Uses SCALE-INVARIANT errors only: methods have different overall scales (mean vs
    per-sequence reduction, token counts), so raw errors would reward whichever scale
    happens to be closer to the Hessian's. Raw errors are still reported as diagnostics.
    """
    competitors = ["obd", "diag_fisher", "woodfisher"]
    verdicts_by_probe: Dict[str, Any] = {}
    for ptype in ("gaussian", "pruning"):
        block_verdicts: Dict[str, Any] = {}
        kfac_wins = 0
        total_blocks = 0

        for bname, methods_dict in summary.get("by_block", {}).items():
            if "kfac" not in methods_dict or not methods_dict["kfac"].get(ptype):
                continue
            total_blocks += 1
            kfac_m = methods_dict["kfac"][ptype]
            wins_all = True
            details = {}
            for comp in competitors:
                cm = methods_dict.get(comp, {}).get(ptype, {})
                if not cm or "scale_invariant_error" not in cm or "quad_scale_invariant_error" not in cm:
                    wins_all = False
                    continue
                hvp_better = kfac_m["scale_invariant_error"]["ci_high"] < cm["scale_invariant_error"]["ci_low"]
                quad_better = (
                    kfac_m["quad_scale_invariant_error"]["ci_high"] < cm["quad_scale_invariant_error"]["ci_low"]
                )
                details[comp] = {"hvp_nonoverlap_win": hvp_better, "quad_nonoverlap_win": quad_better}
                if not (hvp_better and quad_better):
                    wins_all = False
            if wins_all:
                kfac_wins += 1
            block_verdicts[bname] = {"kfac_wins_all": wins_all, "vs": details}

        verdicts_by_probe[ptype] = {
            "kfac_wins_blocks": kfac_wins,
            "total_blocks": total_blocks,
            "majority_win": (kfac_wins > total_blocks / 2.0) if total_blocks > 0 else False,
            "block_details": block_verdicts,
        }

    # Preserve top-level summary fields anchored on gaussian (primary) + pruning breakdown
    primary = verdicts_by_probe["gaussian"]
    return {
        **primary,
        "by_probe_type": verdicts_by_probe,
    }


def run_experiment(cfg: Dict[str, Any], output_path: str | Path | None = None) -> Dict[str, Any]:
    seeds = [int(s) for s in cfg.get("seeds", [cfg.get("seed", 42)])]
    is_diff = bool(cfg["model"].get("is_diffusion", True))
    shift = bool(cfg["model"].get("shift_logits", False))
    alphas = cfg["curvature"].get("damping_alphas", [1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    sweep_counts = cfg["data"].get("cal_sample_sweep", [cfg["data"].get("cal_samples", 8)])
    default_sp = float(cfg["pruning"].get("default_sparsity", 0.3))
    loss_fn = make_loss_fn(is_diffusion=is_diff, shift_logits=shift)
    sampled_loss_fn = make_sampled_loss_fn(is_diffusion=is_diff, shift_logits=shift)

    per_seed_records: List[Dict[str, Any]] = []
    agg_store: Dict[str, Dict[str, Dict[str, Dict[str, List[float]]]]] = {}
    sweep_store: Dict[int, Dict[str, List[float]]] = {}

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

        seed_out: Dict[str, Any] = {"seed": seed, "blocks": {}, "sample_sweep": {}}
        for block in blocks:
            probes = make_probes_for_block(block, sparsity=default_sp, n_gaussian=6, seed=seed)
            exact_eval = build_estimator("exact_hessian", block, cfg, seed=seed).fit(model, eval_batches, loss_fn)
            # Noise-floor control: the exact Hessian on the CALIBRATION split (the data every
            # approximation is fitted on) scored against the evaluation-split reference with the
            # same metrics. No approximation fitted on cal can be expected to beat this floor.
            exact_cal = build_estimator("exact_hessian", block, cfg, seed=seed).fit(model, cal_batches, loss_fn)
            noise_floor = {
                ptype: compute_probe_metrics(exact_eval, exact_cal, probes[ptype], damping=0.0, with_inverse=False)
                for ptype in ("gaussian", "pruning") if probes[ptype]
            }

            seed_out["blocks"][block.name] = {
                "numel": block.numel,
                "exact_min_eig": exact_eval.min_eig,
                "noise_floor_exact_cal_vs_eval": noise_floor,
                "methods": {},
            }
            agg_store.setdefault(block.name, {})
            agg_store[block.name].setdefault("noise_floor_exact_cal", {"gaussian": {}, "pruning": {}})
            for ptype, mdict in noise_floor.items():
                for k, val in mdict.items():
                    agg_store[block.name]["noise_floor_exact_cal"][ptype].setdefault(k, []).append(val)

            for method in EXP1_METHODS:
                est = build_estimator(method, block, cfg, seed=seed).fit(
                    model, cal_batches, loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn
                )

                lam, damp_log = select_damping_on_validation(
                    model=model,
                    approx_est=est,
                    block=block,
                    val_batches=val_batches,
                    loss_fn=loss_fn,
                    sparsity=default_sp,
                    alphas=alphas,
                    default_alpha=cfg["curvature"].get("default_alpha"),
                )
                g_metrics = compute_probe_metrics(exact_eval, est, probes["gaussian"], damping=lam)
                p_metrics = compute_probe_metrics(exact_eval, est, probes["pruning"], damping=lam) if probes["pruning"] else {}

                seed_out["blocks"][block.name]["methods"][method] = {
                    "damping": damp_log,
                    "metadata": est.metadata,
                    "gaussian": g_metrics,
                    "pruning": p_metrics,
                }
                agg_store[block.name].setdefault(method, {"gaussian": {}, "pruning": {}})
                for ptype, mdict in (("gaussian", g_metrics), ("pruning", p_metrics)):
                    for k, val in mdict.items():
                        agg_store[block.name][method][ptype].setdefault(k, []).append(val)

            # Calibration sample-count sweep on the first block
            if block.name == blocks[0].name:
                bsize = max(1, int(cfg["data"].get("batch_size", 1)))
                for n_samp in sweep_counts:
                    n_batches = max(1, min(len(cal_batches), math.ceil(int(n_samp) / bsize)))
                    sub_batches = cal_batches[:n_batches]
                    sweep_store.setdefault(int(n_samp), {})
                    seed_out["sample_sweep"].setdefault(int(n_samp), {})
                    for method in EXP1_METHODS:
                        est = build_estimator(method, block, cfg, seed=seed).fit(
                            model, sub_batches, loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn
                        )
                        lam, _ = select_damping_on_validation(
                            model, est, block, val_batches, loss_fn, default_sp, alphas,
                            default_alpha=cfg["curvature"].get("default_alpha"),
                        )
                        m_sub = compute_probe_metrics(exact_eval, est, probes["gaussian"], damping=lam)
                        # Scale-invariant errors are the decision metrics; raw HVP error is a
                        # diagnostic dominated by each method's overall scale.
                        keep = ("scale_invariant_error", "quad_scale_invariant_error", "hvp_error")
                        seed_out["sample_sweep"][int(n_samp)][method] = {k: m_sub[k] for k in keep}
                        for k in keep:
                            sweep_store[int(n_samp)].setdefault(f"{method}/{k}", []).append(m_sub[k])

        per_seed_records.append(seed_out)

    # Bootstrap 95% CIs across seeds
    by_block_summary: Dict[str, Any] = {}
    for bname, mdict in agg_store.items():
        by_block_summary[bname] = {}
        for method, pdict in mdict.items():
            by_block_summary[bname][method] = {}
            for ptype, metrics_lists in pdict.items():
                by_block_summary[bname][method][ptype] = {
                    k: bootstrap_ci(vals, seed=seeds[0]) for k, vals in metrics_lists.items()
                }

    sweep_summary = {
        str(n_samp): {m: bootstrap_ci(vals, seed=seeds[0]) for m, vals in mdict.items()}
        for n_samp, mdict in sorted(sweep_store.items())
    }

    summary = {"by_block": by_block_summary, "sample_sweep": sweep_summary}
    decision = evaluate_decision_rule(summary)
    payload = {
        "experiment": "exp1_curvature_fidelity",
        "seeds": seeds,
        "summary": summary,
        "decision_rule": decision,
        "per_seed": per_seed_records,
    }
    if output_path is not None:
        save_result(output_path, payload, cfg, seed=seeds[0])
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: Curvature Fidelity")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = args.output or str(Path(cfg.get("output_dir", "kfac_vs_hessian/results")) / "exp1_curvature_fidelity.json")
    res = run_experiment(cfg, output_path=out)
    print(f"[Exp 1] Saved to {out} | majority_win={res['decision_rule']['majority_win']}")


if __name__ == "__main__":
    main()
