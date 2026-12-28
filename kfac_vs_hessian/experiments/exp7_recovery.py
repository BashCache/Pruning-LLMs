"""
Experiment 7: Recovery.

Evaluates pruned model performance before and after recovery using the exact
same recovery budget (steps, learning rate, data) for every pruning method.
"""

from __future__ import annotations

import argparse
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
    curvature_structured_masks,
    curvature_unstructured_masks,
    eigendamage_structured_prune,
    oba_structured_masks,
    oba_unstructured_masks,
    restore_weights,
    snapshot_weights,
)


# Unstructured methods (as in the Exp 3 unstructured table, with the same OBS compensation),
# then structured methods (as in the Exp 3 structured table: row pruning, plus EigenDamage).
STRUCTURED_RECOVERY_METHODS = [
    "structured_kfac",
    "structured_oba",
    "eigendamage",
]
RECOVERY_METHODS = [
    "obd",
    "diag_fisher",
    "obs",
    "woodfisher",
    "kfac",
    "ekfac",
    "sparsegpt",
    "oba",
] + STRUCTURED_RECOVERY_METHODS


def _run_masked_recovery(
    model: torch.nn.Module,
    blocks,
    masks: Dict[str, torch.Tensor] | None,
    batches: List[Dict[str, torch.Tensor]],
    loss_fn,
    steps: int,
    lr: float,
    projectors: Dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> List[float]:
    """Fine-tune remaining unmasked weights (or EigenDamage subspace) for a fixed step budget.

    Only the pruned blocks are trainable: every other parameter has requires_grad turned off
    for the duration (restored afterwards). Otherwise loss.backward() allocates .grad for the
    whole model (~32 GB extra for LLaDA-8B in float32).
    """
    params = [b.param for b in blocks]
    block_ids = {id(p) for p in params}
    frozen = [p for p in model.parameters() if id(p) not in block_ids and p.requires_grad]
    for p in frozen:
        p.requires_grad_(False)
    try:
        return _recovery_loop(model, blocks, masks, batches, loss_fn, steps, lr, projectors, params)
    finally:
        for p in frozen:
            p.requires_grad_(True)
        for p in params:
            p.grad = None


def _recovery_loop(model, blocks, masks, batches, loss_fn, steps, lr, projectors, params) -> List[float]:
    opt = torch.optim.AdamW(params, lr=lr)
    losses: List[float] = []
    for step in range(steps):
        batch = batches[step % len(batches)]
        opt.zero_grad()
        loss = loss_fn(model, batch)
        loss.backward()
        with torch.no_grad():
            for b in blocks:
                if b.param.grad is None:
                    continue
                if masks is not None and b.name in masks:
                    b.param.grad.mul_(masks[b.name].to(b.param.device, b.param.dtype))
                if projectors is not None and b.name in projectors:
                    qg, qa = projectors[b.name]
                    b.param.grad.copy_(qg @ (qg.t() @ b.param.grad @ qa) @ qa.t())
        opt.step()
        with torch.no_grad():
            for b in blocks:
                if masks is not None and b.name in masks:
                    b.param.mul_(masks[b.name].to(b.param.device, b.param.dtype))
                if projectors is not None and b.name in projectors:
                    qg, qa = projectors[b.name]
                    b.param.copy_(qg @ (qg.t() @ b.param @ qa) @ qa.t())
        losses.append(float(loss.item()))
    return losses


def run_experiment(cfg: Dict[str, Any], output_path: str | Path | None = None) -> Dict[str, Any]:
    seeds = [int(s) for s in cfg.get("seeds", [cfg.get("seed", 42)])]
    is_diff = bool(cfg["model"].get("is_diffusion", True))
    shift = bool(cfg["model"].get("shift_logits", False))
    sp = float(cfg["pruning"].get("default_sparsity", 0.3))
    alphas = cfg["curvature"].get("damping_alphas", [1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    max_p = int(cfg["layers"].get("explicit_hessian_max_params", 5000))
    default_alpha = cfg["curvature"].get("default_alpha")
    rcfg = cfg.get("recovery", {})
    rec_steps = int(rcfg.get("steps", 10))
    rec_lr = float(rcfg.get("lr", 1e-3))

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
        baseline_eval = evaluate_loss_and_ppl(model, eval_batches, loss_fn)
        kfac_cache: Dict[str, Any] = {}

        def _kfac_ests():
            # Shared by structured KFAC and EigenDamage (fitted once per seed).
            if not kfac_cache:
                for b in blocks:
                    kfac_cache[b.name] = build_estimator("kfac", b, cfg, seed=seed).fit(
                        model, cal_batches, loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn
                    )
            return kfac_cache

        seed_rec: Dict[str, Any] = {"seed": seed, "baseline": baseline_eval, "methods": {}}

        for method in RECOVERY_METHODS:
            restore_weights(blocks, snap)
            if method == "obs" and any(b.numel > max_p for b in blocks):
                seed_rec["methods"][method] = {
                    "status": "skipped",
                    "reason": f"block.numel > explicit_max_params ({max_p})",
                }
                continue

            masks = None
            projectors = None
            comp: Dict[str, Any] = {}
            if method == "oba":
                masks = oba_unstructured_masks(model, blocks, cal_batches, loss_fn, sp)
                apply_unstructured_masks(blocks, masks)
            elif method == "structured_kfac":
                masks = curvature_structured_masks(blocks, _kfac_ests(), sp, dim=0, explicit_max_params=max_p)
                apply_unstructured_masks(blocks, masks)
            elif method == "structured_oba":
                masks = oba_structured_masks(model, blocks, cal_batches, loss_fn, sp, dim=0)
                apply_unstructured_masks(blocks, masks)
            elif method == "eigendamage":
                _, projectors = eigendamage_structured_prune(blocks, _kfac_ests(), sp, return_projectors=True)
            else:
                ests = {
                    b.name: build_estimator(method, b, cfg, seed=seed).fit(
                        model, cal_batches, loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn
                    )
                    for b in blocks
                }
                damps = {
                    b.name: select_damping_on_validation(
                        model, ests[b.name], b, val_batches, loss_fn, sp, alphas,
                        default_alpha=default_alpha,
                        compensate=compensation_applies(method, b, max_p),
                    )[0]
                    for b in blocks
                }
                masks = curvature_unstructured_masks(blocks, ests, sp, dampings=damps)
                # Same pruning as Exp 3 (OBS compensation where it applies), so "before" here
                # is the model Exp 3 ranks.
                comp = apply_pruning(blocks, masks, method, estimators=ests, dampings=damps, max_p=max_p)

            before_eval = evaluate_loss_and_ppl(model, eval_batches, loss_fn)
            _run_masked_recovery(
                model,
                blocks,
                masks,
                cal_batches,
                loss_fn,
                steps=rec_steps,
                lr=rec_lr,
                projectors=projectors,
            )
            after_eval = evaluate_loss_and_ppl(model, eval_batches, loss_fn)

            seed_rec["methods"][method] = {
                "status": "ok",
                "before": before_eval,
                "after": after_eval,
                "ppl_improvement": before_eval["ppl"] - after_eval["ppl"],
                "family": "structured" if method in STRUCTURED_RECOVERY_METHODS else "unstructured",
                **comp,
            }
            agg.setdefault(method, {}).setdefault("before_ppl", []).append(before_eval["ppl"])
            agg.setdefault(method, {}).setdefault("after_ppl", []).append(after_eval["ppl"])
            agg.setdefault(method, {}).setdefault("ppl_improvement", []).append(before_eval["ppl"] - after_eval["ppl"])

        restore_weights(blocks, snap)
        per_seed.append(seed_rec)

    payload = {
        "experiment": "exp7_recovery",
        "recovery_budget": {"steps": rec_steps, "lr": rec_lr},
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
    parser = argparse.ArgumentParser(description="Experiment 7: Recovery")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = args.output or str(Path(cfg.get("output_dir", "kfac_vs_hessian/results")) / "exp7_recovery.json")
    run_experiment(cfg, output_path=out)
    print(f"[Exp 7] Saved to {out}")


if __name__ == "__main__":
    main()
