"""
prune_dit.py
============
Structured K-FAC-OBD pruning of facebook/DiT-XL-2-256 from a store written by
collect_calibration_dit.py.  Prunes attention HEADS and MLP CHANNELS only; hidden width, adaLN,
embedders and the final layer are untouched (see methods.kfac_obd_dit.PRUNE_EXCLUDED).
No evaluation here, and the unpruned model is never evaluated.

Example:
    python prune_dit.py \
        --kfac_store ./dit_kfac/train_mix_p0.1/kfac_store_diag.pt \
        --strategy snr,snr_clip --sparsity 0.1,0.2,0.3 --coupling sum --scope layer

Output (<output_dir>/<store_mode>/<strategy>_<scope>_<coupling>_s<ratio>/):
    pruned_dit.pt            kept head / channel indices per block (+ args)  [load_pruned_dit]
    pruned_state_dict.pt     pruned weights (unless --no_save_weights)
    prune_report.json        parameter counts, MACs, kept/pruned units per block
    (<output_dir>/<store_mode>/scores_<strategy>.pt : aggregated per-layer scores, per strategy)
"""

import argparse
import copy
import json
import logging
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from methods.kfac_obd_dit import (
    COL_LAYERS,
    PRUNE_EXCLUDED,
    ROW_LAYERS,
    STRATEGIES,
    aggregate_scores,
    apply_structured_pruning,
    build_t_weights,
    count_block_macs,
    count_params,
    plan_pruning,
)

logger = logging.getLogger("prune_dit")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--kfac_store", required=True, help="path to kfac_store_diag.pt")
    p.add_argument("--meta", default=None, help="meta.json (default: ../meta.json next to the store)")
    p.add_argument("--model", default="facebook/DiT-XL-2-256")
    p.add_argument("--output_dir", default="./dit_pruned")
    p.add_argument("--device", default="cpu", help="slicing needs no GPU; cpu avoids shared-GPU use")

    g = p.add_argument_group("Timestep weighting")
    g.add_argument("--strategy", default="snr",
                   help=f"comma list from {list(STRATEGIES)}")
    g.add_argument("--snr_gamma", type=float, default=5.0, help="gamma for snr_clip")
    g.add_argument("--decay_tau", type=float, default=0.25, help="tau for exp_decay")
    g.add_argument("--t_use_min", type=int, default=None, help="only use timesteps >= this")
    g.add_argument("--t_use_max", type=int, default=None, help="only use timesteps <= this")

    g = p.add_argument_group("Pruning")
    g.add_argument("--sparsity", default="0.3",
                   help="comma list: fraction of heads AND MLP channels removed per block")
    g.add_argument("--attn_sparsity", type=float, default=None, help="override for heads")
    g.add_argument("--mlp_sparsity", type=float, default=None, help="override for MLP channels")
    g.add_argument("--scope", default="layer", choices=["layer", "global"],
                   help="layer: same ratio in every block; global: rank units across blocks")
    g.add_argument("--min_keep_frac", type=float, default=0.0,
                   help="global scope only: every block keeps at least this fraction of its heads / channels")
    g.add_argument("--coupling", default="sum", choices=["sum", "geometric", "mean", "down_only"],
                   help="how fc1-row and fc2-column scores of a channel combine")
    g.add_argument("--head_score", default="sum", choices=["sum", "o_only"],
                   help="sum: q+k+v+o slices; o_only: output-projection slice only")

    g = p.add_argument_group("Output")
    g.add_argument("--no_save_weights", action="store_true")
    g.add_argument("--no_sanity_forward", action="store_true",
                   help="skip the shape/finite-output forward pass of the pruned model")
    p.add_argument("--log_level", default="INFO")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    store_dir = os.path.dirname(os.path.abspath(args.kfac_store))
    mode_name = os.path.basename(store_dir)
    meta_path = args.meta or os.path.join(os.path.dirname(store_dir), "meta.json")
    meta = json.load(open(meta_path))
    snr_by_t = dict(zip(meta["timesteps"], meta["snr"]))

    logger.info("loading K-FAC store %s", args.kfac_store)
    store = torch.load(args.kfac_store, map_location="cpu")
    layers = sorted(n for n in store if any(n.endswith(s) for s in ROW_LAYERS + COL_LAYERS))
    ts = sorted(next(iter(store.values())))
    if args.t_use_min is not None:
        ts = [t for t in ts if t >= args.t_use_min]
    if args.t_use_max is not None:
        ts = [t for t in ts if t <= args.t_use_max]
    logger.info("%d layers, %d timesteps used: %s ... %s", len(layers), len(ts), ts[:3], ts[-2:])

    from diffusers import DiTTransformer2DModel
    base = DiTTransformer2DModel.from_pretrained(args.model, subfolder="transformer").to(args.device).eval()
    for prm in base.parameters():
        prm.requires_grad_(False)
    n_heads = base.transformer_blocks[0].attn1.heads
    head_dim = base.transformer_blocks[0].attn1.inner_dim // n_heads
    n_blocks = len(base.transformer_blocks)
    base_params = count_params(base)
    base_macs = count_block_macs(base)
    logger.info("base model: %.1fM params (diffusers) / %.1fM (original-equivalent); excluded from pruning: %s",
                base_params["diffusers_total"] / 1e6, base_params["original_equivalent"] / 1e6, PRUNE_EXCLUDED)

    ratios = [float(x) for x in args.sparsity.split(",")]
    strategies = [s.strip() for s in args.strategy.split(",")]
    os.makedirs(os.path.join(args.output_dir, mode_name), exist_ok=True)

    for strat in strategies:
        w = build_t_weights(strat, ts, [snr_by_t[t] for t in ts], args.snr_gamma, args.decay_tau)
        top = torch.topk(w, 3)
        logger.info("[%s] weights: max %.4f at t=%s, min %.2e; effective #timesteps (1/sum w^2) = %.1f",
                    strat, float(w.max()), [ts[i] for i in top.indices.tolist()], float(w.min()),
                    float(1.0 / (w ** 2).sum()))
        scores = aggregate_scores(store, layers, ts, w)
        torch.save({"scores": scores, "timesteps": ts, "weights": w, "strategy": strat},
                   os.path.join(args.output_dir, mode_name, f"scores_{strat}.pt"))

        for r in ratios:
            ar = args.attn_sparsity if args.attn_sparsity is not None else r
            mr = args.mlp_sparsity if args.mlp_sparsity is not None else r
            tag = f"{strat}_{args.scope}_{args.coupling}_s{r:g}"
            if args.scope == "global" and args.min_keep_frac > 0:
                tag += f"_mk{args.min_keep_frac:g}"
            if args.attn_sparsity is not None or args.mlp_sparsity is not None:
                tag += f"_a{ar:g}_m{mr:g}"
            out = os.path.join(args.output_dir, mode_name, tag)
            os.makedirs(out, exist_ok=True)

            keep_h, keep_c = plan_pruning(scores, n_heads, head_dim, ar, mr,
                                          args.scope, args.coupling, args.head_score, args.min_keep_frac)
            model = copy.deepcopy(base)
            apply_structured_pruning(model, keep_h, keep_c)

            params = count_params(model)
            macs = count_block_macs(model)
            heads_kept = {b: len(v) for b, v in keep_h.items()}
            ch_kept = {b: len(v) for b, v in keep_c.items()}
            tot_h, tot_c = n_heads * n_blocks, base.transformer_blocks[0].ff.net[0].proj.out_features * n_blocks
            report = {
                "args": vars(args), "strategy": strat, "attn_sparsity": ar, "mlp_sparsity": mr,
                "params_before": base_params, "params_after": params,
                "param_reduction_diffusers": 1 - params["diffusers_total"] / base_params["diffusers_total"],
                "param_reduction_original_equiv": 1 - params["original_equivalent"] / base_params["original_equivalent"],
                "block_macs_before": base_macs, "block_macs_after": macs,
                "block_mac_reduction": 1 - macs / base_macs,
                "heads_pruned": tot_h - sum(heads_kept.values()), "heads_total": tot_h,
                "channels_pruned": tot_c - sum(ch_kept.values()), "channels_total": tot_c,
                "heads_kept_per_block": heads_kept, "channels_kept_per_block": ch_kept,
                "pruned_heads": {b: sorted(set(range(n_heads)) - set(v.tolist())) for b, v in keep_h.items()},
                "excluded_from_pruning": PRUNE_EXCLUDED,
            }

            if not args.no_sanity_forward:                      # shape / finiteness only, no metrics
                with torch.no_grad():
                    x = torch.randn(2, 4, 32, 32, device=args.device)
                    o = model(x, torch.full((2,), 500, device=args.device, dtype=torch.long),
                              class_labels=torch.tensor([1, 2], device=args.device)).sample
                report["sanity_forward"] = {"output_shape": list(o.shape), "finite": bool(torch.isfinite(o).all())}
                assert report["sanity_forward"]["finite"], "pruned model produced non-finite output"

            torch.save({"keep_heads": {b: v.tolist() for b, v in keep_h.items()},
                        "keep_channels": {b: v.tolist() for b, v in keep_c.items()},
                        "base_model": args.model, "args": vars(args)},
                       os.path.join(out, "pruned_dit.pt"))
            if not args.no_save_weights:
                torch.save(model.state_dict(), os.path.join(out, "pruned_state_dict.pt"))
            with open(os.path.join(out, "prune_report.json"), "w") as f:
                json.dump(report, f, indent=1)
            logger.info("[%s] attn %.3g / mlp %.3g: heads -%d/%d, channels -%d/%d | params %.1fM -> %.1fM "
                        "(-%.1f%% original-equiv) | block MACs -%.1f%% -> %s",
                        tag, ar, mr, report["heads_pruned"], tot_h, report["channels_pruned"], tot_c,
                        base_params["original_equivalent"] / 1e6, params["original_equivalent"] / 1e6,
                        100 * report["param_reduction_original_equiv"], 100 * report["block_mac_reduction"], out)
            del model


if __name__ == "__main__":
    main()
