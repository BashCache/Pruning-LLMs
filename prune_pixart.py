"""
prune_pixart.py
===============
Structured K-FAC-OBD pruning of PixArt-Sigma-XL-2-512-MS from a store written by
collect_calibration_pixart.py.  Prunes self-attention heads, cross-attention heads and MLP
channels; everything else is untouched (methods.kfac_obd_pixart.PRUNE_EXCLUDED).  No evaluation.

Example:
    python prune_pixart.py \
        --kfac_store /scratch/tris/pixart_prune/kfac/real_cfg4.5_steps20/kfac_store_diag.pt \
        --strategy uniform,snr_clip --sparsity 0.1,0.2,0.3

Output (<output_dir>/<store_mode>/<strategy>_<scope>_<coupling>_s<ratio>[...]/):
    pruned_pixart.pt         kept self heads / cross heads / channels per block (+ args)
    pruned_state_dict.pt     pruned weights (unless --no_save_weights)
    prune_report.json        parameter counts, MACs, kept/pruned units per block
"""

import argparse
import copy
import json
import logging
import os
import sys

os.environ.setdefault("HF_HOME", "/scratch/tris/hf_cache")

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from methods.kfac_obd_pixart import (
    PRUNE_EXCLUDED,
    STRATEGIES,
    aggregate_scores,
    apply_structured_pruning,
    build_t_weights,
    count_block_macs,
    count_params,
    plan_pruning,
)

logger = logging.getLogger("prune_pixart")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--kfac_store", required=True, help="path to kfac_store_diag.pt")
    p.add_argument("--meta", default=None, help="meta.json (default: next to the store)")
    p.add_argument("--transformer", default=None, help="default: the one used for calibration")
    p.add_argument("--output_dir", default="/scratch/tris/pixart_prune/pruned")
    p.add_argument("--device", default="cpu")

    g = p.add_argument_group("Timestep weighting")
    g.add_argument("--strategy", default="uniform", help=f"comma list from {list(STRATEGIES)}")
    g.add_argument("--snr_gamma", type=float, default=5.0)
    g.add_argument("--decay_tau", type=float, default=0.25)

    g = p.add_argument_group("Pruning")
    g.add_argument("--sparsity", default="0.3",
                   help="comma list: fraction of self heads, cross heads AND MLP channels removed")
    g.add_argument("--self_attn_sparsity", type=float, default=None)
    g.add_argument("--cross_attn_sparsity", type=float, default=None)
    g.add_argument("--mlp_sparsity", type=float, default=None)
    g.add_argument("--scope", default="layer", choices=["layer", "global"])
    g.add_argument("--min_keep_frac", type=float, default=0.0)
    g.add_argument("--coupling", default="sum", choices=["sum", "geometric", "mean", "down_only"])
    g.add_argument("--head_score", default="sum", choices=["sum", "o_only"])

    g = p.add_argument_group("Output")
    g.add_argument("--no_save_weights", action="store_true")
    g.add_argument("--no_sanity_forward", action="store_true")
    p.add_argument("--log_level", default="INFO")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    store_dir = os.path.dirname(os.path.abspath(args.kfac_store))
    mode_name = os.path.basename(store_dir)
    meta = json.load(open(args.meta or os.path.join(store_dir, "meta.json")))
    snr_by_t = dict(zip(meta["timesteps"], meta["snr"]))
    base_repo = args.transformer or meta["args"]["transformer"]

    store = torch.load(args.kfac_store, map_location="cpu")
    layers = sorted(store)
    ts = sorted(next(iter(store.values())))
    logger.info("%d layers, %d timesteps: %s", len(layers), len(ts), ts)

    from diffusers import PixArtTransformer2DModel
    base = PixArtTransformer2DModel.from_pretrained(base_repo, subfolder="transformer",
                                                    torch_dtype=torch.float32).to(args.device).eval()
    for prm in base.parameters():
        prm.requires_grad_(False)
    blk0 = base.transformer_blocks[0]
    n_heads, head_dim = blk0.attn1.heads, blk0.attn1.inner_dim // blk0.attn1.heads
    n_blocks, n_ch = len(base.transformer_blocks), blk0.ff.net[0].proj.out_features
    base_params, base_macs = count_params(base), count_block_macs(base)
    logger.info("base: %.1fM params; excluded from pruning: %s", base_params / 1e6, PRUNE_EXCLUDED)

    ratios = [float(x) for x in args.sparsity.split(",")]
    os.makedirs(os.path.join(args.output_dir, mode_name), exist_ok=True)
    for strat in [s.strip() for s in args.strategy.split(",")]:
        w = build_t_weights(strat, ts, [snr_by_t[t] for t in ts], args.snr_gamma, args.decay_tau)
        logger.info("[%s] weights per t: %s", strat,
                    ", ".join(f"{t}:{v:.3f}" for t, v in zip(ts, w.tolist())))
        scores = aggregate_scores(store, layers, ts, w)
        torch.save({"scores": scores, "timesteps": ts, "weights": w, "strategy": strat},
                   os.path.join(args.output_dir, mode_name, f"scores_{strat}.pt"))

        for r in ratios:
            sr = r if args.self_attn_sparsity is None else args.self_attn_sparsity
            cr = r if args.cross_attn_sparsity is None else args.cross_attn_sparsity
            mr = r if args.mlp_sparsity is None else args.mlp_sparsity
            tag = f"{strat}_{args.scope}_{args.coupling}_s{r:g}"
            if args.scope == "global" and args.min_keep_frac > 0:
                tag += f"_mk{args.min_keep_frac:g}"
            if any(v is not None for v in (args.self_attn_sparsity, args.cross_attn_sparsity, args.mlp_sparsity)):
                tag += f"_sa{sr:g}_ca{cr:g}_m{mr:g}"
            out = os.path.join(args.output_dir, mode_name, tag)
            os.makedirs(out, exist_ok=True)

            ks, kc, km = plan_pruning(scores, n_heads, head_dim, sr, cr, mr, args.scope,
                                      args.coupling, args.head_score, args.min_keep_frac)
            model = copy.deepcopy(base)
            apply_structured_pruning(model, ks, kc, km)
            params, macs = count_params(model), count_block_macs(model)
            tot_h, tot_c = n_heads * n_blocks, n_ch * n_blocks
            report = {
                "args": vars(args), "base_model": base_repo, "strategy": strat,
                "self_attn_sparsity": sr, "cross_attn_sparsity": cr, "mlp_sparsity": mr,
                "params_before": base_params, "params_after": params,
                "param_reduction": 1 - params / base_params,
                "block_macs_before": base_macs, "block_macs_after": macs,
                "block_mac_reduction": 1 - macs / base_macs,
                "self_heads_pruned": tot_h - sum(len(v) for v in ks.values()),
                "cross_heads_pruned": tot_h - sum(len(v) for v in kc.values()),
                "heads_total_per_type": tot_h,
                "channels_pruned": tot_c - sum(len(v) for v in km.values()), "channels_total": tot_c,
                "self_heads_kept_per_block": {b: len(v) for b, v in ks.items()},
                "cross_heads_kept_per_block": {b: len(v) for b, v in kc.items()},
                "channels_kept_per_block": {b: len(v) for b, v in km.items()},
                "excluded_from_pruning": PRUNE_EXCLUDED,
            }
            if not args.no_sanity_forward:
                with torch.no_grad():
                    x = torch.randn(2, 4, 64, 64, device=args.device)
                    enc = torch.randn(2, 12, 4096, device=args.device)
                    o = model(x, encoder_hidden_states=enc,
                              encoder_attention_mask=torch.ones(2, 12, device=args.device),
                              timestep=torch.full((2,), 500, device=args.device, dtype=torch.long),
                              added_cond_kwargs={"resolution": None, "aspect_ratio": None}).sample
                report["sanity_forward"] = {"output_shape": list(o.shape), "finite": bool(torch.isfinite(o).all())}
                assert report["sanity_forward"]["finite"], "pruned model produced non-finite output"

            torch.save({"keep_self_heads": {b: v.tolist() for b, v in ks.items()},
                        "keep_cross_heads": {b: v.tolist() for b, v in kc.items()},
                        "keep_channels": {b: v.tolist() for b, v in km.items()},
                        "base_model": base_repo, "args": vars(args)},
                       os.path.join(out, "pruned_pixart.pt"))
            if not args.no_save_weights:
                torch.save(model.state_dict(), os.path.join(out, "pruned_state_dict.pt"))
            with open(os.path.join(out, "prune_report.json"), "w") as f:
                json.dump(report, f, indent=1)
            logger.info("[%s] self heads -%d, cross heads -%d (of %d), channels -%d/%d | params %.1fM -> %.1fM "
                        "(-%.1f%%) | block MACs -%.1f%% -> %s", tag, report["self_heads_pruned"],
                        report["cross_heads_pruned"], tot_h, report["channels_pruned"], tot_c,
                        base_params / 1e6, params / 1e6, 100 * report["param_reduction"],
                        100 * report["block_mac_reduction"], out)
            del model


if __name__ == "__main__":
    main()
