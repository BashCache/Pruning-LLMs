"""
collect_calibration_dit.py
==========================
Collect per-layer, per-timestep diagonal K-FAC statistics (activations + output gradients)
for facebook/DiT-XL-2-256, for K-FAC based OBD structured pruning.

Calibration set : 1 random ImageNet-1k train image per class (seeded; ImageNet is NOT
                  downloaded, only a few parquet shards' label columns + the needed row groups),
                  ADM center-crop 256 -> VAE latent (cached).
Timesteps       : --num_timesteps (default 250) DDPM steps over [t_min, total_timesteps-1],
                  uniform/linear by default (also: quadratic, log).
Loss            : eps-prediction MSE, summed over the batch of per-sample means (batch-size
                  invariant per-sample empirical Fisher).  Parameters are frozen; the input
                  x_t carries requires_grad so backward hooks fire without weight gradients.
CFG modes       : none : conditional model, true class label.
                  cfg  : batch duplicated with the null class (1000);
                         pred = eps_u + s (eps_c - eps_u), loss = MSE(pred, eps), gradients flow
                         through BOTH branches (what the model does at guided inference).
                  train_mix (default) : matches DiT's training loop.  Each sample's label is
                         replaced by the null class with prob --label_dropout (0.1), drawn
                         independently per (sample, timestep) from a seeded generator; plain
                         eps-MSE per sample.  One pass, 1x cost.
                  both : none + cfg;  all : none + train_mix + cfg.  Modes share identical noise.

Output (<output_dir>):
    calib_latents_seed{S}.pt / _manifest.json   cached latents + exact image manifest
    meta.json                                    args, timesteps, alpha_bar, SNR, layer shapes
    none/  train_mix_p0.1/  cfg_s1.5/  each with ONE kfac_store_diag.pt
                                  = {layer: {t: {diag_A, diag_WAW, diag_G, diag_WtGW}}}  (LLaDA format)
    <mode>/losses.json                           mean calibration loss per timestep
    train_mix_p*/null_fraction.json              fraction of null-label samples per timestep
Each mode starts from scratch and writes its files once, when all timesteps are done.
Load with torch.load(<mode_dir>/kfac_store_diag.pt).

Example:
    python collect_calibration_dit.py --output_dir ./dit_kfac --cfg_mode both --seed 42
"""

import argparse
import json
import logging
import os
import sys
import time

import torch

# Initialise CUDA BEFORE importing project modules: `data/__init__` imports `datasets`, and in
# this environment importing `datasets` first makes the later CUDA init fail
# ("CUDA driver initialization failed").
try:
    torch.cuda.init()
    torch.zeros(1, device="cuda")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collectors.dit_collector import DiTKFACCollector, dit_layer_names, store_path
from data.dit_calibration import (
    NUM_CLASSES,
    build_calibration_latents,
    get_timestep_schedule,
    load_alphas_cumprod,
    snr_of,
)

logger = logging.getLogger("collect_dit")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", default="facebook/DiT-XL-2-256")
    p.add_argument("--output_dir", default="./dit_kfac")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"],
                   help="bfloat16 runs under autocast (stats still fp32); float32 uses TF32 matmuls.")
    p.add_argument("--seed", type=int, default=42)

    g = p.add_argument_group("Calibration data")
    g.add_argument("--num_samples", type=int, default=NUM_CLASSES,
                   help="Use the first N of the 1-per-class set (1000 = full set).")
    g.add_argument("--batch_size", type=int, default=8,
                   help="Images per step (CFG mode doubles the forward batch internally).")
    g.add_argument("--max_shards", type=int, default=8,
                   help="Max ImageNet parquet shards to scan for labels.")

    g = p.add_argument_group("Timesteps")
    g.add_argument("--num_timesteps", type=int, default=250)
    g.add_argument("--timestep_strategy", default="uniform",
                   choices=["uniform", "linear", "quadratic", "log"])
    g.add_argument("--t_min", type=int, default=0)
    g.add_argument("--total_timesteps", type=int, default=1000)

    g = p.add_argument_group("CFG")
    g.add_argument("--cfg_mode", default="train_mix",
                   choices=["none", "train_mix", "cfg", "both", "all"],
                   help="none | train_mix | cfg | both (=none+cfg) | all (=none+train_mix+cfg).")
    g.add_argument("--cfg_scale", type=float, default=1.5,
                   help="Guidance scale for the 'cfg' mode.")
    g.add_argument("--label_dropout", type=float, default=0.1,
                   help="'train_mix' mode: per-(sample, timestep) probability that the class "
                        "label is replaced by the null class (DiT training uses 0.1).")
    p.add_argument("--log_level", default="INFO")
    return p.parse_args()


def mode_dirs(args):
    """[(directory name, kind)], kind in {none, train_mix, cfg}."""
    modes = []
    if args.cfg_mode in ("none", "both", "all"):
        modes.append(("none", "none"))
    if args.cfg_mode in ("train_mix", "all"):
        modes.append((f"train_mix_p{args.label_dropout:g}", "train_mix"))
    if args.cfg_mode in ("cfg", "both", "all"):
        modes.append((f"cfg_s{args.cfg_scale:g}", "cfg"))
    return modes


def main():
    args = parse_args()
    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ---- calibration latents (1 / class, seeded) ----
    calib = build_calibration_latents(
        seed=args.seed,
        cache_path=os.path.join(args.output_dir, f"calib_latents_seed{args.seed}.pt"),
        vae_repo=args.model, device=args.device, max_shards=args.max_shards)
    latents = calib["latents"][: args.num_samples]
    labels = calib["labels"][: args.num_samples]
    N = latents.shape[0]

    # ---- model ----
    from diffusers import DiTTransformer2DModel
    model = DiTTransformer2DModel.from_pretrained(args.model, subfolder="transformer").to(device).eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    null_class = model.config.num_embeds_ada_norm          # 1000 = null / CFG-dropout label
    n_lat_ch = model.config.in_channels                    # 4 (output has 8: eps + variance)
    layer_names = dit_layer_names(model)
    logger.info("model %s: %d target Linear layers", args.model, len(layer_names))

    # ---- schedule ----
    ts = get_timestep_schedule(args.num_timesteps, args.timestep_strategy,
                               args.t_min, args.total_timesteps)
    abar = load_alphas_cumprod(args.total_timesteps)
    logger.info("%d timesteps (%s) in [%d, %d]: %s ... %s",
                len(ts), args.timestep_strategy, ts[0], ts[-1], ts[:4], ts[-3:])

    mods = dict(model.named_modules())
    meta = {
        "args": vars(args),
        "timesteps": ts,
        "alphas_cumprod": [float(abar[t]) for t in ts],
        "snr": [snr_of(abar, t) for t in ts],
        "num_samples": N,
        "tokens_per_sample": 256,
        "null_class": null_class,
        "layers": {n: {"in": mods[n].in_features, "out": mods[n].out_features} for n in layer_names},
        "loss": "sum over batch of per-sample mean (eps_pred - eps)^2",
    }
    with open(os.path.join(args.output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    use_amp = args.dtype == "bfloat16"
    collector = DiTKFACCollector(model, layer_names, device)

    for mode_name, kind in mode_dirs(args):
        use_cfg = kind == "cfg"
        mdir = os.path.join(args.output_dir, mode_name)
        os.makedirs(mdir, exist_ok=True)
        losses, null_frac = {}, {}
        store = {}                      # {layer: {t: stats}}, written once at the end
        t0 = time.time()
        with collector:
            for ti, t in enumerate(ts):
                collector.reset()
                a = float(abar[t])
                tot_loss = 0.0
                n_null = 0
                for bi, s in enumerate(range(0, N, args.batch_size)):
                    x0 = latents[s:s + args.batch_size].to(device)
                    y = labels[s:s + args.batch_size].to(device)
                    B = x0.shape[0]
                    if kind == "train_mix":
                        # DiT token_drop: each sample independently -> null label w.p. p.
                        # Separate generator so the noise below is unchanged vs other modes.
                        dgen = torch.Generator(device=device).manual_seed(
                            args.seed * 1_000_003 + t * 1009 + bi + 7_919_000_000)
                        drop = torch.rand(B, generator=dgen, device=device) < args.label_dropout
                        y = torch.where(drop, torch.full_like(y, null_class), y)
                        n_null += int(drop.sum())
                    # noise depends only on (seed, t, batch) -> identical across modes
                    gen = torch.Generator(device=device).manual_seed(
                        args.seed * 1_000_003 + t * 1009 + bi)
                    eps = torch.randn(x0.shape, generator=gen, device=device)
                    xt = (a ** 0.5) * x0 + ((1.0 - a) ** 0.5) * eps
                    if use_cfg:
                        xin = torch.cat([xt, xt])
                        yin = torch.cat([y, torch.full_like(y, null_class)])
                    else:
                        xin, yin = xt, y
                    xin = xin.requires_grad_(True)
                    tin = torch.full((xin.shape[0],), t, device=device, dtype=torch.long)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        out = model(xin, tin, class_labels=yin).sample[:, :n_lat_ch]
                    out = out.float()
                    if use_cfg:
                        e_c, e_u = out[:B], out[B:]
                        out = e_u + args.cfg_scale * (e_c - e_u)
                    loss = ((out - eps) ** 2).mean(dim=(1, 2, 3)).sum()
                    loss.backward()
                    tot_loss += loss.item()
                for layer, st in collector.finalise().items():
                    store.setdefault(layer, {})[t] = st
                losses[str(t)] = tot_loss / N
                if kind == "train_mix":
                    null_frac[str(t)] = n_null / N
                el = time.time() - t0
                logger.info("[%s] t=%4d (%d/%d) loss=%.4f%s  elapsed %.0fs",
                            mode_name, t, ti + 1, len(ts), losses[str(t)],
                            f" null={n_null}/{N}" if kind == "train_mix" else "", el)
        out_path = store_path(mdir)
        torch.save(store, out_path)
        with open(os.path.join(mdir, "losses.json"), "w") as f:
            json.dump(losses, f)
        if kind == "train_mix":
            with open(os.path.join(mdir, "null_fraction.json"), "w") as f:
                json.dump(null_frac, f)
        logger.info("[%s] store saved: %s  (%d layers x %d timesteps)",
                    mode_name, out_path, len(store), len(ts))
        del store
    logger.info("done -> %s", args.output_dir)


if __name__ == "__main__":
    main()
