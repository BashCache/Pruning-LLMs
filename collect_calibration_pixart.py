"""
collect_calibration_pixart.py
=============================
Collect per-layer, per-timestep diagonal K-FAC statistics for PixArt-Sigma-XL-2-512-MS
(text-to-image), for K-FAC OBD structured pruning (same store format as the DiT pipeline).

Calibration set : --calib_per_dataset (512) seeded image/caption pairs from EACH of
                  MS-COCO (Karpathy train) and Conceptual Captions 3M (2 seeded wds shards),
                  i.e. 1024 pairs.  Nothing is fully downloaded (see data/pixart_data.py).
                  Images: 512 center crop -> SDXL VAE latent (4x64x64).  Captions: T5-XXL,
                  max 300 tokens (PixArt-Sigma's tokenisation); both cached.
Timesteps       : exactly the --num_steps (20) timesteps PixArt-Sigma's DPM-Solver++ scheduler
                  uses at inference (eval_pixart.py uses the same scheduler / step count):
                  [999, 949, ..., 100, 50].
CFG             : every forward is the guided prediction the sampler uses,
                  eps = eps_u + s (eps_c - eps_u), s = --cfg_scale (4.5), uncond = empty prompt "",
                  batch order [uncond, cond] as in PixArtSigmaPipeline; gradients flow through
                  BOTH branches.  Loss = sum over the batch of per-sample mean (eps - target)^2 on
                  the 4 eps channels (the learned-variance channels are ignored, like the sampler).
x_t source      : real (default) : x_t = sqrt(abar_t) x0 + sqrt(1-abar_t) eps with the real
                                   image latent x0, target = eps.  Noise is seeded per
                                   (seed, t, batch).
                  trajectory     : x_t taken from the dense model's own 20-step DPM-Solver++
                                   CFG trajectory (seeded initial noise, captions only); target
                                   eps_t = (x_t - sqrt(abar_t) x0_hat) / sqrt(1-abar_t) with
                                   x0_hat = the trajectory's final sample.
Gradients       : parameters frozen; x_t and the T5 embeddings carry requires_grad so every
                  target Linear (incl. cross-attn k/v) gets its backward hook.

Output (<output_dir>/<x_source>_cfg<s>_steps<n>/):
    kfac_store_diag.pt  = {layer: {t: {diag_A, diag_WAW, diag_G, diag_WtGW}}}
    meta.json           args, timesteps, alpha_bar, SNR, layer shapes, calibration manifest paths
    losses.json         mean calibration loss per timestep

Example:
    python collect_calibration_pixart.py --output_dir /scratch/tris/pixart_prune/kfac
"""

import argparse
import json
import logging
import os
import sys
import time

os.environ.setdefault("HF_HOME", "/scratch/tris/hf_cache")

import torch

# Initialise CUDA BEFORE importing project modules (importing `datasets` first breaks CUDA init here).
try:
    torch.cuda.init()
    torch.zeros(1, device="cuda")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collectors.pixart_collector import PixArtKFACCollector, pixart_layer_names, store_path
from data.pixart_data import (
    PIXART_TRANSFORMER,
    alphas_cumprod,
    cfg_text_batch,
    encode_latents,
    encode_prompts,
    make_scheduler,
    select_cc3m,
    select_coco,
)

logger = logging.getLogger("collect_pixart")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--transformer", default=PIXART_TRANSFORMER)
    p.add_argument("--output_dir", default="/scratch/tris/pixart_prune/kfac")
    p.add_argument("--data_dir", default="/scratch/tris/pixart_prune/data",
                   help="downloaded images, manifests, latent + T5 caches")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"],
                   help="bfloat16 = autocast (stats are fp32); float32 uses TF32 matmuls")
    p.add_argument("--seed", type=int, default=42,
                   help="fixes the dataset selections, VAE posterior noise and diffusion noise")

    g = p.add_argument_group("Calibration data")
    g.add_argument("--datasets", default="coco,cc3m")
    g.add_argument("--calib_per_dataset", type=int, default=512)
    g.add_argument("--cc3m_shards", type=int, default=2, help="seeded CC3M wds shards to stream")
    g.add_argument("--resolution", type=int, default=512)
    g.add_argument("--batch_size", type=int, default=4,
                   help="pairs per step (the CFG forward batch is 2x this)")

    g = p.add_argument_group("Diffusion")
    g.add_argument("--num_steps", type=int, default=20, help="DPM-Solver++ steps (= eval)")
    g.add_argument("--cfg_scale", type=float, default=4.5)
    g.add_argument("--x_source", default="real", choices=["real", "trajectory"])
    p.add_argument("--log_level", default="INFO")
    return p.parse_args()


def build_calib_entries(args):
    entries, manifests = [], {}
    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        if ds == "coco":
            m = select_coco("train", args.calib_per_dataset, args.seed, args.data_dir)
        elif ds == "cc3m":
            m = select_cc3m(args.calib_per_dataset, args.seed, args.data_dir, args.cc3m_shards)
        else:
            raise ValueError(f"unknown calibration dataset {ds!r} (coco | cc3m)")
        manifests[ds] = {"n": len(m["entries"]), "first_ids": [e["id"] for e in m["entries"][:5]]}
        entries += m["entries"]
    return entries, manifests


@torch.no_grad()
def dpm_trajectory(model, sched_steps, x, enc, mask, cfg_scale, amp, device):
    """Dense DPM-Solver++ CFG sampling (PixArtSigmaPipeline loop); returns ([x_t per step], x0)."""
    sched = make_scheduler(sched_steps)
    xs = []
    for t in sched.timesteps:
        xs.append(x.clone())
        tin = torch.full((2 * x.shape[0],), int(t), device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(torch.cat([x, x]), encoder_hidden_states=enc, encoder_attention_mask=mask,
                        timestep=tin, added_cond_kwargs={"resolution": None, "aspect_ratio": None}
                        ).sample.float()
        e_u, e_c = out[:, :4].chunk(2)
        x = sched.step(e_u + cfg_scale * (e_c - e_u), t, x).prev_sample
    return xs, x


def main():
    args = parse_args()
    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp = args.dtype == "bfloat16"
    mode = f"{args.x_source}_cfg{args.cfg_scale:g}_steps{args.num_steps}"
    mdir = os.path.join(args.output_dir, mode)
    os.makedirs(mdir, exist_ok=True)

    # ---- data: selections, T5 embeddings, VAE latents (all cached under data_dir) ----
    entries, manifests = build_calib_entries(args)
    N = len(entries)
    tag = f"calib_{args.datasets.replace(',', '+')}_n{args.calib_per_dataset}_seed{args.seed}"
    txt = encode_prompts([e["caption"] for e in entries],
                         os.path.join(args.data_dir, "cache", f"t5_{tag}.pt"), device=args.device)
    latents = None
    if args.x_source == "real":
        latents = encode_latents(entries, os.path.join(args.data_dir, "cache",
                                                       f"latents_{tag}_r{args.resolution}.pt"),
                                 args.seed, args.device, args.resolution)
    logger.info("calibration: %d pairs %s", N, manifests)

    # ---- model ----
    from diffusers import PixArtTransformer2DModel
    model = PixArtTransformer2DModel.from_pretrained(args.transformer, subfolder="transformer",
                                                     torch_dtype=torch.float32).to(device).eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    layer_names = pixart_layer_names(model)
    lat_hw = args.resolution // 8
    logger.info("model %s: %d target Linear layers", args.transformer, len(layer_names))

    ts = [int(t) for t in make_scheduler(args.num_steps).timesteps]
    abar = alphas_cumprod()
    logger.info("%d DPM-Solver++ timesteps: %s", len(ts), ts)
    mods = dict(model.named_modules())
    meta = {
        "args": vars(args), "mode": mode, "timesteps": ts,
        "alphas_cumprod": [float(abar[t]) for t in ts],
        "snr": [float(abar[t] / (1 - abar[t])) for t in ts],
        "num_samples": N, "calibration_sets": manifests,
        "image_tokens_per_sample": (lat_hw // model.config.patch_size) ** 2,
        "layers": {n: {"in": mods[n].in_features, "out": mods[n].out_features} for n in layer_names},
        "loss": "sum over batch of per-sample mean (cfg_eps - target)^2, eps channels only",
    }

    collector = PixArtKFACCollector(model, layer_names, device)
    loss_sum = {t: 0.0 for t in ts}
    t0 = time.time()
    n_batches = (N + args.batch_size - 1) // args.batch_size
    with collector:
        for bi, s in enumerate(range(0, N, args.batch_size)):
            embs = txt["embeds"][s:s + args.batch_size]
            B = len(embs)
            enc, mask = cfg_text_batch(embs, txt["null"], device)          # (2B, L, 4096), (2B, L)
            collector.set_kv_mask(mask)

            if args.x_source == "real":
                x0 = latents[s:s + B].to(device)
                xts = None
            else:
                g0 = torch.Generator(device=device).manual_seed(args.seed * 1_000_003 + bi + 5_000_000)
                xT = torch.randn((B, 4, lat_hw, lat_hw), generator=g0, device=device)
                collector.enabled = False             # sampling forwards must not enter the stats
                xts, x0 = dpm_trajectory(model, args.num_steps, xT, enc, mask, args.cfg_scale, amp, device)
                collector.enabled = True

            for ti, t in enumerate(ts):
                a = float(abar[t])
                if xts is None:
                    gen = torch.Generator(device=device).manual_seed(args.seed * 1_000_003 + t * 1009 + bi)
                    target = torch.randn(x0.shape, generator=gen, device=device)
                    xt = (a ** 0.5) * x0 + ((1 - a) ** 0.5) * target
                else:
                    xt = xts[ti]
                    target = (xt - (a ** 0.5) * x0) / ((1 - a) ** 0.5)
                collector.set_timestep(t)
                xin = torch.cat([xt, xt]).requires_grad_(True)
                enc_in = enc.detach().clone().requires_grad_(True)
                tin = torch.full((2 * B,), t, device=device, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    out = model(xin, encoder_hidden_states=enc_in, encoder_attention_mask=mask,
                                timestep=tin,
                                added_cond_kwargs={"resolution": None, "aspect_ratio": None}).sample
                e_u, e_c = out.float()[:, :4].chunk(2)
                pred = e_u + args.cfg_scale * (e_c - e_u)
                loss = ((pred - target) ** 2).mean(dim=(1, 2, 3)).sum()
                loss.backward()
                loss_sum[t] += loss.item()
            el = time.time() - t0
            logger.info("[%s] batch %d/%d  loss(t=%d)=%.4f loss(t=%d)=%.4f  elapsed %.0fs eta %.0fs",
                        mode, bi + 1, n_batches, ts[0], loss_sum[ts[0]] / min(N, s + B),
                        ts[-1], loss_sum[ts[-1]] / min(N, s + B), el, el / (bi + 1) * (n_batches - bi - 1))

    store = collector.finalise()
    torch.save(store, store_path(mdir))
    with open(os.path.join(mdir, "losses.json"), "w") as f:
        json.dump({str(t): v / N for t, v in loss_sum.items()}, f, indent=1)
    meta["collect_seconds"] = time.time() - t0
    with open(os.path.join(mdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    logger.info("store saved: %s (%d layers x %d timesteps) in %.0fs", store_path(mdir), len(store),
                len(ts), meta["collect_seconds"])


if __name__ == "__main__":
    main()
