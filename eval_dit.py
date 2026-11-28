"""
eval_dit.py
===========
FID / Inception Score of pruned DiT-XL/2-256 models (output of prune_dit.py).

Generation : class-conditional, N images (default 10,000), classes balanced (N/1000 per class,
             seeded shuffle), DiT's respaced DDPM sampler with learned-range variance.
             --num_steps (default 250) timesteps taken with the SAME uniform grid / range as
             the K-FAC collection: get_timestep_schedule(250, 'uniform', t_min=0, T=1000)
             = [0, 4, 8, ..., 999].  CFG scale --cfg_scale (default 1.0 = no guidance,
             single forward pass), guidance on the 4 latent eps channels (diffusers' DiTPipeline),
             variance taken from the conditional half.  bfloat16 autocast.
Reference  : N real images sampled (seeded) from the ImageNet-1k TEST split (unlabeled, so used
             only for Inception statistics).  Only the 1-4 parquet shards needed are read;
             statistics are cached in <eval_dir>/ref and reused across runs.
Storage    : everything this script writes goes under --eval_dir (default ./dit_eval):
             ref/ (reference statistics + features) and results/<store_mode>/<run_name>/
             (eval_*.json, eval_*_samples.png).  Nothing is written into the pruned run directories.
Metrics    : FID, Inception Score (10 splits), and improved Precision / Recall (k=3 nearest
             neighbours, Kynkaanniemi et al.), all on torch-fidelity's TF-Inception (the standard
             FID Inception) features.  Precision = fake inside the real manifold; recall =
             real inside the fake manifold.
Seeds      : --seed fixes class order, initial noise and per-step noise (generator per batch =
             f(seed, batch index)), reference sampling and VAE-free metrics.  Keep --batch_size
             fixed for exact reproducibility; every pruned model sees identical noise and labels.
No unpruned/dense model is evaluated here.

Example:
    python eval_dit.py --run_dir ./dit_pruned/train_mix_p0.1/snr_clip_layer_sum_s0.3
"""

import argparse
import json
import logging
import math
import os
import random
import sys
import time

import torch

# Initialise CUDA before importing project modules (importing `datasets` first breaks it here).
try:
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    _CUDA_OK = True
except Exception:
    _CUDA_OK = False

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logger = logging.getLogger("eval_dit")
VAE_SCALE = 0.18215


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run_dir", required=True,
                   help="comma list of pruned run directories (contain pruned_dit.pt)")
    p.add_argument("--device", default="cuda" if _CUDA_OK else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    p.add_argument("--seed", type=int, default=42)

    g = p.add_argument_group("Generation")
    g.add_argument("--num_samples", type=int, default=10000)
    g.add_argument("--batch_size", type=int, default=100,
                   help="images per sampling batch (keep fixed for exact reproducibility)")
    g.add_argument("--num_steps", type=int, default=250)
    g.add_argument("--t_min", type=int, default=0)
    g.add_argument("--total_timesteps", type=int, default=1000)
    g.add_argument("--cfg_scale", type=float, default=1.0,
                   help="classifier-free guidance scale; 1.0 = no guidance (single forward pass)")
    g.add_argument("--vae_model", default="facebook/DiT-XL-2-256")
    g.add_argument("--save_grid", type=int, default=64, help="save a grid of the first N samples (0=off)")

    g = p.add_argument_group("Reference / metrics")
    g.add_argument("--ref_samples", type=int, default=None, help="default: = --num_samples")
    g.add_argument("--eval_dir", default="./dit_eval",
                   help="all evaluation data goes here: <eval_dir>/ref (reference statistics) and "
                        "<eval_dir>/results/<store_mode>/<run_name>/ (metrics JSON + sample grid)")
    g.add_argument("--test_shards_dir", default="/scratch/shruthi/imagenet1k_test",
                   help="local copy of the ImageNet-1k test parquet shards (made by "
                        "download_imagenet_test.py); missing shards are streamed from the Hub")
    g.add_argument("--ref_cache", default=None,
                   help="override for the reference-statistics directory (default <eval_dir>/ref)")
    g.add_argument("--feat_batch", type=int, default=250)
    p.add_argument("--log_level", default="INFO")
    return p.parse_args()


# ======================================================================== #
#  Inception features                                                        #
# ======================================================================== #

def make_extractor(device):
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    return FeatureExtractorInceptionV3("inception-v3-compat", ["2048", "logits_unbiased"]).to(device).eval()


@torch.no_grad()
def inception_features(fe, imgs_u8: torch.Tensor, device):
    """imgs_u8: (B,3,H,W) uint8.  Returns (pool2048 float64 np, logits float64 np)."""
    f, l = fe(imgs_u8.to(device))
    return f.double().cpu().numpy(), l.double().cpu().numpy()


def fid_from_stats(mu1, s1, mu2, s2) -> float:
    from scipy import linalg
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def inception_score(logits: np.ndarray, splits: int = 10):
    p = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    scores = []
    for part in np.array_split(p, splits):
        py = part.mean(0, keepdims=True)
        kl = (part * (np.log(part + 1e-12) - np.log(py + 1e-12))).sum(1).mean()
        scores.append(np.exp(kl))
    return float(np.mean(scores)), float(np.std(scores))


@torch.no_grad()
def precision_recall(real: np.ndarray, fake: np.ndarray, k: int = 3, device="cpu", chunk: int = 1000):
    """
    Improved precision / recall (Kynkaanniemi et al., 2019) on Inception pool features, k=3.
    Each set's manifold = union of balls around its points with radius = distance to the point's
    k-th nearest neighbour inside the same set (self excluded).
      precision = fraction of FAKE points inside the REAL manifold
      recall    = fraction of REAL points inside the FAKE manifold
    """
    R = torch.from_numpy(np.ascontiguousarray(real, dtype=np.float32)).to(device)
    Fk = torch.from_numpy(np.ascontiguousarray(fake, dtype=np.float32)).to(device)
    if min(len(R), len(Fk)) <= k:
        return float("nan"), float("nan")

    def radii(X):
        out = []
        for i in range(0, len(X), chunk):
            d = torch.cdist(X[i:i + chunk], X)
            out.append(d.kthvalue(k + 1, dim=1).values)      # index 0 is the point itself (d=0)
        return torch.cat(out)

    def covered(A, B, rB):
        """fraction of rows of A lying inside any ball (center B[j], radius rB[j])"""
        hit = 0
        for i in range(0, len(A), chunk):
            hit += (torch.cdist(A[i:i + chunk], B) <= rB[None, :]).any(dim=1).sum().item()
        return hit / len(A)

    rR, rF = radii(R), radii(Fk)
    return covered(Fk, R, rR), covered(R, Fk, rF)


# ======================================================================== #
#  Real-image reference (ImageNet-1k test split, seeded, only needed shards) #
# ======================================================================== #

def build_reference(n: int, seed: int, cache_dir: str, fe, device, feat_batch: int, test_dir=None):
    """Returns (mu, sigma, feats[n,2048] float32) of the reference images (cached)."""
    path = os.path.join(cache_dir, f"imagenet_test_n{n}_seed{seed}.npz")
    if os.path.exists(path):
        d = np.load(path)
        if "feats" in d.files:
            logger.info("loaded reference statistics + features: %s", path)
            return d["mu"], d["sigma"], d["feats"]
        logger.warning("%s has no features (needed for precision/recall); rebuilding", path)

    import io
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from PIL import Image
    from data.dit_calibration import center_crop_arr

    fs = HfFileSystem()
    shards = sorted(fs.glob("datasets/ILSVRC/imagenet-1k/data/test-*.parquet"))

    def open_shard(path):
        """Local copy (see download_imagenet_test.py) if present, else stream from the Hub."""
        name = os.path.basename(path)
        for cand in ([os.path.join(test_dir, name), os.path.join(test_dir, "data", name)] if test_dir else []):
            if os.path.exists(cand):
                return open(cand, "rb")
        return fs.open(path, "rb")

    if test_dir:
        n_local = sum(os.path.exists(os.path.join(test_dir, b, os.path.basename(s)))
                      for s in shards for b in ("", "data"))
        logger.info("local test shards in %s: %d/%d (missing ones are streamed from the Hub)",
                    test_dir, n_local, len(shards))
    rng = random.Random(seed)
    order = rng.sample(range(len(shards)), len(shards))
    chosen, rows = [], 0
    for si in order:                                    # seeded shard order until >= n rows
        with open_shard(shards[si]) as f:
            nr = pq.ParquetFile(f).metadata.num_rows
        chosen.append((shards[si], nr)); rows += nr
        if rows >= n:
            break
    pool = [(s, r) for s, nr in chosen for r in range(nr)]
    picks = rng.sample(range(len(pool)), n)             # seeded subset of exactly n
    want = {}
    for k in picks:
        s, r = pool[k]
        want.setdefault(s, set()).add(r)
    logger.info("reference: %d images from %d test shards: %s", n, len(want),
                [os.path.basename(s) for s in want])

    feats, buf = [], []
    def flush():
        if buf:
            x = torch.from_numpy(np.stack(buf)).permute(0, 3, 1, 2).contiguous()
            feats.append(inception_features(fe, x, device)[0]); buf.clear()

    for shard, rowset in want.items():
        with open_shard(shard) as f:
            pf = pq.ParquetFile(f)
            start = 0
            for g in range(pf.metadata.num_row_groups):
                ng = pf.metadata.row_group(g).num_rows
                need = sorted(r - start for r in rowset if start <= r < start + ng)
                if need:
                    col = pf.read_row_group(g, columns=["image"]).column("image").to_pylist()
                    for r in need:
                        im = Image.open(io.BytesIO(col[r]["bytes"])).convert("RGB")
                        buf.append(center_crop_arr(im))
                        if len(buf) >= feat_batch:
                            flush()
                start += ng
        logger.info("  processed %s (%d features so far)", os.path.basename(shard), sum(len(x) for x in feats))
    flush()
    F = np.concatenate(feats)
    assert len(F) == n, (len(F), n)
    mu, sigma = F.mean(0), np.cov(F, rowvar=False)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(path, mu=mu, sigma=sigma, feats=F.astype(np.float32))
    logger.info("saved reference statistics + features: %s", path)
    return mu, sigma, F.astype(np.float32)


# ======================================================================== #
#  Respaced DDPM sampler with learned-range variance (DiT / improved-DDPM)   #
# ======================================================================== #

class RespacedDDPM:
    def __init__(self, timesteps, device, total_timesteps=1000):
        betas = torch.linspace(1e-4, 0.02, total_timesteps, dtype=torch.float64)
        abar_full = torch.cumprod(1 - betas, 0)
        ts = list(timesteps)                                    # ascending original timesteps
        ab = abar_full[ts]
        prev = torch.cat([torch.ones(1, dtype=torch.float64), ab[:-1]])
        b = 1 - ab / prev
        pv = b * (1 - prev) / (1 - ab)
        f = lambda x: x.float().to(device)
        self.ts = ts
        self.log_beta = f(torch.log(b))
        self.log_post = f(torch.log(torch.cat([pv[1:2], pv[1:]])))
        self.coef1 = f(b * prev.sqrt() / (1 - ab))
        self.coef2 = f((1 - prev) * (1 - b).sqrt() / (1 - ab))
        self.rec = f((1 / ab).sqrt())
        self.recm1 = f((1 / ab - 1).sqrt())

    def step(self, i, x, eps, var_raw, gen):
        pred_x0 = self.rec[i] * x - self.recm1[i] * eps            # no clipping (latent space)
        mean = self.coef1[i] * pred_x0 + self.coef2[i] * x
        frac = (var_raw + 1) / 2
        log_var = frac * self.log_beta[i] + (1 - frac) * self.log_post[i]
        if i == 0:
            return mean
        noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
        return mean + torch.exp(0.5 * log_var) * noise


@torch.no_grad()
def sample_batch(model, sched, labels, gen, cfg_scale, null_class, amp, device):
    B = labels.shape[0]
    x = torch.randn((B, 4, 32, 32), generator=gen, device=device)
    use_cfg = cfg_scale != 1.0
    y_in = torch.cat([labels, torch.full_like(labels, null_class)]) if use_cfg else labels
    for i in reversed(range(len(sched.ts))):
        t = torch.full((y_in.shape[0],), sched.ts[i], device=device, dtype=torch.long)
        x_in = torch.cat([x, x]) if use_cfg else x
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(x_in, t, class_labels=y_in).sample.float()
        eps, var = out[:, :4], out[:, 4:]
        if use_cfg:
            e_c, e_u = eps[:B], eps[B:]
            eps = e_u + cfg_scale * (e_c - e_u)
            var = var[:B]
        x = sched.step(i, x, eps, var, gen)
    return x


# ======================================================================== #
#  Main                                                                      #
# ======================================================================== #

def main():
    args = parse_args()
    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    device = torch.device(args.device)
    amp = args.dtype == "bfloat16"
    n_ref = args.ref_samples or args.num_samples

    from data.dit_calibration import get_timestep_schedule
    from diffusers import AutoencoderKL
    from methods.kfac_obd_dit import load_pruned_dit

    ts = get_timestep_schedule(args.num_steps, "uniform", args.t_min, args.total_timesteps)
    logger.info("sampler: %d timesteps in [%d, %d]: %s ... %s | cfg=%g | N=%d | batch=%d | seed=%d",
                len(ts), ts[0], ts[-1], ts[:4], ts[-3:], args.cfg_scale, args.num_samples,
                args.batch_size, args.seed)

    fe = make_extractor(device)
    ref_cache = args.ref_cache or os.path.join(args.eval_dir, "ref")
    mu_r, sig_r, feats_r = build_reference(n_ref, args.seed, ref_cache, fe, device, args.feat_batch,
                                           test_dir=args.test_shards_dir)

    vae = AutoencoderKL.from_pretrained(args.vae_model, subfolder="vae").to(device).eval()
    sched = RespacedDDPM(ts, device, args.total_timesteps)

    # class-balanced labels, seeded shuffle
    labels_all = np.arange(args.num_samples) % 1000
    np.random.RandomState(args.seed).shuffle(labels_all)
    labels_all = torch.from_numpy(labels_all).long()

    for run_dir in [r.strip() for r in args.run_dir.split(",")]:
        t0 = time.time()
        model = load_pruned_dit(run_dir, device="cpu").to(device).eval()
        null_class = model.config.num_embeds_ada_norm
        n_params = sum(p.numel() for p in model.parameters())
        logger.info("[%s] pruned model loaded: %.1fM params (diffusers count)", run_dir, n_params / 1e6)

        feats, logits, grid = [], [], []
        n_batches = math.ceil(args.num_samples / args.batch_size)
        for bi in range(n_batches):
            lab = labels_all[bi * args.batch_size:(bi + 1) * args.batch_size].to(device)
            gen = torch.Generator(device=device).manual_seed(args.seed * 1_000_003 + bi)
            z = sample_batch(model, sched, lab, gen, args.cfg_scale, null_class, amp, device)
            with torch.no_grad():
                img = vae.decode(z / VAE_SCALE).sample
            img = ((img + 1) / 2).clamp(0, 1).mul(255).round().to(torch.uint8)
            if args.save_grid and sum(len(g) for g in grid) < args.save_grid:
                grid.append(img.cpu())
            f, l = inception_features(fe, img, device)
            feats.append(f); logits.append(l)
            el = time.time() - t0
            logger.info("[batch %d/%d] elapsed %.0fs, eta %.0fs", bi + 1, n_batches, el,
                        el / (bi + 1) * (n_batches - bi - 1))
        F = np.concatenate(feats)[:args.num_samples]
        L = np.concatenate(logits)[:args.num_samples]
        mu_g, sig_g = F.mean(0), np.cov(F, rowvar=False)
        fid = fid_from_stats(mu_g, sig_g, mu_r, sig_r)
        is_mean, is_std = inception_score(L)
        prec, rec = precision_recall(feats_r, F, k=3, device=device)

        prune_report = {}
        rp = os.path.join(run_dir, "prune_report.json")
        if os.path.exists(rp):
            r = json.load(open(rp))
            prune_report = {k: r.get(k) for k in ("strategy", "attn_sparsity", "mlp_sparsity",
                                                  "param_reduction_original_equiv", "block_mac_reduction",
                                                  "finetune")}   # finetune: set by finetune_dit.py
        res = {
            "run_dir": run_dir, "fid": fid, "inception_score": is_mean, "inception_score_std": is_std,
            "precision": prec, "recall": rec, "pr_k": 3,
            "num_generated": len(F), "num_reference": n_ref,
            "reference": "ImageNet-1k test split (seeded random subset, unlabeled)",
            "num_steps": len(ts), "timestep_range": [ts[0], ts[-1]], "cfg_scale": args.cfg_scale,
            "seed": args.seed, "batch_size": args.batch_size, "dtype": args.dtype,
            "params_diffusers": n_params, "prune": prune_report,
            "eval_seconds": time.time() - t0,
        }
        tag = f"eval_n{len(F)}_steps{len(ts)}_cfg{args.cfg_scale:g}_seed{args.seed}"
        rd = os.path.normpath(run_dir)
        out_dir = os.path.join(args.eval_dir, "results",
                               os.path.basename(os.path.dirname(rd)), os.path.basename(rd))
        os.makedirs(out_dir, exist_ok=True)
        res["results_dir"] = out_dir
        with open(os.path.join(out_dir, tag + ".json"), "w") as f:
            json.dump(res, f, indent=1)
        if grid:
            from torchvision.utils import save_image
            g = torch.cat(grid)[:args.save_grid].float() / 255
            save_image(g, os.path.join(out_dir, tag + "_samples.png"), nrow=8, padding=1)
        logger.info("[%s] FID = %.3f | IS = %.3f +- %.3f | precision = %.4f | recall = %.4f | N=%d | %.0fs",
                    run_dir, fid, is_mean, is_std, prec, rec, len(F), res["eval_seconds"])
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
