"""
eval_dit.py
===========
FID / Inception Score of pruned DiT-XL/2-256 models (output of prune_dit.py).

Generation : class-conditional, N images (default 10,000), classes balanced (N/1000 per class,
             seeded shuffle), DiT's respaced DDPM sampler with learned-range variance
             (--sampler ddpm, default) or deterministic/stochastic DDIM (--sampler ddim,
             --ddim_eta 0.0).
             --num_steps (default 250) timesteps taken with the SAME uniform grid / range as
             the K-FAC collection: get_timestep_schedule(250, 'uniform', t_min=0, T=1000)
             = [0, 4, 8, ..., 999].  CFG scale --cfg_scale (default 1.0 = no guidance,
             single forward pass), guidance on the 4 latent eps channels (diffusers' DiTPipeline),
             variance taken from the conditional half (DDPM).  bfloat16 autocast.
Reference  : Either (a) N real images sampled (seeded) from the ImageNet-1k TEST split
             (--ref_source imagenet_test, default), cached in <eval_dir>/ref; or
             (b) ADM's ImageNet-256 reference batch VIRTUAL_imagenet256_labeled.npz
             (--ref_source adm, auto-downloaded if missing), using its precomputed mu/sigma
             for FID and its 10k reference images (arr_0) for Precision/Recall.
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
Pass --dense instead of --run_dir to evaluate the unpruned base model.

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
ADM_REF_URL = (
    "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/"
    "ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz"
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run_dir",
                     help="comma list of pruned run directories (contain pruned_dit.pt)")
    src.add_argument("--dense", action="store_true",
                     help="evaluate the unpruned base --vae_model DiT-XL/2-256 instead of a pruned run")
    p.add_argument("--device", default="cuda" if _CUDA_OK else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    p.add_argument("--seed", type=int, default=42)

    g = p.add_argument_group("Generation")
    g.add_argument("--num_samples", type=int, default=10000)
    g.add_argument("--vae_chunk", type=int, default=25,
                   help="images per VAE decode call (memory only; does not change samples)")
    g.add_argument("--batch_size", type=int, default=100,
                   help="images per sampling batch (keep fixed for exact reproducibility)")
    g.add_argument("--num_steps", type=int, default=250)
    g.add_argument("--sampler", default="ddpm", choices=["ddpm", "ddim"],
                   help="sampling algorithm: respaced DDPM (learned variance) or DDIM")
    g.add_argument("--ddim_eta", type=float, default=0.0,
                   help="DDIM stochasticity eta (0.0 = deterministic ODE; only for --sampler ddim)")
    g.add_argument("--t_min", type=int, default=0)
    g.add_argument("--total_timesteps", type=int, default=1000)
    g.add_argument("--cfg_scale", type=float, default=1.0,
                   help="classifier-free guidance scale; 1.0 = no guidance (single forward pass)")
    g.add_argument("--vae_model", default="facebook/DiT-XL-2-256")
    g.add_argument("--save_grid", type=int, default=64, help="save a grid of the first N samples (0=off)")

    g = p.add_argument_group("Reference / metrics")
    g.add_argument("--ref_source", default="imagenet_test", choices=["imagenet_test", "adm"],
                   help="reference statistics source: 'imagenet_test' (10k/50k test split) or "
                        "'adm' (VIRTUAL_imagenet256_labeled.npz)")
    g.add_argument("--adm_ref", default=None,
                   help="path to ADM VIRTUAL_imagenet256_labeled.npz "
                        "(default <ref_cache>/VIRTUAL_imagenet256_labeled.npz; auto-downloaded if missing)")
    g.add_argument("--ref_samples", type=int, default=None, help="default: = --num_samples (imagenet_test only)")
    g.add_argument("--eval_dir", default="./dit_eval",
                   help="all evaluation data goes here: <eval_dir>/ref (reference statistics) and "
                        "<eval_dir>/results/<store_mode>/<run_name>/ (metrics JSON + sample grid)")
    g.add_argument("--test_shards_dir", default="/scratch/shruthi/imagenet1k_test",
                   help="local copy of the ImageNet-1k test parquet shards (made by "
                        "download_imagenet_test.py); missing shards are streamed from the Hub")
    g.add_argument("--ref_cache", default=None,
                   help="override for the reference-statistics directory (default <eval_dir>/ref)")
    g.add_argument("--feat_batch", type=int, default=250)

    g = p.add_argument_group("Weights & Biases (optional)")
    g.add_argument("--wandb", action="store_true",
                   help="log metrics + sample grid to W&B; a model made by finetune_dit.py --wandb "
                        "is attached to its training run, anything else gets its own eval run")
    g.add_argument("--wandb_project", default="dit-recovery")
    g.add_argument("--wandb_entity", default=None)
    g.add_argument("--wandb_mode", default="online", choices=["online", "offline"])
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


def build_adm_reference(adm_path: str, cache_dir: str, fe, device, feat_batch: int):
    """Load ADM's VIRTUAL_imagenet256_labeled.npz (downloading if missing) and cache TF-Inception
    features for precision/recall."""
    if not os.path.exists(adm_path):
        import urllib.request
        os.makedirs(os.path.dirname(os.path.abspath(adm_path)), exist_ok=True)
        tmp = adm_path + ".tmp"
        logger.info("downloading ADM reference batch -> %s", adm_path)
        urllib.request.urlretrieve(ADM_REF_URL, tmp)
        os.replace(tmp, adm_path)

    logger.info("loading ADM reference batch: %s", adm_path)
    d = np.load(adm_path)
    has_stats = "mu" in d.files and "sigma" in d.files
    mu = d["mu"] if has_stats else None
    sigma = d["sigma"] if has_stats else None

    feats_cache = os.path.join(cache_dir, "adm_imagenet256_feats.npz")
    feats = None
    if os.path.exists(feats_cache):
        fc = np.load(feats_cache)
        if "feats" in fc.files:
            feats = fc["feats"]
            logger.info("loaded cached ADM reference features: %s (%d)", feats_cache, len(feats))

    if feats is None and "arr_0" in d.files:
        arr = d["arr_0"]
        logger.info("extracting Inception features for ADM arr_0 (%d images)...", len(arr))
        chunks = []
        for i in range(0, len(arr), feat_batch):
            x = torch.from_numpy(np.ascontiguousarray(arr[i:i + feat_batch])).permute(0, 3, 1, 2).contiguous()
            chunks.append(inception_features(fe, x, device)[0])
        feats = np.concatenate(chunks).astype(np.float32)
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(feats_cache, feats=feats)
        logger.info("saved ADM reference features: %s", feats_cache)

    if not has_stats:
        if feats is None:
            raise ValueError(f"{adm_path} contains neither mu/sigma nor arr_0")
        mu, sigma = feats.mean(0), np.cov(feats, rowvar=False)
    return mu, sigma, feats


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
#  Respaced DDPM / DDIM samplers (DiT / improved-DDPM linear-beta schedule)  #
# ======================================================================== #

def _respaced_abars(timesteps, total_timesteps=1000):
    betas = torch.linspace(1e-4, 0.02, total_timesteps, dtype=torch.float64)
    abar_full = torch.cumprod(1 - betas, 0)
    ts = list(timesteps)                                    # ascending original timesteps
    ab = abar_full[ts]
    prev = torch.cat([torch.ones(1, dtype=torch.float64), ab[:-1]])
    return ts, ab, prev


class RespacedDDPM:
    def __init__(self, timesteps, device, total_timesteps=1000):
        ts, ab, prev = _respaced_abars(timesteps, total_timesteps)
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


class RespacedDDIM:
    """Respaced DDIM sampler (Song et al., 2020); eta=0.0 is the deterministic probability-flow ODE."""

    def __init__(self, timesteps, device, total_timesteps=1000, eta=0.0):
        ts, ab, prev = _respaced_abars(timesteps, total_timesteps)
        sigma = eta * torch.sqrt((1 - prev) / (1 - ab) * (1 - ab / prev))
        f = lambda x: x.float().to(device)
        self.ts = ts
        self.eta = eta
        self.rec = f((1 / ab).sqrt())
        self.recm1 = f((1 / ab - 1).sqrt())
        self.sqrt_prev = f(prev.sqrt())
        self.dir_coef = f(torch.clamp(1 - prev - sigma ** 2, min=0.0).sqrt())
        self.sigma = f(sigma)

    def step(self, i, x, eps, var_raw, gen):
        del var_raw
        pred_x0 = self.rec[i] * x - self.recm1[i] * eps            # no clipping (latent space)
        mean = self.sqrt_prev[i] * pred_x0 + self.dir_coef[i] * eps
        if i == 0 or self.eta == 0.0:
            return mean
        noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
        return mean + self.sigma[i] * noise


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

def log_wandb(args, run_dir, res, grid_path):
    """Attach eval metrics to the fine-tuning W&B run (found via <..>_work/wandb_id.txt next to
    an exported <..>_step<K>[_raw] dir); otherwise start a separate eval run."""
    import re
    import wandb
    m = re.match(r"(.*)_step(\d+)(_raw)?$", run_dir)
    id_path = m and os.path.join(m.group(1) + "_work", "wandb_id.txt")
    prefix = "eval" + (f"_step{m.group(2)}{m.group(3) or ''}" if m else "")
    if id_path and os.path.exists(id_path):
        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, mode=args.wandb_mode,
                         id=open(id_path).read().strip(), resume="allow", dir=os.path.dirname(id_path))
    else:
        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, mode=args.wandb_mode,
                         name=os.path.basename(run_dir) + "__eval", job_type="eval",
                         dir=os.path.dirname(grid_path or res["results_dir"] + "/x"),
                         config={k: v for k, v in res.items() if k not in ("fid", "inception_score",
                                 "inception_score_std", "precision", "recall")})
    metrics = {f"{prefix}/{k}": res[k] for k in ("fid", "inception_score", "inception_score_std",
                                                 "precision", "recall", "num_generated")}
    run.summary.update(metrics)
    if grid_path and os.path.exists(grid_path):
        run.log({f"{prefix}/samples": wandb.Image(grid_path)})
    run.finish()


def main():
    args = parse_args()
    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    device = torch.device(args.device)
    amp = args.dtype == "bfloat16"
    n_ref = args.ref_samples or args.num_samples

    from data.dit_calibration import get_timestep_schedule
    from diffusers import AutoencoderKL, DiTTransformer2DModel
    from methods.kfac_obd_dit import load_pruned_dit

    ts = get_timestep_schedule(args.num_steps, "uniform", args.t_min, args.total_timesteps)
    sampler_desc = args.sampler if args.sampler == "ddpm" else f"ddim(eta={args.ddim_eta:g})"
    logger.info("sampler: %s | %d timesteps in [%d, %d]: %s ... %s | cfg=%g | N=%d | batch=%d | seed=%d | ref=%s",
                sampler_desc, len(ts), ts[0], ts[-1], ts[:4], ts[-3:], args.cfg_scale, args.num_samples,
                args.batch_size, args.seed, args.ref_source)

    fe = make_extractor(device)
    ref_cache = args.ref_cache or os.path.join(args.eval_dir, "ref")
    if args.ref_source == "adm":
        adm_path = args.adm_ref or os.path.join(ref_cache, "VIRTUAL_imagenet256_labeled.npz")
        mu_r, sig_r, feats_r = build_adm_reference(adm_path, ref_cache, fe, device, args.feat_batch)
        n_ref = len(feats_r) if feats_r is not None else None
        ref_desc = f"ADM ({os.path.basename(adm_path)})"
    else:
        mu_r, sig_r, feats_r = build_reference(n_ref, args.seed, ref_cache, fe, device, args.feat_batch,
                                               test_dir=args.test_shards_dir)
        ref_desc = "ImageNet-1k test split (seeded random subset, unlabeled)"

    vae = AutoencoderKL.from_pretrained(args.vae_model, subfolder="vae").to(device).eval()
    if args.sampler == "ddim":
        sched = RespacedDDIM(ts, device, args.total_timesteps, eta=args.ddim_eta)
    else:
        sched = RespacedDDPM(ts, device, args.total_timesteps)

    # class-balanced labels, seeded shuffle
    labels_all = np.arange(args.num_samples) % 1000
    np.random.RandomState(args.seed).shuffle(labels_all)
    labels_all = torch.from_numpy(labels_all).long()

    targets = ["dense"] if args.dense else [r.strip() for r in args.run_dir.split(",")]
    for run_dir in targets:
        t0 = time.time()
        if args.dense:
            model = DiTTransformer2DModel.from_pretrained(args.vae_model, subfolder="transformer").to(device).eval()
            label_tag = f"dense:{args.vae_model}"
        else:
            model = load_pruned_dit(run_dir, device="cpu").to(device).eval()
            label_tag = run_dir
        null_class = model.config.num_embeds_ada_norm
        n_params = sum(p.numel() for p in model.parameters())
        logger.info("[%s] model loaded: %.1fM params (diffusers count)", label_tag, n_params / 1e6)

        feats, logits, grid = [], [], []
        n_batches = math.ceil(args.num_samples / args.batch_size)
        for bi in range(n_batches):
            lab = labels_all[bi * args.batch_size:(bi + 1) * args.batch_size].to(device)
            gen = torch.Generator(device=device).manual_seed(args.seed * 1_000_003 + bi)
            z = sample_batch(model, sched, lab, gen, args.cfg_scale, null_class, amp, device)
            with torch.no_grad():
                # decode in chunks: a full 100-image VAE decode needs ~6 GB at once; the
                # result is identical (decode is deterministic), only peak memory changes
                img = torch.cat([vae.decode(zc / VAE_SCALE).sample
                                 for zc in z.split(args.vae_chunk)])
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
        prec, rec = (precision_recall(feats_r, F, k=3, device=device)
                     if feats_r is not None else (float("nan"), float("nan")))

        prune_report = {}
        rp = None if args.dense else os.path.join(run_dir, "prune_report.json")
        if rp and os.path.exists(rp):
            r = json.load(open(rp))
            prune_report = {k: r.get(k) for k in ("strategy", "attn_sparsity", "mlp_sparsity",
                                                  "param_reduction_original_equiv", "block_mac_reduction",
                                                  "finetune")}   # finetune: set by finetune_dit.py
        res = {
            "run_dir": label_tag, "fid": fid, "inception_score": is_mean, "inception_score_std": is_std,
            "precision": prec, "recall": rec, "pr_k": 3,
            "num_generated": len(F), "num_reference": n_ref,
            "ref_source": args.ref_source,
            "reference": ref_desc,
            "sampler": args.sampler, "ddim_eta": args.ddim_eta if args.sampler == "ddim" else None,
            "num_steps": len(ts), "timestep_range": [ts[0], ts[-1]], "cfg_scale": args.cfg_scale,
            "seed": args.seed, "batch_size": args.batch_size, "dtype": args.dtype,
            "params_diffusers": n_params, "prune": prune_report,
            "eval_seconds": time.time() - t0,
        }
        s_tag = "" if args.sampler == "ddpm" else (
            "_ddim" + (f"_eta{args.ddim_eta:g}" if args.ddim_eta != 0.0 else "")
        )
        r_tag = "_adm" if args.ref_source == "adm" else ""
        tag = f"eval_n{len(F)}_steps{len(ts)}{s_tag}_cfg{args.cfg_scale:g}{r_tag}_seed{args.seed}"
        if args.dense:
            rd = "dense"
            out_dir = os.path.join(args.eval_dir, "results", "dense", os.path.basename(args.vae_model))
        else:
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
        if args.wandb:
            log_wandb(args, rd, res, os.path.join(out_dir, tag + "_samples.png") if grid else None)
        logger.info("[%s] FID = %.3f | IS = %.3f +- %.3f | precision = %.4f | recall = %.4f | N=%d | %.0fs",
                    label_tag, fid, is_mean, is_std, prec, rec, len(F), res["eval_seconds"])
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
