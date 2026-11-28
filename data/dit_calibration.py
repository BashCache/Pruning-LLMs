"""
Calibration data + diffusion helpers for DiT-XL/2-256 (class-conditional, ImageNet).

* ``select_one_per_class``   : seeded, 1 random ImageNet-1k *train* image per class, WITHOUT
                               downloading ImageNet.  The HF parquet shards are class-shuffled
                               (one shard holds ~987/1000 classes), so we read only the label
                               column of a few seeded-random shards, pick one row per class, then
                               fetch just the row groups that contain the picks.
* ``build_calibration_latents`` : preprocess (ADM center-crop 256) -> VAE encode -> cache to disk.
* ``get_timestep_schedule``  : uniform(linear) / quadratic / log spacing over [t_min, T-1].
* ``load_alphas_cumprod``    : DDPM alpha-bar (linear betas 1e-4..0.02), for q-sampling and SNR.
"""

import io
import json
import logging
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

IMAGENET_REPO = "datasets/ILSVRC/imagenet-1k"
NUM_CLASSES = 1000
IMAGE_SIZE = 256
VAE_SCALE = 0.18215


# ======================================================================== #
#  Timestep schedule / noise schedule                                        #
# ======================================================================== #

def get_timestep_schedule(
    num_timesteps: int,
    strategy: str = "uniform",
    t_min: int = 0,
    total_timesteps: int = 1000,
) -> List[int]:
    """Integer DDPM timesteps in [t_min, total_timesteps-1], ascending, unique."""
    lo, hi = float(t_min), float(total_timesteps - 1)
    u = np.linspace(0.0, 1.0, num_timesteps)
    if strategy in ("uniform", "linear"):
        f = u
    elif strategy == "quadratic":          # denser at small t (high SNR)
        f = u ** 2
    elif strategy == "log":                # denser at small t, log-spaced
        f = np.log1p(u * (np.e ** 3 - 1)) / 3.0
    else:
        raise ValueError(f"unknown timestep strategy {strategy!r}")
    ts = np.unique(np.round(lo + f * (hi - lo)).astype(int))
    return [int(t) for t in ts]


def load_alphas_cumprod(total_timesteps: int = 1000, beta_start: float = 1e-4,
                        beta_end: float = 0.02) -> torch.Tensor:
    """DiT's schedule: linear betas, float64 cumprod (matches DDPMScheduler 'linear')."""
    betas = torch.linspace(beta_start, beta_end, total_timesteps, dtype=torch.float64)
    return torch.cumprod(1.0 - betas, dim=0)


def snr_of(alphas_cumprod: torch.Tensor, t: int) -> float:
    a = float(alphas_cumprod[t])
    return a / (1.0 - a)


# ======================================================================== #
#  1 image per class, no full download                                       #
# ======================================================================== #

def select_one_per_class(
    seed: int,
    num_classes: int = NUM_CLASSES,
    max_shards: int = 8,
) -> List[Dict]:
    """
    Return a manifest (sorted by class) of one randomly chosen train image per class:
        [{"class": c, "shard": "<parquet path>", "row": <row in shard>}, ...]
    Deterministic given `seed`.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    shards = sorted(fs.glob(f"{IMAGENET_REPO}/data/train-*.parquet"))
    rng = random.Random(seed)
    order = rng.sample(range(len(shards)), len(shards))      # seeded shard order

    cands: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
    used = 0
    for si in order:
        path = shards[si]
        with fs.open(path, "rb") as f:
            labels = pq.ParquetFile(f).read(columns=["label"]).column("label").to_pylist()
        for row, lab in enumerate(labels):
            if 0 <= lab < num_classes:
                cands[lab].append((path, row))
        used += 1
        logger.info("scanned labels of shard %s (%d/%d classes covered)",
                    os.path.basename(path), len(cands), num_classes)
        if len(cands) == num_classes and used >= 1:
            break
        if used >= max_shards:
            break
    missing = [c for c in range(num_classes) if c not in cands]
    if missing:
        raise RuntimeError(f"{len(missing)} classes not found in {used} shards; raise max_shards")

    manifest = []
    for c in range(num_classes):
        path, row = rng.choice(cands[c])      # cands order is deterministic
        manifest.append({"class": c, "shard": path, "row": row})
    return manifest


def fetch_images(manifest: List[Dict]) -> List["PIL.Image.Image"]:
    """Fetch only the row groups that contain the manifest rows."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from PIL import Image

    fs = HfFileSystem()
    by_shard: Dict[str, List[int]] = defaultdict(list)
    for i, m in enumerate(manifest):
        by_shard[m["shard"]].append(i)

    images: List[Optional["Image.Image"]] = [None] * len(manifest)
    for shard, idxs in by_shard.items():
        with fs.open(shard, "rb") as f:
            pf = pq.ParquetFile(f)
            starts, s = [], 0
            for g in range(pf.metadata.num_row_groups):
                starts.append(s)
                s += pf.metadata.row_group(g).num_rows
            need: Dict[int, List[int]] = defaultdict(list)
            for i in idxs:
                row = manifest[i]["row"]
                g = max(k for k, st in enumerate(starts) if st <= row)
                need[g].append(i)
            for g, items in sorted(need.items()):
                tbl = pf.read_row_group(g, columns=["image", "label"])
                col = tbl.column("image").to_pylist()
                labs = tbl.column("label").to_pylist()
                for i in items:
                    r = manifest[i]["row"] - starts[g]
                    assert labs[r] == manifest[i]["class"], "manifest/label mismatch"
                    images[i] = Image.open(io.BytesIO(col[r]["bytes"])).convert("RGB")
            logger.info("fetched %d images from %s", len(idxs), os.path.basename(shard))
    return images  # type: ignore


def center_crop_arr(pil_image, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """ADM / DiT preprocessing."""
    from PIL import Image
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    cy = (arr.shape[0] - image_size) // 2
    cx = (arr.shape[1] - image_size) // 2
    return arr[cy:cy + image_size, cx:cx + image_size]


@torch.no_grad()
def build_calibration_latents(
    seed: int,
    cache_path: str,
    vae_repo: str = "facebook/DiT-XL-2-256",
    device: str = "cuda",
    num_classes: int = NUM_CLASSES,
    max_shards: int = 8,
    batch_size: int = 32,
) -> Dict:
    """
    Returns {"latents": (N,4,32,32) float32 cpu, "labels": (N,) long, "manifest": [...], "seed": seed}.
    Cached at `cache_path` (keyed on seed by the caller); reused if it exists.
    """
    if os.path.exists(cache_path):
        d = torch.load(cache_path, map_location="cpu")
        if d.get("seed") == seed and len(d["labels"]) == num_classes:
            logger.info("loaded cached calibration latents: %s", cache_path)
            return d
        logger.warning("cache %s does not match seed/num_classes; rebuilding", cache_path)

    from diffusers import AutoencoderKL

    manifest = select_one_per_class(seed, num_classes, max_shards)
    images = fetch_images(manifest)

    vae = AutoencoderKL.from_pretrained(vae_repo, subfolder="vae").to(device).eval()
    gen = torch.Generator(device=device).manual_seed(seed)      # posterior sampling noise
    lat = []
    for i in range(0, len(images), batch_size):
        arr = np.stack([center_crop_arr(im) for im in images[i:i + batch_size]])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(127.5).sub(1.0).to(device)
        z = vae.encode(x).latent_dist.sample(generator=gen) * VAE_SCALE
        lat.append(z.float().cpu())
    del vae
    torch.cuda.empty_cache()

    out = {
        "latents": torch.cat(lat),
        "labels": torch.tensor([m["class"] for m in manifest], dtype=torch.long),
        "manifest": manifest,
        "seed": seed,
    }
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    torch.save(out, cache_path)
    with open(os.path.splitext(cache_path)[0] + "_manifest.json", "w") as f:
        json.dump({"seed": seed, "manifest": manifest}, f)
    logger.info("saved calibration latents: %s %s", cache_path, tuple(out["latents"].shape))
    return out
