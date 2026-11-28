"""
Recovery fine-tuning data for DiT-XL/2-256: a class-balanced subset of the ImageNet-1k TRAIN
split, VAE-encoded once and cached as latents.

* ``build_train_latents`` : seeded shard order; walk the train parquet shards and keep the first
                            ``per_class`` rows of every class (deterministic given the seed),
                            ADM center-crop 256 -> VAE posterior sample * 0.18215, optionally also
                            the horizontally flipped image (DiT's only augmentation).
                            One chunk file per shard, written atomically, so an interrupted build
                            resumes where it stopped.  Returns fp16 latents + labels on CPU.

The TEST split is never touched here (eval_dit.py uses it as the FID reference).  The 1-per-class
calibration images may also appear in this subset; that's fine for training (only the evaluation
reference has to be kept separate).
"""

import io
import json
import logging
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch

from data.dit_calibration import IMAGENET_REPO, NUM_CLASSES, VAE_SCALE, center_crop_arr

logger = logging.getLogger(__name__)


def _list_shards(train_dir: Optional[str]):
    """(paths, opener).  Local copy if given, else stream from the Hub (gated: needs HF token)."""
    if train_dir:
        import glob
        paths = sorted(glob.glob(os.path.join(train_dir, "data", "train-*.parquet")))
        if not paths:
            raise FileNotFoundError(f"no train-*.parquet under {train_dir}/data")
        return paths, lambda p: open(p, "rb")
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    return sorted(fs.glob(f"{IMAGENET_REPO}/data/train-*.parquet")), lambda p: fs.open(p, "rb")


@torch.no_grad()
def _encode(vae, images, device, batch_size, gen, flip):
    lat, lat_f = [], []
    for i in range(0, len(images), batch_size):
        arr = np.stack([center_crop_arr(im) for im in images[i:i + batch_size]])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(127.5).sub(1.0).to(device)
        lat.append((vae.encode(x).latent_dist.sample(generator=gen) * VAE_SCALE).half().cpu())
        if flip:
            xf = torch.flip(x, dims=[3])
            lat_f.append((vae.encode(xf).latent_dist.sample(generator=gen) * VAE_SCALE).half().cpu())
    return torch.cat(lat), (torch.cat(lat_f) if flip else None)


def build_train_latents(
    cache_dir: str,
    per_class: int,
    seed: int,
    vae_repo: str = "facebook/DiT-XL-2-256",
    device: str = "cuda",
    flip: bool = True,
    batch_size: int = 64,
    train_dir: Optional[str] = None,
    num_classes: int = NUM_CLASSES,
) -> Dict:
    """
    Returns {"latents": (M,4,32,32) fp16, "labels": (M,) long, "num_images": N, "flip": bool}
    with M = N (no flip) or 2N (flipped views appended), N = per_class * num_classes.
    Cache layout: <cache_dir>/meta.json, <cache_dir>/chunks/shard_<idx>.pt
    """
    import pyarrow.parquet as pq
    from PIL import Image

    os.makedirs(os.path.join(cache_dir, "chunks"), exist_ok=True)
    meta_path = os.path.join(cache_dir, "meta.json")
    meta = {"seed": seed, "per_class": per_class, "flip": flip, "vae": vae_repo,
            "num_classes": num_classes, "split": "train"}
    if os.path.exists(meta_path):
        old = json.load(open(meta_path))
        old_cmp = {k: old.get(k) for k in meta}
        if old_cmp != meta:
            raise ValueError(f"{cache_dir} was built with {old_cmp}, requested {meta}; "
                             "use another --data_dir")
    else:
        json.dump(meta, open(meta_path, "w"), indent=1)

    paths, opener = _list_shards(train_dir)
    order = random.Random(seed).sample(range(len(paths)), len(paths))
    counts = np.zeros(num_classes, dtype=np.int64)
    vae = None
    chunks: List[Dict] = []

    for si in order:
        if counts.min() >= per_class:
            break
        cpath = os.path.join(cache_dir, "chunks", f"shard_{si:05d}.pt")
        if os.path.exists(cpath):                       # resume: replay this shard's picks
            ch = torch.load(cpath, map_location="cpu")
            np.add.at(counts, ch["labels"].numpy(), 1)
            chunks.append(ch)
            continue

        path = paths[si]
        with opener(path) as f:
            pf = pq.ParquetFile(f)
            labels = pf.read(columns=["label"]).column("label").to_pylist()
            picks = []
            for row, lab in enumerate(labels):        # first rows of each class, in shard order
                if 0 <= lab < num_classes and counts[lab] < per_class:
                    counts[lab] += 1
                    picks.append(row)
            images, labs = [], []
            if picks:
                starts, s = [], 0
                for g in range(pf.metadata.num_row_groups):
                    starts.append(s)
                    s += pf.metadata.row_group(g).num_rows
                need = defaultdict(list)
                for row in picks:
                    need[max(k for k, st in enumerate(starts) if st <= row)].append(row)
                for g, rows in sorted(need.items()):
                    tbl = pf.read_row_group(g, columns=["image", "label"])
                    col, lcol = tbl.column("image").to_pylist(), tbl.column("label").to_pylist()
                    for row in rows:
                        r = row - starts[g]
                        images.append(Image.open(io.BytesIO(col[r]["bytes"])).convert("RGB"))
                        labs.append(lcol[r])

        if images:
            if vae is None:
                from diffusers import AutoencoderKL
                vae = AutoencoderKL.from_pretrained(vae_repo, subfolder="vae").to(device).eval()
            gen = torch.Generator(device=device).manual_seed(seed * 1_000_003 + si)
            lat, lat_f = _encode(vae, images, device, batch_size, gen, flip)
        else:
            lat = torch.zeros(0, 4, 32, 32, dtype=torch.float16)
            lat_f = lat.clone() if flip else None
        ch = {"latents": lat, "latents_flip": lat_f,
              "labels": torch.tensor(labs, dtype=torch.long), "shard": path, "rows": picks}
        torch.save(ch, cpath + ".tmp")
        os.replace(cpath + ".tmp", cpath)
        chunks.append(ch)
        logger.info("shard %s: +%d images | classes complete %d/%d | min count %d/%d",
                    os.path.basename(path), len(labs), int((counts >= per_class).sum()),
                    num_classes, int(counts.min()), per_class)

    if counts.min() < per_class:
        raise RuntimeError(f"only {int(counts.min())} images for some class after all shards")
    if vae is not None:
        del vae
        torch.cuda.empty_cache()

    lat = torch.cat([c["latents"] for c in chunks])
    lab = torch.cat([c["labels"] for c in chunks])
    n = len(lab)
    if flip:
        lat = torch.cat([lat, torch.cat([c["latents_flip"] for c in chunks])])
        lab = torch.cat([lab, lab])
    logger.info("train latents: %d images (%d per class), %d views, %.2f GB fp16",
                n, per_class, len(lab), lat.numel() * 2 / 1e9)
    return {"latents": lat, "labels": lab, "num_images": n, "flip": flip}
