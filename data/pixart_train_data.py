"""
Recovery fine-tuning data for PixArt-Sigma-512: real image/caption pairs (MS-COCO Karpathy TRAIN,
CC3M train) and/or dense captions (ShareGPT4V) with clean latents synthesized by the dense
teacher model, cached once in chunks and shared across runs.

* ``build_train_set`` : ``per_dataset`` seeded pairs from each source dataset:
                        - ``coco`` / ``cc3m`` : 512 center crop -> SDXL-VAE posterior sample *
                          scaling_factor, optionally also the horizontally flipped image.
                        - ``sharegpt4v`` : dense GPT-4V captions (non-COCO rows), clean latents x0
                          synthesized directly in latent space by the dense PixArt-Sigma teacher
                          (DPM-Solver++ + CFG; not horizontally flipped).
                        Latents are cached in atomic chunk files so an interrupted build resumes.
                        Captions are T5-encoded once (unpadded, see data.pixart_data.encode_prompts).

The evaluation sets (COCO Karpathy *test*, Flickr30k Karpathy test) are never touched.
"""

import json
import logging
import math
import os
from typing import Dict, Optional

import numpy as np
import torch

from data.pixart_data import (
    PIXART_PIPE,
    PIXART_TRANSFORMER,
    cfg_text_batch,
    encode_prompts,
    load_image_512,
    make_scheduler,
    select_cc3m,
    select_coco,
    select_sharegpt4v,
)

logger = logging.getLogger(__name__)


@torch.no_grad()
def _encode_chunk(vae, entries, device, batch_size, gen, flip, size):
    sf = vae.config.scaling_factor
    lat, lat_f = [], []
    for i in range(0, len(entries), batch_size):
        arr = np.stack([load_image_512(e["image"], size) for e in entries[i:i + batch_size]])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(127.5).sub(1.0).to(device)
        lat.append((vae.encode(x).latent_dist.sample(generator=gen) * sf).half().cpu())
        if flip:
            xf = torch.flip(x, dims=[3])
            lat_f.append((vae.encode(xf).latent_dist.sample(generator=gen) * sf).half().cpu())
    return torch.cat(lat), (torch.cat(lat_f) if flip else None)


@torch.no_grad()
def _synthesize_chunk(teacher, embs, null, device, batch_size, seed_base, num_steps, cfg_scale,
                      resolution):
    """Generate clean x0 latents (N, 4, h, w) fp16 cpu with the dense teacher (DPM-Solver++ CFG)."""
    hw = resolution // 8
    amp = torch.device(device).type == "cuda"
    out = []
    for i in range(0, len(embs), batch_size):
        sub = embs[i:i + batch_size]
        B = len(sub)
        enc, mask = cfg_text_batch(sub, null, device, dtype=torch.bfloat16 if amp else torch.float32)
        sched = make_scheduler(num_steps)
        gen = torch.Generator(device=device).manual_seed(seed_base + i)
        x = torch.randn((B, 4, hw, hw), generator=gen, device=device) * sched.init_noise_sigma
        for t in sched.timesteps:
            tin = torch.full((2 * B,), int(t), device=device, dtype=torch.long)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
                pred = teacher(torch.cat([x, x]), encoder_hidden_states=enc,
                               encoder_attention_mask=mask, timestep=tin,
                               added_cond_kwargs={"resolution": None, "aspect_ratio": None}).sample
            e_u, e_c = pred.float()[:, :4].chunk(2)
            x = sched.step(e_u + cfg_scale * (e_c - e_u), t, x).prev_sample
        out.append(x.half().cpu())
    return torch.cat(out)


def build_train_set(
    cache_dir: str,
    image_dir: str,
    per_dataset: int,
    data_seed: int = 0,
    datasets=("coco", "sharegpt4v"),
    flip: bool = True,
    device: str = "cuda",
    batch_size: int = 32,
    resolution: int = 512,
    cc3m_shards: Optional[int] = None,
    chunk: int = 500,
    teacher_model: str = PIXART_TRANSFORMER,
    teacher_steps: int = 20,
    teacher_cfg: float = 4.5,
    synth_batch: int = 16,
) -> Dict:
    """
    Returns {"latents": (V,4,h,w) fp16 cpu, "text_idx": (V,) long (index into embeds),
             "embeds": [L_i x 4096 bf16], "null": (1 x 4096), "num_images": N, "per_dataset": {...}}
    Real-image datasets contribute flipped views when `flip=True`; synthetic teacher-generated
    entries are kept unflipped so spatial captions remain valid.
    """
    os.makedirs(cache_dir, exist_ok=True)
    entries, counts = [], {}
    for ds in datasets:
        if ds == "coco":
            m = select_coco("train", per_dataset, data_seed, image_dir, workers=32)
        elif ds == "cc3m":
            m = select_cc3m(per_dataset, data_seed, image_dir,
                            cc3m_shards or max(1, math.ceil(per_dataset / 4000)))
        elif ds == "sharegpt4v":
            m = select_sharegpt4v(per_dataset, data_seed, image_dir)
        else:
            raise ValueError(f"unknown training dataset {ds!r} (coco | cc3m | sharegpt4v)")
        counts[ds] = len(m["entries"])
        entries += m["entries"]
    N = len(entries)
    with open(os.path.join(cache_dir, "manifest.json"), "w") as f:
        json.dump({"per_dataset": counts, "data_seed": data_seed, "flip": flip,
                   "entries": [{"id": e["id"], "caption": e["caption"],
                                "synthetic": bool(e.get("synthetic"))} for e in entries]}, f)

    txt = encode_prompts([e["caption"] for e in entries], os.path.join(cache_dir, "t5.pt"),
                         device=device)

    vae = None
    teacher = None
    amp = torch.device(device).type == "cuda"
    lat, flip_lats, flip_tix = [], [], []
    for ci, s in enumerate(range(0, N, chunk)):
        path = os.path.join(cache_dir, f"latents_{ci:04d}.pt")
        sub_entries = entries[s:s + chunk]
        ids = [e["id"] for e in sub_entries]
        has_synth = any(e.get("synthetic") for e in sub_entries)
        t_meta = (teacher_model, teacher_steps, teacher_cfg) if has_synth else None
        if os.path.exists(path):
            d = torch.load(path, map_location="cpu")
            if (d.get("ids") == ids and d.get("flip") == flip
                    and d.get("resolution", resolution) == resolution
                    and d.get("teacher") == t_meta):
                lat.append(d["lat"])
                if d["lat_f"] is not None:
                    flip_lats.append(d["lat_f"])
                    flip_tix.append(s + d["flip_rel_idx"])
                continue

        real_idx = [k for k, e in enumerate(sub_entries) if not e.get("synthetic")]
        synth_idx = [k for k, e in enumerate(sub_entries) if e.get("synthetic")]
        hw = resolution // 8
        a = torch.empty((len(sub_entries), 4, hw, hw), dtype=torch.float16)
        b, f_rel = None, None

        if real_idx:
            if vae is None:
                from diffusers import AutoencoderKL
                vae = AutoencoderKL.from_pretrained(PIXART_PIPE, subfolder="vae").to(device).eval()
            gen = torch.Generator(device=device).manual_seed(data_seed * 1_000_003 + ci)
            ra, rb = _encode_chunk(vae, [sub_entries[k] for k in real_idx], device, batch_size, gen,
                                   flip, resolution)
            a[real_idx] = ra
            if flip:
                b = rb
                f_rel = torch.tensor(real_idx, dtype=torch.long)

        if synth_idx:
            if teacher is None:
                from diffusers import PixArtTransformer2DModel
                teacher = PixArtTransformer2DModel.from_pretrained(
                    teacher_model, subfolder="transformer",
                    torch_dtype=torch.bfloat16 if amp else torch.float32).to(device).eval()
            sa = _synthesize_chunk(
                teacher, [txt["embeds"][s + k] for k in synth_idx], txt["null"], device,
                synth_batch, data_seed * 1_000_003 + s, teacher_steps, teacher_cfg, resolution)
            a[synth_idx] = sa

        torch.save({"ids": ids, "flip": flip, "resolution": resolution, "teacher": t_meta,
                    "lat": a, "lat_f": b, "flip_rel_idx": f_rel}, path + ".tmp")
        os.replace(path + ".tmp", path)
        lat.append(a)
        if b is not None:
            flip_lats.append(b)
            flip_tix.append(s + f_rel)
        logger.info("prepared latents %d/%d (%d real, %d synth) -> %s",
                    min(s + chunk, N), N, len(real_idx), len(synth_idx), path)

    if vae is not None:
        del vae
        torch.cuda.empty_cache()
    if teacher is not None:
        del teacher
        torch.cuda.empty_cache()

    latents = torch.cat(lat)
    text_idx = torch.arange(N)
    if flip_lats:
        latents = torch.cat([latents] + flip_lats)
        text_idx = torch.cat([text_idx] + flip_tix)
    logger.info("training set: %d entries (%s), %d views, latents %s", N, counts, len(latents),
                tuple(latents.shape))
    return {"latents": latents, "text_idx": text_idx, "embeds": txt["embeds"], "null": txt["null"],
            "num_images": N, "per_dataset": counts}
