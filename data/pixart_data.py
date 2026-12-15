"""
Data helpers for PixArt-Sigma (text-to-image) pruning: calibration + evaluation sets.

Nothing here downloads a full dataset.  Every selection is seeded and written to a manifest, so
the same --seed always gives the same images / captions.

Calibration (``--calib_per_dataset`` each, default 512):
    MS-COCO  : Karpathy *train* split rows of ``yerevann/coco-karpathy`` (17 MB parquet: captions +
               image URLs).  Seeded permutation, one seeded caption per image, each image fetched
               individually from images.cocodataset.org (falls through to the next permuted row if a
               fetch fails).
    CC3M     : ``pixparse/cc3m-wds`` webdataset.  Only ``--cc3m_shards`` seeded tar shards (~480 MB
               each, ~5k samples, of 576) are downloaded; k seeded samples are kept per shard.
Evaluation (disjoint from calibration):
    MS-COCO  : Karpathy *test* split (5,000 val2014 images), seeded subset + one seeded caption each.
    Flickr30k: Karpathy 1k test split (``nlphuji/flickr_1k_test_image_text_retrieval``, 140 MB zip),
               seeded subset + one seeded caption each.

Images are stored as the original JPEG files under <data_root>/<set>/images/.  Text is encoded
once with PixArt-Sigma's T5-XXL encoder and cached WITHOUT padding (valid tokens only):
padding is masked out in PixArt's cross attention, so re-padding with zeros + mask at batch time
gives exactly the pipeline's result while keeping the cache small.
"""

import io
import json
import logging
import os
import random
import tarfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

logger = logging.getLogger(__name__)

PIXART_TRANSFORMER = "PixArt-alpha/PixArt-Sigma-XL-2-512-MS"
PIXART_PIPE = "PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers"   # vae / T5 / tokenizer / scheduler
MAX_SEQ_LEN = 300                                                 # PixArt-Sigma's T5 length

COCO_REPO = "yerevann/coco-karpathy"
CC3M_REPO = "pixparse/cc3m-wds"
SHAREGPT4V_REPO = "Lin-Chen/ShareGPT4V"
SHAREGPT4V_FILE = "sharegpt4v_instruct_gpt4-vision_cap100k.json"
FLICKR_REPO = "nlphuji/flickr_1k_test_image_text_retrieval"


# ======================================================================== #
#  Small I/O helpers                                                         #
# ======================================================================== #

def _fetch(url: str, path: str, retries: int = 3, timeout: float = 30.0) -> bool:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    tmp = path + ".part"
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                f.write(r.read())
            from PIL import Image
            Image.open(tmp).verify()
            os.replace(tmp, path)
            return True
        except Exception as e:                                       # noqa: BLE001
            logger.debug("fetch %s failed (%d/%d): %s", url, k + 1, retries, e)
            time.sleep(1.0 + k)
    if os.path.exists(tmp):
        os.remove(tmp)
    return False


def _save_manifest(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def _load_manifest(path: str, **expect) -> Optional[Dict]:
    if not os.path.exists(path):
        return None
    m = json.load(open(path))
    if all(m.get(k) == v for k, v in expect.items()) and all(
            e.get("synthetic") or os.path.exists(e["image"]) for e in m["entries"]):
        logger.info("using cached manifest %s (%d entries)", path, len(m["entries"]))
        return m
    logger.warning("manifest %s does not match %s (or images missing); rebuilding", path, expect)
    return None


def _coco_rows(split: str) -> List[Dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(COCO_REPO, f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
    return pq.read_table(p, columns=["filename", "cocoid", "sentences", "url"]).to_pylist()


# ======================================================================== #
#  Selections (each returns a manifest {"entries": [{image, caption, ...}], ...})   #
# ======================================================================== #

def select_coco(split: str, n: Optional[int], seed: int, out_dir: str, workers: int = 16) -> Dict:
    """Seeded n images (None = all) of a Karpathy split, one seeded caption each; downloads images."""
    tag = f"coco_{split}_n{n if n else 'all'}_seed{seed}"
    mpath = os.path.join(out_dir, tag, "manifest.json")
    m = _load_manifest(mpath, seed=seed, n=n, split=split)
    if m:
        return m
    rows = _coco_rows(split)
    rng = random.Random(seed)
    order = rng.sample(range(len(rows)), len(rows))
    cap_choice = {i: rng.randrange(len(rows[i]["sentences"])) for i in order}   # fixed per row
    want = len(rows) if n is None else n
    img_dir = os.path.join(out_dir, tag, "images")
    os.makedirs(img_dir, exist_ok=True)

    entries, pos, failed = [], 0, 0
    with ThreadPoolExecutor(workers) as ex:
        while len(entries) < want and pos < len(order):
            chunk = order[pos:pos + (want - len(entries))]
            pos += len(chunk)
            paths = [os.path.join(img_dir, rows[i]["filename"]) for i in chunk]
            ok = list(ex.map(_fetch, [rows[i]["url"] for i in chunk], paths))
            for i, p, good in zip(chunk, paths, ok):
                if not good:
                    failed += 1
                    continue
                r = rows[i]
                entries.append({"id": f"coco_{r['cocoid']}", "image": p,
                                "caption": r["sentences"][cap_choice[i]].strip(),
                                "all_captions": [s.strip() for s in r["sentences"]]})
            logger.info("[coco %s] %d/%d images (%d failed fetches)", split, len(entries), want, failed)
    if len(entries) < want:
        raise RuntimeError(f"only {len(entries)}/{want} COCO {split} images could be fetched")
    m = {"dataset": "coco_karpathy", "split": split, "seed": seed, "n": n, "entries": entries,
         "failed_fetches": failed}
    _save_manifest(mpath, m)
    return m


def select_cc3m(n: int, seed: int, out_dir: str, n_shards: int = 2) -> Dict:
    """Seeded n samples from n_shards seeded CC3M wds shards (only those shards are downloaded)."""
    tag = f"cc3m_train_n{n}_seed{seed}_shards{n_shards}"
    mpath = os.path.join(out_dir, tag, "manifest.json")
    m = _load_manifest(mpath, seed=seed, n=n)
    if m:
        return m
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    info = json.load(fs.open(f"datasets/{CC3M_REPO}/_info.json"))["splits"]["train"]
    rng = random.Random(seed)
    shard_ids = sorted(rng.sample(range(len(info["filenames"])), n_shards))
    per = [n // n_shards + (1 if k < n % n_shards else 0) for k in range(n_shards)]
    img_dir = os.path.join(out_dir, tag, "images")
    os.makedirs(img_dir, exist_ok=True)

    entries = []
    for sid, k in zip(shard_ids, per):
        name = info["filenames"][sid]
        t0 = time.time()
        keys, data = _stream_cc3m(fs, f"datasets/{CC3M_REPO}/{name}")
        valid = [kk for kk in keys if ".jpg" in data[kk] and ".txt" in data[kk]]
        pick = sorted(rng.sample(range(len(valid)), k))
        for i in pick:
            kk = valid[i]
            p = os.path.join(img_dir, f"{os.path.splitext(name)[0]}_{os.path.basename(kk)}.jpg")
            with open(p, "wb") as fo:
                fo.write(data[kk][".jpg"])
            entries.append({"id": f"cc3m_{os.path.basename(kk)}", "image": p,
                            "caption": data[kk][".txt"].decode("utf-8").strip(), "shard": name})
        logger.info("[cc3m] shard %s: %d valid samples, kept %d (%.0fs)", name, len(valid), k,
                    time.time() - t0)
        del data
    m = {"dataset": "cc3m", "split": "train", "seed": seed, "n": n,
         "shards": [info["filenames"][s] for s in shard_ids], "entries": entries}
    _save_manifest(mpath, m)
    return m


def select_sharegpt4v(n: Optional[int], seed: int, out_dir: str, exclude_coco: bool = True) -> Dict:
    """
    Seeded n dense GPT-4V captions from Lin-Chen/ShareGPT4V (no images downloaded; latents are
    synthesized by the dense teacher model in data/pixart_train_data.py).  Excludes coco/ rows by
    default to guarantee zero overlap with COCO Karpathy test.
    """
    tag = f"sharegpt4v_n{n if n else 'all'}_seed{seed}"
    mpath = os.path.join(out_dir, tag, "manifest.json")
    m = _load_manifest(mpath, seed=seed, n=n, exclude_coco=exclude_coco)
    if m:
        return m
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(SHAREGPT4V_REPO, SHAREGPT4V_FILE, repo_type="dataset")
    rows = json.load(open(p))
    pool = []
    for idx, r in enumerate(rows):
        img = r.get("image", "")
        if exclude_coco and img.startswith("coco/"):
            continue
        cap = next((c["value"].strip() for c in r.get("conversations", [])
                    if c.get("from") == "gpt" and c.get("value", "").strip()), None)
        if cap:
            pool.append((idx, img, cap))
    want = len(pool) if n is None else n
    if want > len(pool):
        raise ValueError(f"requested {want} ShareGPT4V entries, only {len(pool)} available")
    rng = random.Random(seed)
    chosen = rng.sample(pool, want)
    entries = [{"id": f"sgpt4v_{idx}", "caption": cap, "source": img.split("/")[0], "synthetic": True}
               for idx, img, cap in chosen]
    m = {"dataset": "sharegpt4v", "split": "train", "seed": seed, "n": n,
         "exclude_coco": exclude_coco, "entries": entries}
    _save_manifest(mpath, m)
    logger.info("[sharegpt4v] selected %d/%d dense captions (exclude_coco=%s)", len(entries), len(pool),
                exclude_coco)
    return m


def _stream_cc3m(fs, path: str):
    """Read one wds tar (downloaded once into the HF cache); returns (keys, {key: {ext: bytes}})."""
    from huggingface_hub import hf_hub_download
    local = hf_hub_download(CC3M_REPO, os.path.basename(path), repo_type="dataset")
    keys, data = [], {}
    with tarfile.open(local, mode="r") as tf:
        for mem in tf:
            if not mem.isfile():
                continue
            key, ext = os.path.splitext(mem.name)
            if ext not in (".jpg", ".txt"):
                continue
            if key not in data:
                data[key] = {}
                keys.append(key)
            data[key][ext] = tf.extractfile(mem).read()
    return keys, data


def select_flickr_test(n: Optional[int], seed: int, out_dir: str) -> Dict:
    """Seeded n images (None = all 1000) of the Flickr30k Karpathy 1k test split, 1 seeded caption each."""
    tag = f"flickr30k_test_n{n if n else 'all'}_seed{seed}"
    mpath = os.path.join(out_dir, tag, "manifest.json")
    m = _load_manifest(mpath, seed=seed, n=n)
    if m:
        return m
    import csv
    from huggingface_hub import hf_hub_download
    csv_p = hf_hub_download(FLICKR_REPO, "test_1k_flickr.csv", repo_type="dataset")
    zip_p = hf_hub_download(FLICKR_REPO, "images_flickr_1k_test.zip", repo_type="dataset")
    img_root = os.path.join(out_dir, "flickr30k_1k_test_images")
    if not os.path.isdir(img_root) or len(os.listdir(img_root)) < 1000:
        logger.info("extracting %s -> %s", zip_p, img_root)
        os.makedirs(img_root, exist_ok=True)
        with zipfile.ZipFile(zip_p) as z:
            for info in z.infolist():
                if info.filename.lower().endswith(".jpg"):
                    with z.open(info) as src, open(os.path.join(img_root, os.path.basename(info.filename)), "wb") as dst:
                        dst.write(src.read())
    rows = list(csv.DictReader(open(csv_p)))
    rng = random.Random(seed)
    order = rng.sample(range(len(rows)), len(rows) if n is None else n)
    entries = []
    for i in order:
        caps = [c.strip() for c in json.loads(rows[i]["raw"])]
        entries.append({"id": f"flickr_{os.path.splitext(rows[i]['filename'])[0]}",
                        "image": os.path.join(img_root, rows[i]["filename"]),
                        "caption": caps[rng.randrange(len(caps))], "all_captions": caps})
    m = {"dataset": "flickr30k_karpathy", "split": "test", "seed": seed, "n": n, "entries": entries}
    _save_manifest(mpath, m)
    return m


def select_eval_set(name: str, n: Optional[int], seed: int, out_dir: str) -> Dict:
    if name == "coco":
        return select_coco("test", n, seed, out_dir)
    if name == "flickr30k":
        return select_flickr_test(n, seed, out_dir)
    raise ValueError(f"unknown eval dataset {name!r} (coco | flickr30k)")


# ======================================================================== #
#  Images -> 512 center crop -> SDXL-VAE latents                             #
# ======================================================================== #

def load_image_512(path: str, size: int = 512) -> np.ndarray:
    """(size,size,3) uint8, ADM-style resize + center crop (same as the DiT pipeline)."""
    from PIL import Image
    from data.dit_calibration import center_crop_arr
    return center_crop_arr(Image.open(path).convert("RGB"), size)


@torch.no_grad()
def encode_latents(entries: Sequence[Dict], cache_path: str, seed: int, device: str = "cuda",
                   size: int = 512, batch_size: int = 16) -> torch.Tensor:
    """(N,4,size/8,size/8) float32 cpu, scaled by the VAE scaling factor; cached."""
    ids = [e["id"] for e in entries]
    if os.path.exists(cache_path):
        d = torch.load(cache_path, map_location="cpu")
        if d.get("ids") == ids and d.get("seed") == seed:
            logger.info("loaded cached latents %s %s", cache_path, tuple(d["latents"].shape))
            return d["latents"]
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(PIXART_PIPE, subfolder="vae").to(device).eval()
    sf = vae.config.scaling_factor
    gen = torch.Generator(device=device).manual_seed(seed)          # posterior sampling noise
    out = []
    for i in range(0, len(entries), batch_size):
        arr = np.stack([load_image_512(e["image"], size) for e in entries[i:i + batch_size]])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(127.5).sub(1.0).to(device)
        out.append((vae.encode(x).latent_dist.sample(generator=gen) * sf).float().cpu())
    del vae
    torch.cuda.empty_cache()
    lat = torch.cat(out)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save({"latents": lat, "ids": ids, "seed": seed, "scaling_factor": sf}, cache_path)
    logger.info("saved latents %s %s", cache_path, tuple(lat.shape))
    return lat


# ======================================================================== #
#  T5 text embeddings (cached, unpadded)                                     #
# ======================================================================== #

@torch.no_grad()
def encode_prompts(prompts: Sequence[str], cache_path: str, device: str = "cuda",
                   batch_size: int = 32, clean_caption: bool = False) -> Dict:
    """
    Returns {"embeds": [L_i x 4096 bf16 tensors], "prompts": [...], "null": L_0 x 4096} where the
    null entry is the embedding of the empty negative prompt "" (PixArt-Sigma's default).
    Tokenisation = PixArtSigmaPipeline's (max_length 300, truncation, add_special_tokens).
    """
    prompts = list(prompts)
    if os.path.exists(cache_path):
        d = torch.load(cache_path, map_location="cpu")
        if d.get("prompts") == prompts and d.get("clean_caption") == clean_caption:
            logger.info("loaded cached T5 embeddings %s (%d prompts)", cache_path, len(prompts))
            return d
    from transformers import AutoTokenizer, T5EncoderModel
    tok = AutoTokenizer.from_pretrained(PIXART_PIPE, subfolder="tokenizer")
    enc = T5EncoderModel.from_pretrained(PIXART_PIPE, subfolder="text_encoder",
                                         torch_dtype=torch.bfloat16).to(device).eval()
    texts = prompts
    if clean_caption:            # pipeline's optional caption cleaning (needs bs4 + ftfy)
        from diffusers import PixArtSigmaPipeline
        cleaner = PixArtSigmaPipeline.__new__(PixArtSigmaPipeline)
        texts = [cleaner._clean_caption(t) for t in prompts]

    def run(batch):
        t = tok(batch, padding="max_length", max_length=MAX_SEQ_LEN, truncation=True,
                add_special_tokens=True, return_tensors="pt")
        ids, mask = t.input_ids.to(device), t.attention_mask.to(device)
        h = enc(ids, attention_mask=mask)[0]
        return [h[i, :int(mask[i].sum())].to(torch.bfloat16).cpu() for i in range(len(batch))]

    embeds = []
    for i in range(0, len(texts), batch_size):
        embeds += run(texts[i:i + batch_size])
        if (i // batch_size) % 20 == 0:
            logger.info("T5: %d/%d prompts", min(i + batch_size, len(texts)), len(texts))
    null = run([""])[0]
    del enc
    torch.cuda.empty_cache()
    d = {"embeds": embeds, "prompts": prompts, "null": null, "clean_caption": clean_caption,
         "max_length": MAX_SEQ_LEN}
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(d, cache_path)
    logger.info("saved T5 embeddings %s (%d prompts, mean %.1f tokens)", cache_path, len(prompts),
                float(np.mean([e.shape[0] for e in embeds])))
    return d


def pad_embeds(embs: Sequence[torch.Tensor], device, dtype=torch.float32, length: Optional[int] = None):
    """Zero-pad a list of (L_i, D) to (B, L, D) + (B, L) mask, L = max L_i (or `length`)."""
    L = length or max(e.shape[0] for e in embs)
    D = embs[0].shape[1]
    x = torch.zeros(len(embs), L, D, dtype=dtype)
    m = torch.zeros(len(embs), L, dtype=torch.long)
    for i, e in enumerate(embs):
        x[i, :e.shape[0]] = e.to(dtype)
        m[i, :e.shape[0]] = 1
    return x.to(device), m.to(device)


def cfg_text_batch(embs: Sequence[torch.Tensor], null: torch.Tensor, device, dtype=torch.float32):
    """PixArt pipeline CFG order: [uncond..., cond...], both padded to one common length."""
    L = max(max(e.shape[0] for e in embs), null.shape[0])
    return pad_embeds([null] * len(embs) + list(embs), device, dtype, L)


# ======================================================================== #
#  Scheduler / timesteps                                                     #
# ======================================================================== #

def make_scheduler(num_steps: int):
    """PixArt-Sigma's DPM-Solver++ (2M) scheduler with `num_steps` inference timesteps set."""
    from diffusers import DPMSolverMultistepScheduler
    s = DPMSolverMultistepScheduler.from_pretrained(PIXART_PIPE, subfolder="scheduler")
    s.set_timesteps(num_steps)
    return s


def sampler_timesteps(num_steps: int) -> List[int]:
    return [int(t) for t in make_scheduler(num_steps).timesteps]


def alphas_cumprod() -> torch.Tensor:
    return make_scheduler(1).alphas_cumprod.double()
