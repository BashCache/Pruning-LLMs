"""
eval_pixart.py
==============
Text-to-image evaluation of pruned (prune_pixart.py) or dense PixArt-Sigma-XL-2-512-MS models.

Eval sets   : --eval_sets coco,flickr30k
                coco      : MS-COCO Karpathy test split (5k val2014 images; --coco_n, default all 5000)
                flickr30k : Flickr30k Karpathy 1k test split (--flickr_n, default all 1000)
              Seeded image subset + ONE seeded caption per image (data/pixart_data.py); disjoint
              from the calibration data (COCO Karpathy *train*, CC3M train).
Generation  : PixArt-Sigma's DPM-Solver++ (2M, the pipeline default scheduler), --num_steps 20
              (same timesteps as the calibration), CFG --cfg_scale 4.0 with the empty negative
              prompt, 512x512, the PixArtSigmaPipeline denoising loop re-implemented with cached
              T5 embeddings (T5 is never loaded during generation).  bfloat16 autocast; the SDXL
              VAE decodes in float32.  Initial noise per batch = f(--seed, batch index), so keep
              --batch_size fixed: every model then sees identical prompts and noise.
Metrics     : FID vs the eval set's real images (512 center crop), Inception Score, improved
              precision/recall (k=3) -- all on torch-fidelity's TF-Inception features (same code
              as eval_dit.py) -- and CLIP score (100 * cos(image, caption), clamped at 0;
              openai/clip-vit-large-patch14).  Note FID on 5k / 1k images is biased upward
              vs the usual COCO-30k FID; compare models only at equal N.
Storage     : <eval_dir>/ref/ (reference Inception features), <eval_dir>/results/<store_mode>/
              <run_name>/<set>/eval_*.json (+ sample grid; --save_images for every PNG).

Examples:
    python eval_pixart.py --dense
    python eval_pixart.py --run_dir /scratch/tris/pixart_prune/pruned/real_cfg4.5_steps20/uniform_layer_sum_s0.2
"""

import argparse
import json
import logging
import math
import os
import sys
import time

os.environ.setdefault("HF_HOME", "/scratch/tris/hf_cache")

import torch

try:
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    _CUDA_OK = True
except Exception:
    _CUDA_OK = False

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.pixart_data import (
    PIXART_PIPE,
    PIXART_TRANSFORMER,
    cfg_text_batch,
    encode_prompts,
    load_image_512,
    make_scheduler,
    select_eval_set,
)
from eval_dit import fid_from_stats, inception_features, inception_score, make_extractor, precision_recall

logger = logging.getLogger("eval_pixart")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run_dir", help="comma list of pruned run directories (contain pruned_pixart.pt)")
    src.add_argument("--dense", action="store_true", help="evaluate the unpruned --transformer")
    p.add_argument("--transformer", default=PIXART_TRANSFORMER)
    p.add_argument("--device", default="cuda" if _CUDA_OK else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    p.add_argument("--seed", type=int, default=42)

    g = p.add_argument_group("Data")
    g.add_argument("--eval_sets", default="coco,flickr30k")
    g.add_argument("--coco_n", type=int, default=None, help="default: all 5000 Karpathy test images")
    g.add_argument("--flickr_n", type=int, default=None, help="default: all 1000 Karpathy test images")
    g.add_argument("--data_dir", default="/scratch/tris/pixart_prune/data")

    g = p.add_argument_group("Generation")
    g.add_argument("--num_steps", type=int, default=20)
    g.add_argument("--cfg_scale", type=float, default=4.0)
    g.add_argument("--resolution", type=int, default=512)
    g.add_argument("--batch_size", type=int, default=16, help="keep fixed for exact reproducibility")
    g.add_argument("--vae_chunk", type=int, default=8)
    g.add_argument("--save_grid", type=int, default=64)
    g.add_argument("--save_images", action="store_true", help="also write every generated PNG")

    g = p.add_argument_group("Metrics")
    g.add_argument("--eval_dir", default="/scratch/tris/pixart_prune/eval")
    g.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    g.add_argument("--feat_batch", type=int, default=100)
    p.add_argument("--log_level", default="INFO")
    return p.parse_args()


# ======================================================================== #
#  Metrics helpers                                                           #
# ======================================================================== #

class ClipScorer:
    def __init__(self, name, device):
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(name)
        self.device = device

    @torch.no_grad()
    def __call__(self, imgs_u8: torch.Tensor, captions):
        inp = self.proc(text=list(captions), images=list(imgs_u8.permute(0, 2, 3, 1).cpu().numpy()),
                        return_tensors="pt", padding=True, truncation=True, max_length=77)
        inp = {k: v.to(self.device) for k, v in inp.items()}
        i = self.model.get_image_features(pixel_values=inp["pixel_values"])
        t = self.model.get_text_features(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])
        i = getattr(i, "pooler_output", i)
        t = getattr(t, "pooler_output", t)
        cos = torch.nn.functional.cosine_similarity(i.float(), t.float(), dim=-1)
        return (100.0 * cos.clamp(min=0)).cpu().numpy()


def build_reference(name, manifest, args, fe, device):
    n = len(manifest["entries"])
    path = os.path.join(args.eval_dir, "ref", f"{name}_n{n}_seed{args.seed}_r{args.resolution}.npz")
    if os.path.exists(path):
        logger.info("loaded reference features %s", path)
        return np.load(path)["feats"]
    feats, buf = [], []
    for k, e in enumerate(manifest["entries"]):
        buf.append(load_image_512(e["image"], args.resolution))
        if len(buf) == args.feat_batch or k == n - 1:
            x = torch.from_numpy(np.stack(buf)).permute(0, 3, 1, 2).contiguous()
            feats.append(inception_features(fe, x, device)[0])
            buf.clear()
    F = np.concatenate(feats).astype(np.float32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, feats=F)
    logger.info("saved reference features %s (%d)", path, len(F))
    return F


# ======================================================================== #
#  Sampling (PixArtSigmaPipeline loop with cached embeddings)                #
# ======================================================================== #

@torch.no_grad()
def sample_batch(model, embs, null, gen, args, device, amp):
    B, hw = len(embs), args.resolution // 8
    enc, mask = cfg_text_batch(embs, null, device)
    sched = make_scheduler(args.num_steps)
    x = torch.randn((B, 4, hw, hw), generator=gen, device=device) * sched.init_noise_sigma
    for t in sched.timesteps:
        tin = torch.full((2 * B,), int(t), device=device, dtype=torch.long)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(torch.cat([x, x]), encoder_hidden_states=enc, encoder_attention_mask=mask,
                        timestep=tin, added_cond_kwargs={"resolution": None, "aspect_ratio": None}).sample
        e_u, e_c = out.float()[:, :4].chunk(2)
        x = sched.step(e_u + args.cfg_scale * (e_c - e_u), t, x).prev_sample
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
    torch.backends.cuda.matmul.allow_tf32 = True

    sets = [s.strip() for s in args.eval_sets.split(",") if s.strip()]
    data = {}
    for name in sets:          # selections + T5 embeddings first (T5 is freed before generation)
        m = select_eval_set(name, args.coco_n if name == "coco" else args.flickr_n, args.seed, args.data_dir)
        n = len(m["entries"])
        txt = encode_prompts([e["caption"] for e in m["entries"]],
                             os.path.join(args.data_dir, "cache", f"t5_eval_{name}_n{n}_seed{args.seed}.pt"),
                             device=args.device)
        data[name] = (m, txt)

    fe = make_extractor(device)
    refs = {name: build_reference(name, data[name][0], args, fe, device) for name in sets}
    clip = ClipScorer(args.clip_model, device)

    from diffusers import AutoencoderKL, PixArtTransformer2DModel
    from methods.kfac_obd_pixart import load_pruned_pixart
    vae = AutoencoderKL.from_pretrained(PIXART_PIPE, subfolder="vae").to(device).eval()
    sf = vae.config.scaling_factor
    ts = [int(t) for t in make_scheduler(args.num_steps).timesteps]
    logger.info("DPM-Solver++ %d steps %s | cfg=%g | batch=%d | seed=%d | sets=%s", len(ts), ts,
                args.cfg_scale, args.batch_size, args.seed,
                {k: len(v[0]["entries"]) for k, v in data.items()})

    targets = ["dense"] if args.dense else [r.strip() for r in args.run_dir.split(",")]
    for run_dir in targets:
        if args.dense:
            model = PixArtTransformer2DModel.from_pretrained(args.transformer, subfolder="transformer",
                                                             torch_dtype=torch.float32).to(device).eval()
            label = f"dense:{args.transformer}"
            out_root = os.path.join(args.eval_dir, "results", "dense", os.path.basename(args.transformer))
        else:
            model = load_pruned_pixart(run_dir, device=device)
            label = run_dir
            rd = os.path.normpath(run_dir)
            out_root = os.path.join(args.eval_dir, "results", os.path.basename(os.path.dirname(rd)),
                                    os.path.basename(rd))
        n_params = sum(p.numel() for p in model.parameters())
        logger.info("[%s] %.1fM params", label, n_params / 1e6)
        prune_report = {}
        rp = None if args.dense else os.path.join(run_dir, "prune_report.json")
        if rp and os.path.exists(rp):
            r = json.load(open(rp))
            prune_report = {k: r.get(k) for k in ("strategy", "self_attn_sparsity", "cross_attn_sparsity",
                                                  "mlp_sparsity", "param_reduction", "block_mac_reduction",
                                                  "finetune")}

        for name in sets:
            m, txt = data[name]
            entries, N = m["entries"], len(m["entries"])
            out_dir = os.path.join(out_root, name)
            os.makedirs(out_dir, exist_ok=True)
            tag = f"eval_{name}_n{N}_steps{args.num_steps}_cfg{args.cfg_scale:g}_seed{args.seed}"
            img_dir = os.path.join(out_dir, tag + "_images")
            if args.save_images:
                os.makedirs(img_dir, exist_ok=True)
            feats, logits, clips, grid = [], [], [], []
            t0 = time.time()
            nb = math.ceil(N / args.batch_size)
            for bi in range(nb):
                sl = slice(bi * args.batch_size, (bi + 1) * args.batch_size)
                gen = torch.Generator(device=device).manual_seed(args.seed * 1_000_003 + bi)
                z = sample_batch(model, txt["embeds"][sl], txt["null"], gen, args, device, amp)
                with torch.no_grad():
                    img = torch.cat([vae.decode(zc / sf).sample for zc in z.split(args.vae_chunk)])
                img = ((img.float() + 1) / 2).clamp(0, 1).mul(255).round().to(torch.uint8)
                f, l = inception_features(fe, img, device)
                feats.append(f); logits.append(l)
                clips.append(clip(img, [e["caption"] for e in entries[sl]]))
                if args.save_grid and sum(len(g) for g in grid) < args.save_grid:
                    grid.append(img.cpu())
                if args.save_images:
                    from PIL import Image
                    for e, im in zip(entries[sl], img.permute(0, 2, 3, 1).cpu().numpy()):
                        Image.fromarray(im).save(os.path.join(img_dir, e["id"] + ".png"))
                el = time.time() - t0
                if bi % 10 == 0 or bi == nb - 1:
                    logger.info("[%s|%s] batch %d/%d elapsed %.0fs eta %.0fs", os.path.basename(label), name,
                                bi + 1, nb, el, el / (bi + 1) * (nb - bi - 1))
            F, L, C = np.concatenate(feats), np.concatenate(logits), np.concatenate(clips)
            R = refs[name]
            fid = fid_from_stats(F.mean(0), np.cov(F, rowvar=False), R.mean(0), np.cov(R, rowvar=False))
            is_m, is_s = inception_score(L)
            prec, rec = precision_recall(R, F, k=3, device=device)
            res = {
                "run_dir": label, "eval_set": name, "fid": fid, "clip_score": float(C.mean()),
                "clip_score_std": float(C.std()), "inception_score": is_m, "inception_score_std": is_s,
                "precision": prec, "recall": rec, "pr_k": 3, "num_generated": len(F), "num_reference": len(R),
                "clip_model": args.clip_model, "sampler": "dpmsolver++(2M)", "num_steps": args.num_steps,
                "timesteps": ts, "cfg_scale": args.cfg_scale, "resolution": args.resolution,
                "seed": args.seed, "batch_size": args.batch_size, "dtype": args.dtype,
                "params": n_params, "prune": prune_report, "eval_seconds": time.time() - t0,
            }
            with open(os.path.join(out_dir, tag + ".json"), "w") as fo:
                json.dump(res, fo, indent=1)
            if grid:
                from torchvision.utils import save_image
                save_image(torch.cat(grid)[:args.save_grid].float() / 255,
                           os.path.join(out_dir, tag + "_samples.png"), nrow=8, padding=1)
            logger.info("[%s|%s] FID=%.3f CLIP=%.3f IS=%.3f P=%.4f R=%.4f N=%d (%.0fs) -> %s",
                        os.path.basename(label), name, fid, res["clip_score"], is_m, prec, rec, len(F),
                        res["eval_seconds"], out_dir)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
