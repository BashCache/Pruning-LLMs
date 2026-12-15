"""
finetune_pixart.py
==================
Recovery fine-tuning of pruned PixArt-Sigma-XL-2-512-MS models (output of prune_pixart.py), so
every pruning strategy / sparsity can be reported before AND after recovery under an identical
budget.  Same recipe and command line as finetune_dit.py; only the data and conditioning differ.

Data       : --per_class seeded pairs from EACH dataset in --datasets (default coco,sharegpt4v):
             - coco / cc3m: 512 center crop -> SDXL-VAE latents + T5 embeddings, cached once in
               --data_dir and shared by every run (data/pixart_train_data.py).  Horizontal flips
               are stored as extra views unless --no_flip.
             - sharegpt4v: dense GPT-4V captions (non-COCO rows) with clean latents x0
               synthesized by the dense teacher (--model, DPM-Solver++ CFG) directly in latent
               space (kept unflipped so spatial captions stay valid).
             The evaluation sets (COCO Karpathy test, Flickr30k test) are never used.
Objective  : PixArt's own training loss (improved-DDPM "hybrid", learn_sigma=True), same code as
             finetune_dit.py:
               L_task = MSE(eps_pred, eps)  over the 4 latent channels  + L_vb (unless --no_vb)
             L_vb trains the 4 learned-variance channels with the mean held fixed.  eval_pixart.py's
             DPM-Solver does not use them, but keeping L_vb keeps the model consistent with how it
             was trained (and usable with variance-based samplers); --no_vb drops it.
             t ~ Uniform{0..999}; the caption is replaced by the empty-prompt T5 embedding (the
             sampler's negative prompt) with prob --label_dropout (0.1, as in PixArt) so
             classifier-free guidance keeps working.
Distill    : optional, off by default (--kd_alpha 0).  L = task_weight * L_task + a * MSE(student_eps, teacher_eps)
             over the 4 eps output channels, teacher = unpruned PixArt on the same (x_t, t, caption).
             Set --task_weight 0 --kd_alpha 1.0 for pure output KD.
Training   : updates all remaining weights (T5 and VAE are not loaded during training), AdamW
             (constant lr, wd 0), bf16 autocast with fp32 master weights, grad accumulation to
             --global_batch, grad clipping, EMA with warm-up decay min(--ema_decay, (1+k)/(10+k))
             (--no_ema: plain fine-tuning, the trained weights are exported).
Pruned     : structurally removed heads / channels are absent; any weight exactly zero at load time
             is frozen at zero (gradient masked, mask re-applied after every step).
Fairness   : data subset, seed, steps, batch, lr and loss are identical for every run; noise /
             timesteps / caption dropout for step k come from a generator seeded with f(seed, k).
Control    : --dense fine-tunes the unpruned model with the same recipe.

Output (eval_pixart.py loads these directly; nothing is written into the pruned run directory):
    <output_dir>/<store_mode>/<run_name>__<ft_tag>_step<K>/   pruned_pixart.pt, pruned_state_dict.pt,
                                                               prune_report.json (+ "finetune" info)
    <output_dir>/<store_mode>/<run_name>__<ft_tag>_work/      train_state.pt, train_log.jsonl,
                                                               wandb_id.txt, finetune_report.json
    with ft_tag = ft_{task|kd<a>}_n<per_class>_bs<global_batch>_lr<lr>_seed<seed>.

Example:
    python finetune_pixart.py \
        --run_dir /scratch/tris/pixart_prune/pruned/real_cfg4.5_steps20/uniform_layer_sum_s0.2 \
        --steps 5000 --save_steps 1000,2500,5000 --grad_checkpointing
    python eval_pixart.py --run_dir \
        /scratch/tris/pixart_prune/finetuned/real_cfg4.5_steps20/uniform_layer_sum_s0.2__ft_task_n10000_bs64_lr2e-05_seed0_step5000
"""

import argparse
import copy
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

import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.pixart_data import PIXART_TRANSFORMER, pad_embeds
from finetune_dit import DiffusionLoss, ema_update, init_wandb

logger = logging.getLogger("finetune_pixart")
ADDED_COND = {"resolution": None, "aspect_ratio": None}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run_dir", help="pruned run directory (contains pruned_pixart.pt)")
    src.add_argument("--dense", action="store_true",
                     help="control: fine-tune the unpruned --model with the same recipe")
    p.add_argument("--model", default=PIXART_TRANSFORMER,
                   help="base transformer (teacher for --kd_alpha; the model for --dense)")
    p.add_argument("--output_dir", default="/scratch/tris/pixart_prune/finetuned")
    p.add_argument("--device", default="cuda" if _CUDA_OK else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    p.add_argument("--seed", type=int, default=0)

    g = p.add_argument_group("Data (MS-COCO Karpathy-train + ShareGPT4V / CC3M)")
    g.add_argument("--data_dir", default="/scratch/tris/pixart_prune/train_data",
                   help="latent + T5 cache, shared by all runs (sub-directory per per_class/seed/flip)")
    g.add_argument("--image_dir", default="/scratch/tris/pixart_prune/data",
                   help="downloaded images / manifests (shared with calibration + eval)")
    g.add_argument("--per_class", type=int, default=10000,
                   help="training pairs per source dataset (coco, sharegpt4v, cc3m); name kept from finetune_dit.py")
    g.add_argument("--data_seed", type=int, default=0, help="seed of the image subset")
    g.add_argument("--no_flip", action="store_true", help="don't add horizontally flipped views")
    g.add_argument("--datasets", default="coco,sharegpt4v")
    g.add_argument("--cc3m_shards", type=int, default=None, help="default: ceil(per_class / 4000)")
    g.add_argument("--resolution", type=int, default=512)
    g.add_argument("--encode_batch", type=int, default=32)
    g.add_argument("--synth_batch", type=int, default=16, help="batch size for teacher x0 synthesis")
    g.add_argument("--teacher_steps", type=int, default=20, help="DPM-Solver++ steps for teacher x0 synthesis")
    g.add_argument("--teacher_cfg", type=float, default=4.5, help="CFG scale for teacher x0 synthesis")

    g = p.add_argument_group("Optimisation")
    g.add_argument("--steps", type=int, default=5000, help="optimizer steps")
    g.add_argument("--global_batch", type=int, default=64)
    g.add_argument("--micro_batch", type=int, default=8, help="per forward; must divide global_batch")
    g.add_argument("--lr", type=float, default=2e-5, help="PixArt's fine-tuning lr")
    g.add_argument("--weight_decay", type=float, default=0.0)
    g.add_argument("--warmup_steps", type=int, default=200, help="linear lr warm-up")
    g.add_argument("--max_grad_norm", type=float, default=1.0, help="0 = no clipping")
    g.add_argument("--ema_decay", type=float, default=0.9999)
    g.add_argument("--no_ema", action="store_true",
                   help="plain fine-tuning: no EMA copy; the trained weights themselves are exported")
    g.add_argument("--label_dropout", type=float, default=0.1,
                   help="prob. of replacing the caption with the empty prompt (CFG)")
    g.add_argument("--no_vb", action="store_true", help="drop the variance (VLB) term")
    g.add_argument("--task_weight", type=float, default=1.0,
                   help="weight of L_task (eps-MSE + VLB); set 0 with --kd_alpha > 0 for pure KD")
    g.add_argument("--kd_alpha", type=float, default=0.0,
                   help="weight of eps output distillation from the unpruned model (0 = off)")
    g.add_argument("--grad_checkpointing", action="store_true")

    g = p.add_argument_group("Saving / logging")
    g.add_argument("--save_steps", default="1000,2500,5000",
                   help="comma list of steps to export for eval (the final step is always exported)")
    g.add_argument("--save_weights", default="ema", choices=["ema", "raw", "both"])
    g.add_argument("--ckpt_every", type=int, default=500, help="resume checkpoint interval")
    g.add_argument("--resume", action="store_true", help="continue from <work>/train_state.pt")
    g.add_argument("--log_every", type=int, default=50)

    g = p.add_argument_group("Weights & Biases (optional)")
    g.add_argument("--wandb", action="store_true", help="log training metrics to W&B")
    g.add_argument("--wandb_project", default="pixart-recovery")
    g.add_argument("--wandb_entity", default=None)
    g.add_argument("--wandb_name", default=None, help="default: <run_name>__<ft_tag>")
    g.add_argument("--wandb_mode", default="online", choices=["online", "offline"])
    p.add_argument("--log_level", default="INFO")
    return p.parse_args()


def ft_tag(args) -> str:
    kd = f"kd{args.kd_alpha:g}" if args.kd_alpha > 0 else "task"
    tw = "" if args.task_weight == 1.0 else f"_tw{args.task_weight:g}"
    vb = "_novb" if args.no_vb else ""
    vb += "_noema" if args.no_ema else ""
    flip = "_noflip" if args.no_flip else ""
    return (f"ft_{kd}{tw}{vb}_n{args.per_class}{flip}_bs{args.global_batch}"
            f"_lr{args.lr:g}_seed{args.seed}")


def load_student(args):
    """(model, pruned-run index dict, prune report dict, store_mode, run_name)."""
    from diffusers import PixArtTransformer2DModel
    from methods.kfac_obd_pixart import load_pruned_pixart
    if args.dense:
        model = PixArtTransformer2DModel.from_pretrained(args.model, subfolder="transformer",
                                                         torch_dtype=torch.float32)
        cfg = {"keep_self_heads": {}, "keep_cross_heads": {}, "keep_channels": {},
               "base_model": args.model, "args": {"dense": True}}
        return model, cfg, {"strategy": "dense"}, "dense", "dense"
    rd = os.path.normpath(args.run_dir)
    cfg = torch.load(os.path.join(rd, "pruned_pixart.pt"), map_location="cpu")
    rp = os.path.join(rd, "prune_report.json")
    report = json.load(open(rp)) if os.path.exists(rp) else {}
    model = load_pruned_pixart(rd, device="cpu")
    return model, cfg, report, os.path.basename(os.path.dirname(rd)), os.path.basename(rd)


def export(out_dir, state_dict, cfg, report, ft_info):
    """Write a directory that methods.kfac_obd_pixart.load_pruned_pixart / eval_pixart.py can load."""
    os.makedirs(out_dir, exist_ok=True)
    torch.save({**cfg, "finetune": ft_info}, os.path.join(out_dir, "pruned_pixart.pt"))
    tmp = os.path.join(out_dir, "pruned_state_dict.pt.tmp")
    torch.save({k: v.detach().float().cpu() for k, v in state_dict.items()}, tmp)
    os.replace(tmp, os.path.join(out_dir, "pruned_state_dict.pt"))
    with open(os.path.join(out_dir, "prune_report.json"), "w") as f:
        json.dump({**report, "finetune": ft_info}, f, indent=1)
    logger.info("exported %s", out_dir)


def main():
    args = parse_args()
    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.global_batch % args.micro_batch:
        raise ValueError("--micro_batch must divide --global_batch")
    if args.task_weight == 0 and args.kd_alpha <= 0:
        raise ValueError("both --task_weight and --kd_alpha are 0")
    accum = args.global_batch // args.micro_batch
    device = torch.device(args.device)
    amp = args.dtype == "bfloat16"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    # ---- data (T5 + VAE / teacher synthesis run here once, then are freed) ----
    from data.pixart_train_data import build_train_set
    datasets = tuple(d.strip() for d in args.datasets.split(",") if d.strip())
    synth_tag = f"_t{args.teacher_steps}_cfg{args.teacher_cfg:g}" if "sharegpt4v" in datasets else ""
    data_sub = os.path.join(args.data_dir, f"{'+'.join(datasets)}_n{args.per_class}_seed{args.data_seed}"
                                           f"_r{args.resolution}{'_noflip' if args.no_flip else ''}{synth_tag}")
    data = build_train_set(data_sub, args.image_dir, args.per_class, args.data_seed, datasets,
                           flip=not args.no_flip, device=args.device, batch_size=args.encode_batch,
                           resolution=args.resolution, cc3m_shards=args.cc3m_shards,
                           teacher_model=args.model, teacher_steps=args.teacher_steps,
                           teacher_cfg=args.teacher_cfg, synth_batch=args.synth_batch)
    latents, text_idx, embeds, null = data["latents"], data["text_idx"], data["embeds"], data["null"]
    if device.type == "cuda":
        latents = latents.pin_memory()
    M = len(text_idx)

    # ---- models ----
    model, cfg, report, store_mode, run_name = load_student(args)
    model = model.to(device).train()
    for prm in model.parameters():
        prm.requires_grad_(True)
    if args.grad_checkpointing:
        model.enable_gradient_checkpointing()
    # Pruned weights stay pruned: removed heads/channels are absent; exact-zero weights are masked.
    masks = {}
    for name, prm in model.named_parameters():
        if prm.dim() >= 2:
            m = prm.detach() != 0
            if not bool(m.all()):
                masks[name] = m
    mask_params = [(prm, masks[name]) for name, prm in model.named_parameters() if name in masks]
    n_masked = sum(int((~m).sum()) for m in masks.values())
    n_lat = model.config.in_channels                       # 4 (output: 4 eps + 4 variance)
    learned_var = model.config.out_channels == 2 * n_lat
    use_vb = learned_var and not args.no_vb and args.task_weight > 0
    ema = None
    if not args.no_ema:
        ema = copy.deepcopy(model).eval()
        for prm in ema.parameters():
            prm.requires_grad_(False)

    teacher = None
    if args.kd_alpha > 0:
        from diffusers import PixArtTransformer2DModel
        teacher = PixArtTransformer2DModel.from_pretrained(args.model, subfolder="transformer")
        teacher = teacher.to(device, dtype=torch.bfloat16 if amp else torch.float32).eval()
        for prm in teacher.parameters():
            prm.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = DiffusionLoss(device)                        # linear betas 1e-4..0.02, T=1000 (= PixArt)

    tag = ft_tag(args)
    root = os.path.join(args.output_dir, store_mode)
    work = os.path.join(root, f"{run_name}__{tag}_work")
    os.makedirs(work, exist_ok=True)
    state_path = os.path.join(work, "train_state.pt")
    log_path = os.path.join(work, "train_log.jsonl")
    save_steps = sorted({int(s) for s in args.save_steps.split(",") if s.strip()} | {args.steps})
    save_steps = [s for s in save_steps if s <= args.steps]

    step, epoch, pos, prev_seconds = 0, 0, 0, 0.0
    if args.resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu")
        model.load_state_dict(st["model"])
        if ema is not None:
            ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        step, epoch, pos, prev_seconds = st["step"], st["epoch"], st["pos"], st.get("seconds", 0.0)
        logger.info("resumed from %s at step %d", state_path, step)
    elif os.path.exists(state_path):
        raise FileExistsError(f"{state_path} exists; pass --resume or remove {work}")
    else:
        open(log_path, "w").close()

    obj_parts = []
    if args.task_weight > 0:
        t_str = "eps-MSE" + (" + VLB(variance)" if use_vb else "")
        obj_parts.append(t_str if args.task_weight == 1.0 else f"{args.task_weight:g} * ({t_str})")
    if teacher:
        obj_parts.append(f"{args.kd_alpha:g} * KD(eps)")
    ft_info = {
        "source_run": args.run_dir or "dense:" + args.model, "tag": tag,
        "objective": " + ".join(obj_parts),
        "data": {"datasets": data["per_dataset"], "split": "+".join(datasets),
                 "images": data["num_images"], "views": M, "flip": not args.no_flip,
                 "data_seed": args.data_seed, "resolution": args.resolution},
        "steps": args.steps, "global_batch": args.global_batch, "micro_batch": args.micro_batch,
        "lr": args.lr, "weight_decay": args.weight_decay, "warmup_steps": args.warmup_steps,
        "task_weight": args.task_weight, "kd_alpha": args.kd_alpha,
        "max_grad_norm": args.max_grad_norm,
        "ema_decay": None if args.no_ema else args.ema_decay,
        "ema_warmup": None if args.no_ema else "min(decay, (1+k)/(10+k))",
        "caption_dropout": args.label_dropout, "seed": args.seed, "dtype": args.dtype, "params": n_params,
        "pruned_weights_frozen": "structurally removed heads/channels are absent; "
                                 "exact-zero weights masked (grad + post-step)",
        "masked_zero_weights": n_masked, "masked_tensors": len(masks),
    }
    with open(os.path.join(work, "finetune_config.json"), "w") as f:
        json.dump({**ft_info, "args": vars(args)}, f, indent=1)
    wb = init_wandb(args, work, f"{run_name}__{tag}", {**ft_info, "args": vars(args)},
                    job_type="finetune")
    logger.info("student %s/%s: %.1fM params | data %d views | %d steps x %d (micro %d, accum %d) | "
                "lr %g | vb %s | kd %g | masked zero weights %d in %d tensors | out -> %s",
                store_mode, run_name, n_params / 1e6, M, args.steps, args.global_batch,
                args.micro_batch, accum, args.lr, use_vb, args.kd_alpha, n_masked, len(masks), root)

    def perm_for(ep):
        return torch.randperm(M, generator=torch.Generator().manual_seed(args.seed * 7919 + ep))

    perm = perm_for(epoch)

    def next_batch():
        nonlocal epoch, pos, perm
        if pos + args.micro_batch > M:
            epoch, pos = epoch + 1, 0
            perm = perm_for(epoch)
        idx = perm[pos:pos + args.micro_batch]
        pos += args.micro_batch
        return latents[idx].to(device, non_blocking=True).float(), [int(j) for j in text_idx[idx]]

    def save_state():
        tmp = state_path + ".tmp"
        torch.save({"model": model.state_dict(), "ema": ema.state_dict() if ema is not None else None,
                    "opt": opt.state_dict(), "step": step, "epoch": epoch, "pos": pos,
                    "seconds": prev_seconds + time.time() - t_start}, tmp)
        os.replace(tmp, state_path)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()
    t_log, run = time.time(), {"loss": 0.0, "mse": 0.0, "vb": 0.0, "kd": 0.0}
    n_since = 0

    while step < args.steps:
        lr = args.lr * min(1.0, (step + 1) / args.warmup_steps) if args.warmup_steps else args.lr
        for gp in opt.param_groups:
            gp["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for mi in range(accum):
            x0, tix = next_batch()
            B = x0.shape[0]
            gen = torch.Generator(device=device).manual_seed(args.seed * 1_000_003 + step * 1009 + mi)
            t = torch.randint(0, loss_fn.T, (B,), generator=gen, device=device)
            eps = torch.randn(x0.shape, generator=gen, device=device)
            drop = (torch.rand(B, generator=gen, device=device) < args.label_dropout).tolist()
            enc, mask = pad_embeds([null if d else embeds[j] for d, j in zip(drop, tix)], device)
            xt = loss_fn.q_sample(x0, t, eps)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out = model(xt, encoder_hidden_states=enc, encoder_attention_mask=mask, timestep=t,
                            added_cond_kwargs=ADDED_COND).sample
            out = out.float()
            eps_pred = out[:, :n_lat]
            mse = ((eps_pred - eps) ** 2).mean(dim=(1, 2, 3))
            vb = loss_fn.vb(x0, xt, t, eps_pred.detach(), out[:, n_lat:]) if use_vb else torch.zeros_like(mse)
            loss = args.task_weight * (mse + vb).mean()
            kd = torch.zeros((), device=device)
            if teacher is not None:
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    t_out = teacher(xt, encoder_hidden_states=enc, encoder_attention_mask=mask, timestep=t,
                                    added_cond_kwargs=ADDED_COND).sample
                kd = F.mse_loss(eps_pred, t_out[:, :n_lat].float())
                loss = loss + args.kd_alpha * kd
            (loss / accum).backward()
            run["loss"] += loss.item() / accum
            run["mse"] += mse.mean().item() / accum
            run["vb"] += vb.mean().item() / accum
            run["kd"] += kd.item() / accum

        for prm, m in mask_params:                         # no gradient into pruned weights
            if prm.grad is not None:
                prm.grad.mul_(m)
        if args.max_grad_norm > 0:
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm))
        else:
            gnorm = float(torch.norm(torch.stack([p.grad.norm() for p in model.parameters()
                                                  if p.grad is not None])))
        if not math.isfinite(gnorm):
            raise FloatingPointError(f"non-finite grad norm at step {step}")
        opt.step()
        with torch.no_grad():                              # pruned weights stay exactly zero
            for prm, m in mask_params:
                prm.mul_(m)
        decay = None
        if ema is not None:
            decay = min(args.ema_decay, (1 + step) / (10 + step))
            ema_update(ema, model, decay)
        step += 1
        n_since += 1

        if step % args.log_every == 0 or step == args.steps:
            el = time.time() - t_log
            rec = {"step": step, **{k: v / n_since for k, v in run.items()}, "lr": lr,
                   "grad_norm": gnorm, "ema_decay": decay, "epoch": epoch,
                   "img_per_s": n_since * args.global_batch / el,
                   "peak_mem_gb": (torch.cuda.max_memory_allocated(device) / 1e9
                                   if device.type == "cuda" else 0.0)}
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if wb is not None:
                wb.log({f"train/{k}": v for k, v in rec.items() if k != "step" and v is not None}, step=step)
            logger.info("step %d/%d | loss %.4f (mse %.4f vb %.4f kd %.4f) | gnorm %.3f | %.1f img/s | "
                        "%.1f GB", step, args.steps, rec["loss"], rec["mse"], rec["vb"], rec["kd"],
                        gnorm, rec["img_per_s"], rec["peak_mem_gb"])
            run = {k: 0.0 for k in run}
            n_since, t_log = 0, time.time()

        if step in save_steps:
            info = {**ft_info, "step": step}
            base = os.path.join(root, f"{run_name}__{tag}_step{step}")
            if args.no_ema:
                export(base, model.state_dict(), cfg, report, {**info, "weights": "raw (no EMA)"})
            elif args.save_weights in ("ema", "both"):
                export(base, ema.state_dict(), cfg, report, {**info, "weights": "ema"})
            if not args.no_ema and args.save_weights in ("raw", "both"):
                export(base + ("_raw" if args.save_weights == "both" else ""), model.state_dict(),
                       cfg, report, {**info, "weights": "raw"})
        if step % args.ckpt_every == 0 or step == args.steps:
            save_state()

    seconds = prev_seconds + time.time() - t_start
    final = {**ft_info, "wall_clock_seconds": seconds,
             "peak_mem_gb_this_session": (torch.cuda.max_memory_allocated(device) / 1e9
                                          if device.type == "cuda" else 0.0),
             "exported_steps": save_steps}
    with open(os.path.join(work, "finetune_report.json"), "w") as f:
        json.dump(final, f, indent=1)
    logger.info("done: %d steps in %.1f h", args.steps, seconds / 3600)
    if wb is not None:
        wb.summary.update({"wall_clock_seconds": seconds, "peak_mem_gb": final["peak_mem_gb_this_session"]})
        wb.finish()


if __name__ == "__main__":
    main()
