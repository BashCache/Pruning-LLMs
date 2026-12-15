"""
finetune_dit.py
===============
Recovery fine-tuning of pruned DiT-XL/2-256 models (output of prune_dit.py), so every pruning
strategy / sparsity can be reported before AND after recovery under an identical budget.

Data       : class-balanced subset of the ImageNet-1k TRAIN split (--per_class images per class,
             seeded), ADM center-crop 256 -> VAE latents cached once in --data_dir and shared by
             every run (data/dit_train_latents.py).  Horizontal flips stored as extra views unless
             --no_flip.  The TEST split (eval_dit.py's FID reference) is never used.
Objective  : DiT's own training loss (improved-DDPM "hybrid"):
               L_task = MSE(eps_pred, eps)                     over the 4 latent channels
                      + L_vb                                   (unless --no_vb)
             L_vb is the variational bound term that trains the 4 learned-variance channels, with
             the mean held fixed (stop-grad on eps_pred).  eval_dit.py's sampler USES the learned
             variance, so dropping L_vb would leave those channels untrained while the trunk moves.
             t ~ Uniform{0..999}; label replaced by the null class (1000) with prob --label_dropout
             (0.1, as in DiT) so classifier-free guidance keeps working.
Distill    : optional, off by default (--kd_alpha 0).  With --kd_alpha a > 0:
               L = L_task + a * MSE(student_out, teacher_out)  over all 8 output channels,
             teacher = the unpruned base model on the same (x_t, t, label).  Keep it off for the
             main criterion comparison (plain fine-tuning interferes least with the comparison);
             if used, use it for every method.
Training   : (--no_ema: plain fine-tuning, no EMA; the trained weights are exported.)
             updates all remaining weights, AdamW (lr 1e-4 constant, wd 0, as DiT), bf16 autocast
             with fp32 master weights, grad accumulation to --global_batch, optional grad
             clipping.  EMA of the weights with warm-up decay min(--ema_decay, (1+k)/(10+k)):
             a fixed 0.9999 would still be ~80% the un-tuned weights after 2k steps.
Pruned     : pruned weights are never updated.  prune_dit.py removes heads / channels physically
             (they are not in the model); any weight that is exactly zero at load time (masked
             pruning) is frozen at zero: its gradient is masked and the mask is re-applied after
             every optimizer step.  The count is logged and stored in the finetune info.
Fairness   : the data subset, seed, step count, batch, lr and loss are the same for every run, so
             the pruning criterion is the only thing that changes.  Noise / timesteps / label
             dropout for step k come from a generator seeded with f(seed, k), so runs see the same
             noise and resuming gives the same numbers.
Control    : --dense fine-tunes the unpruned model with the same recipe (how much of a change comes
             from fine-tuning itself).

Output (eval_dit.py loads these directly; nothing is written into the pruned run directory):
    <output_dir>/<store_mode>/<run_name>__<ft_tag>_step<K>/        one per --save_steps entry
        pruned_dit.pt          copy of the pruned run's index file (+ "finetune" info)
        pruned_state_dict.pt   EMA weights (--save_weights ema|raw|both; raw -> ..._step<K>_raw/)
        prune_report.json      copy of the pruned run's report (+ "finetune" info)
    <output_dir>/<store_mode>/<run_name>__<ft_tag>_work/
        train_state.pt         resume checkpoint (model, EMA, optimizer, step)
        train_log.jsonl        loss terms, lr, grad norm, throughput, memory (also to W&B with --wandb)
        wandb_id.txt           W&B run id (--wandb), reused by --resume and eval_dit.py --wandb
        finetune_report.json   config, wall-clock time, peak memory
    with ft_tag = ft_{task|kd<a>}_n<per_class>_bs<global_batch>_lr<lr>_seed<seed>.

Example:
    python finetune_dit.py \
        --run_dir ./dit_pruned/train_mix_p0.1/snr_clip_layer_sum_s0.3 \
        --steps 10000 --save_steps 2000,5000,10000 --grad_checkpointing
    python eval_dit.py --run_dir \
        ./dit_finetuned/train_mix_p0.1/snr_clip_layer_sum_s0.3__ft_task_n200_bs256_lr0.0001_seed0_step10000
"""

import argparse
import copy
import json
import logging
import math
import os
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

import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logger = logging.getLogger("finetune_dit")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run_dir", help="pruned run directory (contains pruned_dit.pt)")
    src.add_argument("--dense", action="store_true",
                     help="control: fine-tune the unpruned --model with the same recipe")
    p.add_argument("--model", default="facebook/DiT-XL-2-256",
                   help="base model (VAE source; teacher for --kd_alpha; the model for --dense)")
    p.add_argument("--output_dir", default="./dit_finetuned")
    p.add_argument("--device", default="cuda" if _CUDA_OK else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    p.add_argument("--seed", type=int, default=0)

    g = p.add_argument_group("Data (ImageNet-1k train subset)")
    g.add_argument("--data_dir", default="./dit_train_latents",
                   help="latent cache, shared by all runs (sub-directory per per_class/seed/flip)")
    g.add_argument("--per_class", type=int, default=200, help="train images per class")
    g.add_argument("--data_seed", type=int, default=0, help="seed of the image subset")
    g.add_argument("--no_flip", action="store_true", help="don't add horizontally flipped views")
    g.add_argument("--imagenet_train_dir", default=None,
                   help="local copy of the train parquet shards (<dir>/data/train-*.parquet); "
                        "default: stream from the Hub")
    g.add_argument("--encode_batch", type=int, default=64)

    g = p.add_argument_group("Optimisation")
    g.add_argument("--steps", type=int, default=10000, help="optimizer steps")
    g.add_argument("--global_batch", type=int, default=256)
    g.add_argument("--micro_batch", type=int, default=32, help="per forward; must divide global_batch")
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--weight_decay", type=float, default=0.0)
    g.add_argument("--warmup_steps", type=int, default=0, help="linear lr warm-up")
    g.add_argument("--max_grad_norm", type=float, default=1.0, help="0 = no clipping")
    g.add_argument("--ema_decay", type=float, default=0.9999)
    g.add_argument("--no_ema", action="store_true",
                   help="plain fine-tuning: no EMA copy; the trained weights themselves are exported")
    g.add_argument("--label_dropout", type=float, default=0.1)
    g.add_argument("--no_vb", action="store_true",
                   help="drop the variance (VLB) term: only valid if you sample WITHOUT learned variance")
    g.add_argument("--kd_alpha", type=float, default=0.0,
                   help="weight of output distillation from the unpruned model (0 = off)")
    g.add_argument("--grad_checkpointing", action="store_true")

    g = p.add_argument_group("Saving / logging")
    g.add_argument("--save_steps", default="2000,5000,10000",
                   help="comma list of steps to export for eval (the final step is always exported)")
    g.add_argument("--save_weights", default="ema", choices=["ema", "raw", "both"])
    g.add_argument("--ckpt_every", type=int, default=1000, help="resume checkpoint interval")
    g.add_argument("--resume", action="store_true", help="continue from <work>/train_state.pt")
    g.add_argument("--log_every", type=int, default=50)

    g = p.add_argument_group("Weights & Biases (optional)")
    g.add_argument("--wandb", action="store_true", help="log training metrics to W&B")
    g.add_argument("--wandb_project", default="dit-recovery")
    g.add_argument("--wandb_entity", default=None)
    g.add_argument("--wandb_name", default=None, help="default: <run_name>__<ft_tag>")
    g.add_argument("--wandb_mode", default="online", choices=["online", "offline"])
    p.add_argument("--log_level", default="INFO")
    return p.parse_args()


# ======================================================================== #
#  Diffusion loss (improved-DDPM hybrid, DiT's training objective)          #
# ======================================================================== #

def _normal_kl(m1, lv1, m2, lv2):
    return 0.5 * (-1.0 + lv2 - lv1 + torch.exp(lv1 - lv2) + (m1 - m2) ** 2 * torch.exp(-lv2))


def _approx_std_normal_cdf(x):
    return 0.5 * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def _discretized_gaussian_loglik(x, means, log_scales):
    """As in guided-diffusion (DiT applies it to latents at t = 0 too)."""
    c = x - means
    inv = torch.exp(-log_scales)
    cdf_plus = _approx_std_normal_cdf(inv * (c + 1.0 / 255.0))
    cdf_min = _approx_std_normal_cdf(inv * (c - 1.0 / 255.0))
    log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
    log_1m_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))
    log_delta = torch.log((cdf_plus - cdf_min).clamp(min=1e-12))
    return torch.where(x < -0.999, log_cdf_plus, torch.where(x > 0.999, log_1m_cdf_min, log_delta))


class DiffusionLoss:
    """Full 1000-step linear-beta schedule (1e-4..0.02), same as collection / eval_dit.py."""

    def __init__(self, device, total_timesteps: int = 1000):
        b = torch.linspace(1e-4, 0.02, total_timesteps, dtype=torch.float64)
        a = 1.0 - b
        ac = torch.cumprod(a, 0)
        ac_prev = torch.cat([torch.ones(1, dtype=torch.float64), ac[:-1]])
        pv = b * (1.0 - ac_prev) / (1.0 - ac)
        f = lambda x: x.float().to(device)
        self.T = total_timesteps
        self.sqrt_ac = f(ac.sqrt())
        self.sqrt_1mac = f((1.0 - ac).sqrt())
        self.recip = f((1.0 / ac).sqrt())
        self.recipm1 = f((1.0 / ac - 1.0).sqrt())
        self.coef1 = f(b * ac_prev.sqrt() / (1.0 - ac))
        self.coef2 = f((1.0 - ac_prev) * a.sqrt() / (1.0 - ac))
        self.post_lv = f(torch.log(torch.cat([pv[1:2], pv[1:]])))   # clipped posterior log-var
        self.log_beta = f(torch.log(b))

    @staticmethod
    def _ex(v, t):
        return v[t].view(-1, 1, 1, 1)

    def q_sample(self, x0, t, eps):
        return self._ex(self.sqrt_ac, t) * x0 + self._ex(self.sqrt_1mac, t) * eps

    def vb(self, x0, xt, t, eps_pred, var_raw):
        """Per-sample VLB term in bits; eps_pred must already be detached (trains variance only)."""
        e = lambda v: self._ex(v, t)
        true_mean = e(self.coef1) * x0 + e(self.coef2) * xt
        true_lv = e(self.post_lv)
        pred_x0 = e(self.recip) * xt - e(self.recipm1) * eps_pred
        mean = e(self.coef1) * pred_x0 + e(self.coef2) * xt
        frac = (var_raw + 1.0) / 2.0
        lv = frac * e(self.log_beta) + (1.0 - frac) * true_lv
        kl = _normal_kl(true_mean, true_lv, mean, lv).mean(dim=(1, 2, 3)) / math.log(2.0)
        nll = -_discretized_gaussian_loglik(x0, mean, 0.5 * lv).mean(dim=(1, 2, 3)) / math.log(2.0)
        return torch.where(t == 0, nll, kl)


# ======================================================================== #
#  Helpers                                                                   #
# ======================================================================== #

def ft_tag(args) -> str:
    kd = f"kd{args.kd_alpha:g}" if args.kd_alpha > 0 else "task"
    vb = "_novb" if args.no_vb else ""
    vb += "_noema" if args.no_ema else ""
    flip = "_noflip" if args.no_flip else ""
    return (f"ft_{kd}{vb}_n{args.per_class}{flip}_bs{args.global_batch}"
            f"_lr{args.lr:g}_seed{args.seed}")


def load_student(args):
    """(model, pruned-run index dict, prune report dict, store_mode, run_name)."""
    from diffusers import DiTTransformer2DModel
    from methods.kfac_obd_dit import load_pruned_dit

    if args.dense:
        model = DiTTransformer2DModel.from_pretrained(args.model, subfolder="transformer")
        cfg = {"keep_heads": {}, "keep_channels": {}, "base_model": args.model, "args": {"dense": True}}
        return model, cfg, {"strategy": "dense"}, "dense", "dense"
    rd = os.path.normpath(args.run_dir)
    cfg = torch.load(os.path.join(rd, "pruned_dit.pt"), map_location="cpu")
    rp = os.path.join(rd, "prune_report.json")
    report = json.load(open(rp)) if os.path.exists(rp) else {}
    model = load_pruned_dit(rd, device="cpu")
    return model, cfg, report, os.path.basename(os.path.dirname(rd)), os.path.basename(rd)


def export(out_dir, state_dict, cfg, report, ft_info):
    """Write a directory that methods.kfac_obd_dit.load_pruned_dit / eval_dit.py can load."""
    os.makedirs(out_dir, exist_ok=True)
    torch.save({**cfg, "finetune": ft_info}, os.path.join(out_dir, "pruned_dit.pt"))
    tmp = os.path.join(out_dir, "pruned_state_dict.pt.tmp")
    torch.save({k: v.detach().float().cpu() for k, v in state_dict.items()}, tmp)
    os.replace(tmp, os.path.join(out_dir, "pruned_state_dict.pt"))
    with open(os.path.join(out_dir, "prune_report.json"), "w") as f:
        json.dump({**report, "finetune": ft_info}, f, indent=1)
    logger.info("exported %s", out_dir)


@torch.no_grad()
def ema_update(ema, model, decay):
    ep = [p for p in ema.parameters()]
    mp = [p.detach() for p in model.parameters()]
    torch._foreach_mul_(ep, decay)
    torch._foreach_add_(ep, mp, alpha=1.0 - decay)


# ======================================================================== #
#  Main                                                                      #
# ======================================================================== #

def init_wandb(args, work, default_name, config, job_type):
    """W&B run tied to the work dir: the run id is kept in <work>/wandb_id.txt, so --resume
    continues the same W&B run and eval_dit.py --wandb can attach FID/IS to it."""
    if not args.wandb:
        return None
    import wandb
    id_path = os.path.join(work, "wandb_id.txt")
    if args.resume and os.path.exists(id_path):
        run_id = open(id_path).read().strip()
    else:
        run_id = wandb.util.generate_id()
        with open(id_path, "w") as f:
            f.write(run_id)
    return wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                      name=args.wandb_name or default_name, id=run_id, resume="allow",
                      mode=args.wandb_mode, dir=work, config=config, job_type=job_type)


def main():
    args = parse_args()
    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.global_batch % args.micro_batch:
        raise ValueError("--micro_batch must divide --global_batch")
    accum = args.global_batch // args.micro_batch
    device = torch.device(args.device)
    amp = args.dtype == "bfloat16"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    # ---- data ----
    from data.dit_train_latents import build_train_latents
    data_sub = os.path.join(args.data_dir, f"n{args.per_class}_seed{args.data_seed}"
                                           f"{'_noflip' if args.no_flip else ''}")
    data = build_train_latents(data_sub, args.per_class, args.data_seed, vae_repo=args.model,
                               device=args.device, flip=not args.no_flip,
                               batch_size=args.encode_batch, train_dir=args.imagenet_train_dir)
    latents, labels = data["latents"], data["labels"]
    if device.type == "cuda":
        latents = latents.pin_memory()
    M = len(labels)

    # ---- models ----
    model, cfg, report, store_mode, run_name = load_student(args)
    model = model.to(device).train()
    for prm in model.parameters():
        prm.requires_grad_(True)
    if args.grad_checkpointing:
        model.enable_gradient_checkpointing()
    # Pruned weights must stay pruned.  Structured pruning (prune_dit.py) physically removes heads
    # / channels, so they are not in the model at all; this mask additionally freezes every weight
    # that is exactly zero at load time (masked / unstructured pruning), so fine-tuning only updates
    # the surviving weights.  Gradients are masked before clipping and the mask is re-applied after
    # every optimizer step (so AdamW / weight decay can never move a pruned weight off zero).
    masks = {}
    for name, prm in model.named_parameters():
        if prm.dim() >= 2:
            m = prm.detach() != 0
            if not bool(m.all()):
                masks[name] = m
    mask_params = [(prm, masks[name]) for name, prm in model.named_parameters() if name in masks]
    n_masked = sum(int((~m).sum()) for m in masks.values())
    null_class = model.config.num_embeds_ada_norm          # 1000
    n_lat = model.config.in_channels                       # 4 (output: 4 eps + 4 variance)
    learned_var = model.config.out_channels == 2 * n_lat
    use_vb = learned_var and not args.no_vb
    ema = None
    if not args.no_ema:
        ema = copy.deepcopy(model).eval()
        for prm in ema.parameters():
            prm.requires_grad_(False)

    teacher = None
    if args.kd_alpha > 0:
        from diffusers import DiTTransformer2DModel
        teacher = DiTTransformer2DModel.from_pretrained(args.model, subfolder="transformer")
        teacher = teacher.to(device, dtype=torch.bfloat16 if amp else torch.float32).eval()
        for prm in teacher.parameters():
            prm.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = DiffusionLoss(device)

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

    ft_info = {
        "source_run": args.run_dir or "dense:" + args.model, "tag": tag,
        "objective": "eps-MSE" + (" + VLB(variance)" if use_vb else "")
                     + (f" + {args.kd_alpha:g} * KD(all output channels)" if teacher else ""),
        "data": {"split": "ImageNet-1k train", "per_class": args.per_class, "images": data["num_images"],
                 "views": M, "flip": not args.no_flip, "data_seed": args.data_seed},
        "steps": args.steps, "global_batch": args.global_batch, "micro_batch": args.micro_batch,
        "lr": args.lr, "weight_decay": args.weight_decay, "warmup_steps": args.warmup_steps,
        "max_grad_norm": args.max_grad_norm,
        "ema_decay": None if args.no_ema else args.ema_decay,
        "ema_warmup": None if args.no_ema else "min(decay, (1+k)/(10+k))", "label_dropout": args.label_dropout,
        "seed": args.seed, "dtype": args.dtype, "params": n_params,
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
        return (latents[idx].to(device, non_blocking=True).float(),
                labels[idx].to(device, non_blocking=True))

    def save_state():
        tmp = state_path + ".tmp"
        torch.save({"model": model.state_dict(), "ema": ema.state_dict() if ema is not None else None, "opt": opt.state_dict(),
                    "step": step, "epoch": epoch, "pos": pos,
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
            x0, y = next_batch()
            B = x0.shape[0]
            gen = torch.Generator(device=device).manual_seed(args.seed * 1_000_003 + step * 1009 + mi)
            t = torch.randint(0, loss_fn.T, (B,), generator=gen, device=device)
            eps = torch.randn(x0.shape, generator=gen, device=device)
            drop = torch.rand(B, generator=gen, device=device) < args.label_dropout
            y = torch.where(drop, torch.full_like(y, null_class), y)
            xt = loss_fn.q_sample(x0, t, eps)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out = model(xt, t, class_labels=y).sample
            out = out.float()
            eps_pred = out[:, :n_lat]
            mse = ((eps_pred - eps) ** 2).mean(dim=(1, 2, 3))
            vb = loss_fn.vb(x0, xt, t, eps_pred.detach(), out[:, n_lat:]) if use_vb else torch.zeros_like(mse)
            loss = (mse + vb).mean()
            kd = torch.zeros((), device=device)
            if teacher is not None:
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    t_out = teacher(xt, t, class_labels=y).sample
                kd = F.mse_loss(out, t_out.float())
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
                wb.log({f"train/{k}": v for k, v in rec.items() if k != "step" and v is not None},
                       step=step)
            logger.info("step %d/%d | loss %.4f (mse %.4f vb %.4f kd %.4f) | gnorm %.3f | %.0f img/s | "
                        "%.1f GB", step, args.steps, rec["loss"], rec["mse"], rec["vb"], rec["kd"],
                        gnorm, rec["img_per_s"], rec["peak_mem_gb"])
            run = {k: 0.0 for k in run}
            n_since, t_log = 0, time.time()

        if step in save_steps:
            info = {**ft_info, "step": step}
            base = os.path.join(root, f"{run_name}__{tag}_step{step}")
            if args.no_ema:                                # plain fine-tuning: export trained weights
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
        wb.summary.update({"wall_clock_seconds": seconds,
                           "peak_mem_gb": final["peak_mem_gb_this_session"]})
        wb.finish()


if __name__ == "__main__":
    main()
