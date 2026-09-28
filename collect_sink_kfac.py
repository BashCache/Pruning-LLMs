"""
collect_sink_kfac.py

Collects Sink-Aware Timestep K-FAC statistics for LLaDA diffusion language models.
For each calibration batch and denoising timestep t:
  1. Computes attention mass across layers to identify unstable attention sinks.
  2. Derives per-token soft sink mask m_i(t) = sigmoid(alpha * (mass_i - threshold)).
  3. Modulates layer input activations X and pre-activation outputs H by (1 - m_i(t)).
  4. Accumulates sink-suppressed diag(A), diag(WAW), and gradient covariances diag(G), diag(WtGW).
  5. Saves the final {layer_name -> {timestep -> stats_dict}} store to disk.

Usage:
------
python collect_sink_kfac.py \\
    --model GSAI-ML/LLaDA-8B-Base \\
    --cal_dataset c4 \\
    --cal_samples 128 \\
    --seq_len 2048 \\
    --batch_size 2 \\
    --num_timesteps 64 \\
    --total_timesteps 1000 \\
    --output_file kfac_store_sink_aware_c4_64timesteps.pt \\
    --device cuda
"""

import argparse
import logging
import os
import sys
import time
from typing import List, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

# Ensure project root is importable
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from collectors.sink_detector import SinkDetector
from collectors.sink_diffusion_collector import SinkAwareDiffusionKFACCollector
from data.diffusion_calibration import (
    get_diffusion_calibration_loader,
    get_mask_token_id,
    get_timestep_schedule,
    mask_tokens,
)
from methods.kfac_obd_diffusion import _llada_loss
from utils.model_utils import load_llada_model_and_tokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("collect_sink_kfac")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect Sink-Aware K-FAC statistics for LLaDA diffusion models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="GSAI-ML/LLaDA-8B-Base",
        help="Model ID or checkpoint path.",
    )
    parser.add_argument(
        "--cal_dataset",
        type=str,
        default="c4",
        help="Calibration dataset (c4 | wikitext2).",
    )
    parser.add_argument(
        "--cal_samples",
        type=int,
        default=128,
        help="Number of calibration samples.",
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=2048,
        help="Calibration sequence length.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Calibration batch size.",
    )
    parser.add_argument(
        "--num_timesteps",
        type=int,
        default=64,
        help="Number of denoising timesteps sampled across trajectory.",
    )
    parser.add_argument(
        "--total_timesteps",
        type=int,
        default=1000,
        help="Total diffusion timesteps T.",
    )
    parser.add_argument(
        "--timestep_strategy",
        type=str,
        default="uniform",
        choices=["uniform", "log", "quadratic"],
        help="Timestep schedule strategy.",
    )
    parser.add_argument(
        "--mask_schedule",
        type=str,
        default="linear",
        choices=["linear", "cosine", "sqrt"],
        help="Diffusion corruption masking schedule.",
    )
    parser.add_argument(
        "--sink_std",
        type=float,
        default=2.0,
        help="Multiplier on attention mass standard deviation for sink threshold (beta).",
    )
    parser.add_argument(
        "--sink_alpha",
        type=float,
        default=5.0,
        help="Sharpness parameter for soft sink sigmoid mask.",
    )
    parser.add_argument(
        "--sink_grad",
        action="store_true",
        default=False,
        help="Also downweight loss gradients G at sink positions.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="kfac_store_sink_aware_c4_64timesteps.pt",
        help="Output path for the .pt K-FAC store.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Computation device (cuda | cpu).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def get_prunable_layer_names(model: nn.Module) -> List[str]:
    """Find all linear layers within transformer blocks (excluding embeddings and lm_head)."""
    target_names = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if "lm_head" in name or "embed" in name:
            continue
        if hasattr(module, "out_features") and module.out_features > 16384:
            continue
        if hasattr(module, "in_features") and module.in_features > 16384:
            continue
        target_names.append(name)
    return target_names


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    logger.info("=" * 70)
    logger.info("  SINK-AWARE K-FAC STATISTICS COLLECTION FOR LLADA")
    logger.info("=" * 70)
    logger.info(f"  Model             : {args.model}")
    logger.info(f"  Calibration Data  : {args.cal_dataset} ({args.cal_samples} samples, seq_len={args.seq_len})")
    logger.info(f"  Batch size        : {args.batch_size}")
    logger.info(f"  Timesteps         : {args.num_timesteps} / {args.total_timesteps} ({args.timestep_strategy})")
    logger.info(f"  Sink Parameters   : std_factor={args.sink_std}, alpha={args.sink_alpha}, sink_grad={args.sink_grad}")
    logger.info(f"  Output File       : {args.output_file}")
    logger.info(f"  Device            : {args.device}")

    # 1. Load model & tokenizer
    logger.info("\n[1/5] Loading model & tokenizer...")
    t0 = time.time()
    model, tokenizer = load_llada_model_and_tokenizer(
        model_path_or_config=args.model,
        dtype="bfloat16",
        device=args.device,
    )
    logger.info(f"  Loaded model in {time.time() - t0:.1f}s")

    mask_token_id = get_mask_token_id(tokenizer)
    logger.info(f"  Mask token ID     : {mask_token_id}")

    # 2. Get prunable linear layers
    target_layer_names = get_prunable_layer_names(model)
    logger.info(f"  Target Linear Layers: {len(target_layer_names)} layers identified")

    # 3. Build calibration dataloader & timestep schedule
    logger.info("\n[2/5] Preparing calibration data & timestep schedule...")
    cal_loader = get_diffusion_calibration_loader(
        dataset_name=args.cal_dataset,
        num_samples=args.cal_samples,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        tokenizer=tokenizer,
        seed=args.seed,
    )
    timestep_list = get_timestep_schedule(
        total_timesteps=args.total_timesteps,
        num_timesteps=args.num_timesteps,
        strategy=args.timestep_strategy,
    )
    logger.info(f"  Sampled timesteps ({len(timestep_list)}): {timestep_list[:10]} ... {timestep_list[-5:]}")

    # 4. Instantiate Sink Detector and Sink-Aware K-FAC Collector
    logger.info("\n[3/5] Initializing Sink Detector and Sink-Aware K-FAC Collector...")
    sink_detector = SinkDetector(
        model=model,
        std_factor=args.sink_std,
        alpha=args.sink_alpha,
    )
    collector = SinkAwareDiffusionKFACCollector(
        model=model,
        layer_names=target_layer_names,
        device=torch.device(args.device),
        full_matrix=False,
        sink_grad=args.sink_grad,
    )

    # 5. Main Collection Loop
    logger.info("\n[4/5] Starting Sink-Aware K-FAC collection across diffusion timesteps...")
    total_steps = len(cal_loader) * len(timestep_list)
    pbar = tqdm(total=total_steps, desc="[Sink-KFAC] Processing", unit="step", dynamic_ncols=True)

    t_start = time.time()
    batch_idx = 0

    with collector.active():
        for batch in cal_loader:
            if isinstance(batch, (tuple, list)):
                input_ids = batch[0]
            elif isinstance(batch, dict):
                input_ids = batch["input_ids"]
            else:
                input_ids = batch

            input_ids = input_ids.to(args.device)

            for t_val in timestep_list:
                t_val = int(t_val)

                # 1. Discrete diffusion corruption
                noisy_ids, mask = mask_tokens(
                    input_ids=input_ids,
                    mask_token_id=mask_token_id,
                    t=t_val,
                    total_timesteps=args.total_timesteps,
                    mask_schedule=args.mask_schedule,
                    seed=args.seed,
                )

                # 2. Phase 1: Sink detection forward pass
                sink_mask = sink_detector.capture_sink_mask(noisy_ids)

                # 3. Phase 2: Forward + Backward with sink-modulated activations
                collector.set_timestep(t_val)
                collector.set_sink_mask(sink_mask)

                try:
                    loss = _llada_loss(
                        model=model,
                        masked_ids=noisy_ids,
                        original_ids=input_ids,
                        mask=mask,
                        device=torch.device(args.device),
                    )
                    loss.backward()

                    collector.snapshot(t_val)
                    collector.clear_sink_mask()
                    model.zero_grad(set_to_none=True)

                except Exception as exc:
                    logger.warning(f"Error at batch {batch_idx}, t={t_val}: {exc}. Skipping.")
                    collector.clear_sink_mask()
                    model.zero_grad(set_to_none=True)
                    pbar.update(1)
                    continue

                pbar.update(1)

            batch_idx += 1

    pbar.close()
    elapsed = time.time() - t_start
    logger.info(f"  Collection finished in {elapsed:.1f}s ({elapsed / 60:.2f} min).")

    # 6. Save Store
    logger.info("\n[5/5] Finalizing and saving K-FAC store...")
    kfac_store = collector.get_all()
    n_entries = sum(len(ts) for ts in kfac_store.values())
    logger.info(f"  Total (layer x timestep) entries: {n_entries}")

    out_dir = os.path.dirname(os.path.abspath(args.output_file))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    torch.save(kfac_store, args.output_file)
    file_size_mb = os.path.getsize(args.output_file) / (1024 * 1024)
    logger.info(f"  Saved Sink-Aware K-FAC store -> {args.output_file} ({file_size_mb:.2f} MB)")
    logger.info("=" * 70)
    logger.info("  COLLECTION COMPLETE!")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
