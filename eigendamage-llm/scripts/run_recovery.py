#!/usr/bin/env python3
"""
run_recovery.py — LoRA fine-tuning recovery after pruning.

Usage:
    # One-shot recovery
    python scripts/run_recovery.py \
        --pruned_model results/EleutherAI_pythia-410m_eigenbasis_unstructured_0.5/ \
        --steps 500 --lora_rank 8

    # Iterative schedule (prune→recover→prune→recover)
    # (Run this after run_pruning.py saves intermediate checkpoints)
    python scripts/run_recovery.py \
        --pruned_model results/llama2_7b_eigenbasis_unstructured_0.7/ \
        --steps 1000 --lora_rank 16 \
        --calib_data calib_data.pt
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="LoRA recovery fine-tuning")
    parser.add_argument("--pruned_model", type=str, required=True,
                        help="Path to pruned model directory")
    parser.add_argument("--steps", type=int, default=500,
                        help="Number of LoRA fine-tuning steps")
    parser.add_argument("--lora_rank", type=int, default=8,
                        help="LoRA rank r (default=8)")
    parser.add_argument("--lora_alpha", type=int, default=16,
                        help="LoRA alpha (default=16)")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate (default=3e-4)")
    parser.add_argument("--calib_data", type=str, default="calib_data.pt",
                        help="Path to calibration/fine-tuning data")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for recovered model (default: <pruned_model>_recovered/)")
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Directory to cache downloaded HuggingFace models/datasets")
    parser.add_argument("--dev", type=str, default="cuda")
    args = parser.parse_args()

    print("=" * 60)
    print("EigenDamage-LLM: LoRA Recovery")
    print("=" * 60)
    print(f"Pruned model: {args.pruned_model}")
    print(f"Steps:        {args.steps}")
    print(f"LoRA rank:    {args.lora_rank}")
    print(f"Alpha:        {args.lora_alpha}")
    print(f"LR:           {args.lr}")
    if args.cache_dir:
        print(f"CacheDir:     {args.cache_dir}")
    print()

    # Load pruned model
    print(f"[recovery] Loading pruned model from {args.pruned_model}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.pruned_model,
        torch_dtype=torch.float16,
        cache_dir=args.cache_dir,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.pruned_model, use_fast=False, cache_dir=args.cache_dir)

    # Load fine-tuning data (same calibration data for all methods)
    print(f"[recovery] Loading fine-tuning data from {args.calib_data}...")
    if not os.path.exists(args.calib_data):
        print(f"ERROR: Calibration data not found at {args.calib_data}")
        sys.exit(1)
    calib_data = torch.load(args.calib_data, weights_only=True)
    print(f"[recovery] Loaded {len(calib_data)} sequences for fine-tuning")

    # Run LoRA recovery
    from src.recovery.lora_finetune import run_lora_recovery
    metrics = run_lora_recovery(
        model=model,
        calib_data=calib_data,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        steps=args.steps,
        lr=args.lr,
        dev=args.dev,
    )

    # Save recovered model
    if args.output_dir is None:
        args.output_dir = args.pruned_model.rstrip("/") + "_recovered/"

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\n[recovery] Saving recovered model to {args.output_dir}...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Save recovery metadata
    meta_path = os.path.join(args.output_dir, "recovery_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n[recovery] Done!")
    print(f"  Output:       {os.path.abspath(args.output_dir)}")
    print(f"  Time:         {metrics.get('recovery_time_sec', 0):.1f}s")
    print(f"  Final loss:   {metrics.get('final_avg_loss', 0):.4f}")


if __name__ == "__main__":
    main()
