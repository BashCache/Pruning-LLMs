#!/usr/bin/env python3
"""
run_calibration.py — Download and cache C4 calibration data.

Run this ONCE before all pruning experiments. All methods share the same
cached calibration data for fair comparison.

Usage:
    python scripts/run_calibration.py --model EleutherAI/pythia-410m
    python scripts/run_calibration.py --model meta-llama/Llama-2-7b-hf \
        --seed 0 --nsamples 128 --seqlen 2048 --output calib_data.pt
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.calibration import get_calibration_data


def main():
    parser = argparse.ArgumentParser(
        description="Download and cache C4 calibration data for all experiments."
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="HuggingFace model name (for tokenizer, e.g. EleutherAI/pythia-410m)"
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed (default=0, matches SparseGPT paper protocol)"
    )
    parser.add_argument(
        "--nsamples", type=int, default=128,
        help="Number of calibration sequences (default=128)"
    )
    parser.add_argument(
        "--seqlen", type=int, default=2048,
        help="Sequence length in tokens (default=2048)"
    )
    parser.add_argument(
        "--output", type=str, default="calib_data.pt",
        help="Output cache file path (default=calib_data.pt)"
    )
    parser.add_argument(
        "--cache_dir", type=str, default=None,
        help="Directory to cache downloaded HuggingFace models/datasets"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("EigenDamage-LLM: Calibration Data Download")
    print("=" * 60)
    print(f"Model:     {args.model}")
    print(f"Seed:      {args.seed}  (SparseGPT protocol seed=0)")
    print(f"Samples:   {args.nsamples}")
    print(f"SeqLen:    {args.seqlen}")
    print(f"Output:    {args.output}")
    if args.cache_dir:
        print(f"CacheDir:  {args.cache_dir}")
    print()

    sequences = get_calibration_data(
        model_name=args.model,
        nsamples=args.nsamples,
        seqlen=args.seqlen,
        seed=args.seed,
        cache_path=args.output,
        cache_dir=args.cache_dir,
    )

    print(f"\nCalibration data ready: {len(sequences)} sequences × {sequences[0].shape[-1]} tokens")
    print(f"Saved to: {os.path.abspath(args.output)}")
    print("\nAll methods will use this identical calibration set for fair comparison.")


if __name__ == "__main__":
    main()
