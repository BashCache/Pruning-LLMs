#!/usr/bin/env python3
"""
run_eval.py — Evaluation driver: perplexity + zero-shot accuracy.

Evaluates a model (pruned or recovered) on:
  - Perplexity: WikiText2, PTB, C4 held-out
  - Zero-shot accuracy: 7 tasks (PIQA, ARC-easy/challenge, BoolQ, HellaSwag,
    WinoGrande, OpenBookQA) + mean accuracy

Appends one row per evaluation to results/results.csv for easy comparison
across all experiment matrix cells.

Usage:
    # Evaluate pruned model (before recovery)
    python scripts/run_eval.py \
        --model results/EleutherAI_pythia-410m_eigenbasis_unstructured_0.5/ \
        --model_name EleutherAI/pythia-410m \
        --tag "pythia-410m,eigenbasis,unstructured,0.5,before_recovery"

    # Evaluate recovered model (after LoRA)
    python scripts/run_eval.py \
        --model results/EleutherAI_pythia-410m_eigenbasis_unstructured_0.5_recovered/ \
        --model_name EleutherAI/pythia-410m \
        --tag "pythia-410m,eigenbasis,unstructured,0.5,after_recovery"

    # Evaluate baseline (original model, no pruning)
    python scripts/run_eval.py \
        --model EleutherAI/pythia-410m \
        --model_name EleutherAI/pythia-410m \
        --tag "pythia-410m,none,none,0.0,baseline"
"""

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


from src.prune.dependency_graph import get_model_param_stats


RESULTS_CSV_HEADER = [
    "timestamp", "model_name", "method", "sparsity_type", "sparsity",
    "recovery_stage",
    "total_params", "nonzero_params", "actual_sparsity",
    "wikitext2_ppl", "ptb_ppl", "c4_ppl",
    "piqa", "arc_easy", "arc_challenge", "boolq",
    "hellaswag", "winogrande", "openbookqa", "mean_accuracy",
    "eval_time_sec", "notes",
]


def main():
    parser = argparse.ArgumentParser(description="EigenDamage-LLM evaluation")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to model dir OR HuggingFace model name")
    parser.add_argument("--model_name", type=str, default=None,
                        help="Original model name (for tokenizer if different from --model)")
    parser.add_argument("--tag", type=str, default="",
                        help="Comma-separated: model,method,sparsity_type,sparsity,recovery_stage")
    parser.add_argument("--output_csv", type=str, default="results/results.csv",
                        help="Results CSV path (default=results/results.csv)")
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--skip_zeroshot", action="store_true",
                        help="Skip zero-shot eval (faster, PPL only)")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for zero-shot eval")
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Directory to cache downloaded HuggingFace models/datasets")
    parser.add_argument("--dev", type=str, default="cuda")
    args = parser.parse_args()

    model_name = args.model_name or args.model

    print("=" * 60)
    print("EigenDamage-LLM: Evaluation")
    print("=" * 60)
    print(f"Model:    {args.model}")
    print(f"Tag:      {args.tag}")
    if args.cache_dir:
        print(f"CacheDir: {args.cache_dir}")
    print()

    # Load model
    print(f"[eval] Loading model {args.model}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map=args.dev,
        cache_dir=args.cache_dir,
    )
    model.eval()

    # Model parameter stats
    param_stats = get_model_param_stats(model)
    print(f"[eval] Parameters: {param_stats['total_params']:,} total | "
          f"{param_stats['nonzero_params']:,} nonzero "
          f"({param_stats['sparsity']:.2%} sparsity)")

    start_t = time.time()
    row = {h: "" for h in RESULTS_CSV_HEADER}
    row["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    row["notes"] = args.tag
    row["total_params"] = str(param_stats["total_params"])
    row["nonzero_params"] = str(param_stats["nonzero_params"])
    row["actual_sparsity"] = f"{param_stats['sparsity']:.4f}"

    # Parse tag
    if args.tag:
        parts = args.tag.split(",")
        fields = ["model_name", "method", "sparsity_type", "sparsity", "recovery_stage"]
        for i, field in enumerate(fields):
            if i < len(parts):
                row[field] = parts[i]

    # 1. Perplexity evaluation
    print("\n[eval] === Perplexity Evaluation ===")
    from src.eval.perplexity import eval_perplexity_all_datasets
    ppl_results = eval_perplexity_all_datasets(
        model=model,
        model_name=model_name,
        seqlen=args.seqlen,
        dev=args.dev,
        cache_dir=args.cache_dir,
    )
    row["wikitext2_ppl"] = f"{ppl_results['wikitext2']['ppl']:.3f}"
    row["ptb_ppl"]       = f"{ppl_results['ptb']['ppl']:.3f}"
    row["c4_ppl"]        = f"{ppl_results['c4']['ppl']:.3f}"

    print(f"\nPerplexity results:")
    print(f"  WikiText2: {ppl_results['wikitext2']['ppl']:.3f}")
    print(f"  PTB:       {ppl_results['ptb']['ppl']:.3f}")
    print(f"  C4:        {ppl_results['c4']['ppl']:.3f}")

    # 2. Zero-shot evaluation
    if not args.skip_zeroshot:
        print("\n[eval] === Zero-Shot Accuracy Evaluation ===")
        try:
            from src.eval.zero_shot import run_zero_shot_python_api, STANDARD_TASKS
            zs_results = run_zero_shot_python_api(
                model=model,
                model_name=model_name,
                tasks=STANDARD_TASKS,
                batch_size=args.batch_size,
                device=args.dev,
                cache_dir=args.cache_dir,
            )
            for task in STANDARD_TASKS:
                col = task.replace("arc_easy", "arc_easy").replace("arc_challenge", "arc_challenge")
                row[col] = f"{zs_results.get(task, ''):.4f}" if zs_results.get(task) else ""
            row["mean_accuracy"] = f"{zs_results.get('mean_accuracy', ''):.4f}" \
                if zs_results.get("mean_accuracy") else ""

            print(f"\nZero-shot results:")
            for task in STANDARD_TASKS:
                acc = zs_results.get(task)
                if acc is not None:
                    print(f"  {task:25s}: {acc:.4f}")
            print(f"  Mean accuracy:          : {zs_results.get('mean_accuracy', 'N/A')}")

        except Exception as e:
            print(f"[eval] WARNING: Zero-shot eval failed: {e}")
            print("  Install lm-eval with: pip install lm-eval")
    else:
        print("[eval] Skipping zero-shot eval (--skip_zeroshot)")

    elapsed = time.time() - start_t
    row["eval_time_sec"] = f"{elapsed:.1f}"

    # Append to CSV
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    write_header = not os.path.exists(args.output_csv)
    with open(args.output_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_CSV_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"\n[eval] Results appended to {os.path.abspath(args.output_csv)}")
    print(f"[eval] Total eval time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
