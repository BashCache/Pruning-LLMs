#!/usr/bin/env python3
"""
run_pruning.py — Main pruning driver.

Takes a YAML config + command-line overrides, runs the specified pruning
method/sparsity, saves the pruned model, and logs pruning cost metrics.

Usage:
    # Eigenbasis-OBS unstructured (ours)
    python scripts/run_pruning.py \
        --config configs/pythia_410m_unstructured.yaml \
        --method eigenbasis --sparsity 0.5

    # SparseGPT baseline
    python scripts/run_pruning.py \
        --config configs/llama2_7b_unstructured.yaml \
        --method sparsegpt --sparsity 0.7

    # Wanda baseline
    python scripts/run_pruning.py \
        --config configs/llama2_7b_unstructured.yaml \
        --method wanda --sparsity 0.6

    # 2:4 semi-structured
    python scripts/run_pruning.py \
        --config configs/llama2_7b_unstructured.yaml \
        --method eigenbasis --nm 2:4

    # Structured (our eigenbasis-grouped)
    python scripts/run_pruning.py \
        --config configs/llama2_7b_structured.yaml \
        --method eigenbasis --compression 0.35

    # LLM-Pruner structured baseline
    python scripts/run_pruning.py \
        --config configs/llama2_7b_structured.yaml \
        --method llm_pruner --compression 0.35
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_config(config_path: str, overrides: dict) -> dict:
    """Load YAML config with optional command-line overrides."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Load base config if specified
    if "_base_" in cfg:
        base_path = os.path.join(os.path.dirname(config_path), cfg.pop("_base_"))
        with open(base_path) as f:
            base = yaml.safe_load(f)
        # Merge: child overrides base
        _deep_merge(base, cfg)
        cfg = base

    # Apply CLI overrides (dotted keys like "pruning.sparsity")
    for k, v in overrides.items():
        keys = k.split(".")
        d = cfg
        for key in keys[:-1]:
            d = d.setdefault(key, {})
        d[keys[-1]] = v

    return cfg


def _deep_merge(base: dict, override: dict) -> None:
    """Recursively merge override into base."""
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


def main():
    parser = argparse.ArgumentParser(description="EigenDamage-LLM pruning driver")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--method", type=str, default=None,
                        choices=["eigenbasis", "magnitude", "wanda", "sparsegpt", "llm_pruner"],
                        help="Override config pruning method")
    parser.add_argument("--sparsity", type=float, default=None,
                        help="Override config sparsity (for unstructured/nm)")
    parser.add_argument("--compression", type=float, default=None,
                        help="Override config compression ratio (for structured)")
    parser.add_argument("--nm", type=str, default=None,
                        help="N:M semi-structured (e.g. '2:4')")
    parser.add_argument("--kfac_k", type=int, default=None,
                        help="Override K-FAC eigendecomp rank k")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Override output directory for pruned model")
    parser.add_argument("--calib_data", type=str, default="calib_data.pt",
                        help="Path to cached calibration data")
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Directory to cache downloaded HuggingFace models/datasets")
    parser.add_argument("--dev", type=str, default="cuda")
    args = parser.parse_args()

    # Build overrides dict
    overrides = {}
    if args.method:
        overrides["pruning.method"] = args.method
    if args.sparsity is not None:
        overrides["pruning.sparsity"] = args.sparsity
    if args.compression is not None:
        overrides["pruning.compression_ratio"] = args.compression
    if args.kfac_k is not None:
        overrides["kfac.k"] = args.kfac_k
    if args.cache_dir:
        overrides["cache_dir"] = args.cache_dir

    cfg = load_config(args.config, overrides)

    model_name = cfg["model_name"]
    cache_dir = cfg.get("cache_dir", args.cache_dir)
    method = cfg["pruning"]["method"]
    pruning_mode = cfg["pruning"]["mode"]
    calib_cfg = cfg["calibration"]
    kfac_cfg = cfg["kfac"]

    # Parse N:M if specified
    nm_n, nm_m = None, None
    if args.nm:
        nm_n, nm_m = [int(x) for x in args.nm.split(":")]
        pruning_mode = "nm"

    print("=" * 60)
    print("EigenDamage-LLM: Pruning")
    print("=" * 60)
    print(f"Model:    {model_name}")
    print(f"Method:   {method}")
    print(f"Mode:     {pruning_mode}")
    if pruning_mode == "unstructured":
        print(f"Sparsity: {cfg['pruning']['sparsity']}")
    elif pruning_mode == "nm":
        print(f"N:M:      {nm_n}:{nm_m}")
    elif pruning_mode == "structured":
        print(f"Compression: {cfg['pruning']['compression_ratio']}")
    print(f"K-FAC k:  {kfac_cfg['k']}")
    if cache_dir:
        print(f"CacheDir: {cache_dir}")
    print()

    # Load model
    print(f"[pruning] Loading model {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="cpu",  # load on CPU first, move to GPU as needed
        cache_dir=cache_dir,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, cache_dir=cache_dir)

    # Load calibration data
    print(f"[pruning] Loading calibration data from {args.calib_data}...")
    if not os.path.exists(args.calib_data):
        print(f"ERROR: Calibration data not found at {args.calib_data}")
        print("Run: python scripts/run_calibration.py --model <model_name>")
        sys.exit(1)
    calib_data = torch.load(args.calib_data, weights_only=True)
    print(f"[pruning] Loaded {len(calib_data)} calibration sequences")

    # Record parameter stats before pruning
    from src.prune.dependency_graph import get_model_param_stats
    stats_before = get_model_param_stats(model)
    print(f"[pruning] Model params before: {stats_before['total_params']:,} total | "
          f"{stats_before['nonzero_params']:,} nonzero")

    # Run pruning
    start_t = time.time()
    metrics = {}

    if method == "magnitude":
        from src.prune.baselines.magnitude import prune_magnitude
        from src.kfac.hooks import get_decoder_layers, get_target_linears
        target_mods = []
        for layer in get_decoder_layers(model):
            target_mods.extend(get_target_linears(layer))
        metrics = prune_magnitude(
            model=model,
            sparsity=cfg["pruning"]["sparsity"],
            target_modules=target_mods,
        )

    elif method == "wanda":
        from src.prune.baselines.wanda import prune_wanda
        metrics = prune_wanda(
            model=model,
            calib_data=calib_data,
            sparsity=cfg["pruning"]["sparsity"],
            dev=args.dev,
        )

    elif method == "sparsegpt":
        from src.prune.baselines.sparsegpt import prune_sparsegpt
        metrics = prune_sparsegpt(
            model=model,
            calib_data=calib_data,
            sparsity=cfg["pruning"]["sparsity"] if pruning_mode == "unstructured" else 0.5,
            nm_n=nm_n,
            nm_m=nm_m,
            dev=args.dev,
        )

    elif method == "llm_pruner":
        from src.prune.baselines.llm_pruner import prune_llm_pruner
        metrics = prune_llm_pruner(
            model=model,
            calib_data=calib_data,
            compression_ratio=cfg["pruning"]["compression_ratio"],
            target_ffn=cfg["pruning"].get("target_ffn", True),
            target_attn=cfg["pruning"].get("target_attn", True),
            dev=args.dev,
        )

    elif method == "eigenbasis":
        # Estimate K-FAC factors first
        from src.kfac.factors import estimate_kfac_factors
        print("[pruning] Estimating K-FAC factors (this is the slow step)...")
        factors = estimate_kfac_factors(
            model=model,
            calib_data=calib_data,
            k=kfac_cfg["k"],
            damping_scale=kfac_cfg.get("damping_scale", 0.01),
            dev=args.dev,
        )

        if pruning_mode == "unstructured":
            from src.prune.unstructured import prune_unstructured
            metrics = prune_unstructured(
                model=model,
                factors=factors,
                sparsity=cfg["pruning"]["sparsity"],
                method="eigenbasis",
                dev=args.dev,
            )
        elif pruning_mode == "nm":
            from src.prune.unstructured import prune_nm_structured
            metrics = prune_nm_structured(
                model=model,
                factors=factors,
                n=nm_n,
                m=nm_m,
                method="eigenbasis",
                dev=args.dev,
            )
        elif pruning_mode == "structured":
            from src.prune.structured import prune_structured
            metrics = prune_structured(
                model=model,
                factors=factors,
                compression_ratio=cfg["pruning"]["compression_ratio"],
                method="eigenbasis",
                target_ffn=cfg["pruning"].get("target_ffn", True),
                target_attn=cfg["pruning"].get("target_attn", True),
                dev=args.dev,
            )
    else:
        raise ValueError(f"Unknown method: {method}")

    # Save pruned model
    if args.output_dir is None:
        sparsity_tag = (
            f"nm_{nm_n}_{nm_m}" if pruning_mode == "nm" else
            f"{pruning_mode}_{cfg['pruning'].get('sparsity', cfg['pruning'].get('compression_ratio', ''))}"
        )
        safe_model = model_name.replace("/", "_")
        args.output_dir = f"results/{safe_model}_{method}_{sparsity_tag}/"

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\n[pruning] Saving pruned model to {args.output_dir}...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Record parameter stats after pruning
    stats_after = get_model_param_stats(model)
    param_reduction = 1.0 - (stats_after["nonzero_params"] / max(stats_before["total_params"], 1))

    # Save pruning metadata
    metrics["model_name"] = model_name
    metrics["method"] = method
    metrics["pruning_mode"] = pruning_mode
    metrics["param_stats_before"] = stats_before
    metrics["param_stats_after"] = stats_after
    metrics["total_params_before"] = stats_before["total_params"]
    metrics["total_params_after"] = stats_after["total_params"]
    metrics["nonzero_params_before"] = stats_before["nonzero_params"]
    metrics["nonzero_params_after"] = stats_after["nonzero_params"]
    metrics["model_sparsity_after"] = stats_after["sparsity"]
    metrics["param_reduction"] = param_reduction
    metrics["config"] = cfg
    meta_path = os.path.join(args.output_dir, "pruning_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"\n[pruning] Done!")
    print(f"  Output:          {os.path.abspath(args.output_dir)}")
    print(f"  Time:            {metrics.get('pruning_time_sec', time.time()-start_t):.1f}s")
    print(f"  Peak mem:        {metrics.get('peak_mem_gb', 0):.2f} GB")
    print(f"  Params Before:   {stats_before['total_params']:,} (nonzero: {stats_before['nonzero_params']:,})")
    print(f"  Params After:    {stats_after['total_params']:,} (nonzero: {stats_after['nonzero_params']:,})")
    print(f"  Model Sparsity:  {stats_after['sparsity']:.2%}")
    print(f"  Param Reduction: {param_reduction:.2%}")
    if "actual_sparsity" in metrics:
        print(f"  Layer Sparsity:  {metrics['actual_sparsity']:.3f}")
    if "actual_compression" in metrics:
        print(f"  Layer Compr.:    {metrics['actual_compression']:.3f}")


if __name__ == "__main__":
    main()
