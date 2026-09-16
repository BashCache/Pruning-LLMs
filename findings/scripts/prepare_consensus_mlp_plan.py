#!/usr/bin/env python3
"""Extract compact joint MLP scores and build a consensus-gated causal plan."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import pickle
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_mlp_causal_micro import (
    CANDIDATE_NAMES,
    _layer_key,
    canonical_timestep_keys,
    group_magnitude_energy,
    percentile_ranks,
)


def stable_bottom_mask(values: torch.Tensor, count: int) -> torch.Tensor:
    values = torch.as_tensor(values).reshape(-1)
    if not 1 <= count < values.numel():
        raise ValueError(f"count must be in [1, {values.numel() - 1}]")
    mask = torch.zeros(values.numel(), dtype=torch.bool)
    mask[torch.argsort(values, stable=True)[:count]] = True
    return mask


def load_joint_capture(score_file: Path, label: str, block: int) -> dict:
    with score_file.open("rb") as handle:
        payload = pickle.load(handle)
    required = {"raw", "aggregated", "timesteps", "layer_order"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"{score_file}: missing keys {sorted(missing)}")
    raw_layers = []
    aggregated_layers = []
    key_maps = []
    for suffix in ("ff_proj", "up_proj", "ff_out"):
        layer = _layer_key(block, suffix)
        if layer not in payload["raw"] or layer not in payload["aggregated"]:
            raise KeyError(f"{score_file}: missing {layer}")
        raw = payload["raw"][layer]
        if not isinstance(raw, dict) or not raw:
            raise ValueError(f"{score_file}: {layer} raw scores must be a mapping")
        raw_layers.append(raw)
        key_maps.append(canonical_timestep_keys(raw, layer))
        aggregate = torch.as_tensor(
            payload["aggregated"][layer], dtype=torch.float64
        ).reshape(-1)
        aggregated_layers.append(aggregate)
    key_sets = [set(mapping) for mapping in key_maps]
    if any(keys != key_sets[0] for keys in key_sets[1:]):
        raise ValueError(f"{score_file}: coupled layers have different timesteps")
    timesteps = sorted(key_sets[0])
    timestep_rows = []
    channels = aggregated_layers[0].numel()
    for timestep in timesteps:
        components = []
        for raw, mapping in zip(raw_layers, key_maps):
            row = torch.as_tensor(raw[mapping[timestep]], dtype=torch.float64)
            if row.ndim != 1 or row.numel() != channels:
                raise ValueError(
                    f"{score_file}: invalid coupled row at timestep {timestep}"
                )
            components.append(row)
        timestep_rows.append(components[0] + components[1] + components[2])
    raw_joint = torch.stack(timestep_rows)
    aggregate_joint = sum(aggregated_layers)
    if any(vector.numel() != channels for vector in aggregated_layers):
        raise ValueError(f"{score_file}: aggregate channel counts differ")
    raw_sum = raw_joint.sum(0)
    rank_agreement = float(torch.corrcoef(torch.stack([
        percentile_ranks(raw_sum), percentile_ranks(aggregate_joint)
    ]))[0, 1])
    cosine = float(F.cosine_similarity(raw_sum[None], aggregate_joint[None]))
    result = {
        "format_version": 1,
        "label": label,
        "source": str(score_file.resolve()),
        "source_size": score_file.stat().st_size,
        "block": block,
        "timesteps": timesteps,
        "channels": channels,
        "raw_joint": raw_joint,
        "aggregate_joint": aggregate_joint,
        "saved_vs_raw_sum_spearman": rank_agreement,
        "saved_vs_raw_sum_cosine": cosine,
    }
    del payload
    gc.collect()
    return result


def save_capture(capture: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(capture, temporary)
    os.replace(temporary, output)


def load_capture(path: Path) -> dict:
    capture = torch.load(path, map_location="cpu", weights_only=False)
    if capture.get("format_version") != 1:
        raise ValueError(f"{path}: unsupported capture format")
    for key in ("label", "source", "block", "channels", "raw_joint", "aggregate_joint"):
        if key not in capture:
            raise ValueError(f"{path}: missing {key}")
    raw = torch.as_tensor(capture["raw_joint"], dtype=torch.float64)
    aggregate = torch.as_tensor(capture["aggregate_joint"], dtype=torch.float64)
    if raw.ndim != 2 or aggregate.shape != raw.shape[1:]:
        raise ValueError(f"{path}: invalid joint score shapes")
    if not torch.isfinite(raw).all() or not torch.isfinite(aggregate).all():
        raise ValueError(f"{path}: non-finite scores")
    capture["raw_joint"] = raw
    capture["aggregate_joint"] = aggregate
    return capture


def build_consensus_plan(args) -> tuple[dict, dict]:
    captures = [load_capture(path) for path in args.capture]
    labels = [capture["label"] for capture in captures]
    if len(set(labels)) != len(labels):
        raise ValueError("capture labels must be unique")
    if len(captures) < 3:
        raise ValueError("at least three independent captures are required")
    by_label = {capture["label"]: capture for capture in captures}
    if args.primary_label not in by_label:
        raise ValueError(f"primary label {args.primary_label!r} not found")
    if any(capture["block"] != args.block for capture in captures):
        raise ValueError("capture block does not match --block")
    channels = captures[0]["channels"]
    if any(capture["channels"] != channels for capture in captures):
        raise ValueError("capture channel counts differ")
    if not 0 < args.screen_fraction < 1:
        raise ValueError("screen fraction must be in (0, 1)")
    if not 0 < args.temporal_frequency <= 1:
        raise ValueError("temporal frequency must be in (0, 1]")
    if not 0 <= args.risk_lambda <= 1:
        raise ValueError("risk lambda must be in [0, 1]")
    if not 1 <= args.group_size < channels:
        raise ValueError("group size must be between 1 and channels-1")

    screen_count = round(channels * args.screen_fraction)
    capture_masks = [
        stable_bottom_mask(capture["aggregate_joint"], screen_count)
        for capture in captures
    ]
    unanimous = torch.stack(capture_masks).all(0)
    primary = by_label[args.primary_label]
    raw = primary["raw_joint"]
    timestep_masks = torch.stack([
        stable_bottom_mask(row, screen_count) for row in raw
    ])
    frequency = timestep_masks.float().mean(0)
    mean_damage = raw.sum(0)
    timestep_ranks = torch.stack([percentile_ranks(row) for row in raw])
    risk = torch.quantile(timestep_ranks, 0.90, dim=0)
    robust = (
        (1 - args.risk_lambda) * percentile_ranks(mean_damage)
        + args.risk_lambda * risk
    )
    robust_mask = stable_bottom_mask(robust, screen_count)
    persistent = frequency >= args.temporal_frequency
    eligible = unanimous & persistent & robust_mask
    eligible_indices = torch.where(eligible)[0]
    if eligible_indices.numel() < args.group_size:
        raise ValueError(
            f"only {eligible_indices.numel()} consensus channels qualify; "
            f"need {args.group_size}; refusing to backfill"
        )
    selected_by_damage = eligible_indices[
        torch.argsort(mean_damage[eligible_indices], stable=True)[:args.group_size]
    ]
    consensus_indices = selected_by_damage.sort().values

    base_plan = json.loads(args.base_plan.read_text())
    if base_plan.get("format_version") != 1:
        raise ValueError("base plan format_version must be 1")
    block_entry = base_plan.get("blocks", {}).get(str(args.block))
    if block_entry is None or block_entry.get("channels") != channels:
        raise ValueError("base plan block/channels do not match captures")
    if base_plan.get("preparation", {}).get("group_size") != args.group_size:
        raise ValueError("base plan group size does not match")
    expected_mean = stable_bottom_mask(mean_damage, args.group_size)
    base_mean = torch.zeros(channels, dtype=torch.bool)
    base_mean[torch.tensor(
        block_entry["candidates"]["fisher_low"]["indices"], dtype=torch.long
    )] = True
    if not torch.equal(expected_mean, base_mean):
        raise ValueError("base-plan Fisher mask differs from primary compact capture")

    energy = group_magnitude_energy(
        args.model_dir, args.block, args.energy_chunk_rows
    )
    existing = block_entry["candidates"]
    selected_set = set(consensus_indices.tolist())
    overlaps = {
        name: len(selected_set & set(candidate["indices"]))
        for name, candidate in existing.items()
    }
    consensus_meta = {
        "indices": consensus_indices.tolist(),
        "overlaps": overlaps,
        "predicted_damage_sum": float(mean_damage[consensus_indices].sum()),
        "predicted_damage_fraction": float(
            mean_damage[consensus_indices].sum() / mean_damage.sum()
        ),
        "magnitude_energy_sum": float(energy[consensus_indices].sum()),
        "magnitude_energy_fraction": float(
            energy[consensus_indices].sum() / energy.sum()
        ),
    }
    plan = copy.deepcopy(base_plan)
    for name, overlap in overlaps.items():
        plan["blocks"][str(args.block)]["candidates"][name]["overlaps"][
            "consensus_fisher"
        ] = overlap
    plan["blocks"][str(args.block)]["candidates"][
        "consensus_fisher"
    ] = consensus_meta
    source_metadata = [{
        "label": capture["label"],
        "compact_path": str(path.resolve()),
        "source": capture["source"],
        "source_size": capture.get("source_size"),
        "timesteps": len(capture.get("timesteps", [])),
        "saved_vs_raw_sum_spearman": capture.get("saved_vs_raw_sum_spearman"),
        "saved_vs_raw_sum_cosine": capture.get("saved_vs_raw_sum_cosine"),
    } for path, capture in zip(args.capture, captures)]
    diagnostics = {
        "block": args.block,
        "channels": channels,
        "group_size": args.group_size,
        "screen_fraction": args.screen_fraction,
        "screen_count": screen_count,
        "temporal_frequency_threshold": args.temporal_frequency,
        "risk_lambda": args.risk_lambda,
        "primary_label": args.primary_label,
        "capture_count": len(captures),
        "unanimous_count": int(unanimous.sum()),
        "persistent_count": int(persistent.sum()),
        "robust_bottom_count": int(robust_mask.sum()),
        "eligible_count": int(eligible.sum()),
        "eligible_fraction": float(eligible.float().mean()),
        "selected_count": int(consensus_indices.numel()),
        "selected_fraction": float(consensus_indices.numel() / channels),
        "selected_vs_mean_fisher_overlap": overlaps["fisher_low"],
        "selected_predicted_damage_fraction": consensus_meta[
            "predicted_damage_fraction"
        ],
        "sources": source_metadata,
    }
    plan["preparation"]["consensus"] = diagnostics
    plan["preparation"]["candidate_names"] = (
        list(CANDIDATE_NAMES) + ["consensus_fisher"]
    )
    return plan, diagnostics


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract = subparsers.add_parser("extract")
    extract.add_argument("--score-file", type=Path, required=True)
    extract.add_argument("--label", required=True)
    extract.add_argument("--block", type=int, required=True)
    extract.add_argument("--output", type=Path, required=True)

    build = subparsers.add_parser("build")
    build.add_argument("--capture", type=Path, action="append", required=True)
    build.add_argument("--primary-label", required=True)
    build.add_argument("--base-plan", type=Path, required=True)
    build.add_argument("--model-dir", type=Path, required=True)
    build.add_argument("--block", type=int, required=True)
    build.add_argument("--group-size", type=int, required=True)
    build.add_argument("--screen-fraction", type=float, default=0.20)
    build.add_argument("--temporal-frequency", type=float, default=0.90)
    build.add_argument("--risk-lambda", type=float, default=0.25)
    build.add_argument("--energy-chunk-rows", type=int, default=128)
    build.add_argument("--output-plan", type=Path, required=True)
    build.add_argument("--output-diagnostics", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "extract":
        if args.block < 0:
            raise ValueError("block must be nonnegative")
        capture = load_joint_capture(
            args.score_file, args.label, args.block
        )
        save_capture(capture, args.output)
        print(json.dumps({
            "label": capture["label"],
            "block": capture["block"],
            "timesteps": len(capture["timesteps"]),
            "channels": capture["channels"],
            "output": str(args.output),
        }))
        return
    plan, diagnostics = build_consensus_plan(args)
    write_json(args.output_plan, plan)
    write_json(args.output_diagnostics, diagnostics)
    print(json.dumps({
        "eligible_count": diagnostics["eligible_count"],
        "selected_count": diagnostics["selected_count"],
        "output_plan": str(args.output_plan),
    }))


if __name__ == "__main__":
    main()
