#!/usr/bin/env python3
"""Analyze whether the same input channels stay active across timesteps."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


LAYER_RE = re.compile(r"\.blocks\.(\d+)\.([^.]+)$")


def ranks(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x, dim=1)
    result = torch.empty_like(order, dtype=torch.float32)
    result.scatter_(1, order, torch.arange(x.shape[1], dtype=torch.float32).expand_as(result))
    return result


def row_correlation(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x, y = x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
    return (x * y).sum(1) / (torch.linalg.vector_norm(x, dim=1) * torch.linalg.vector_norm(y, dim=1)).clamp_min(1e-30)


def bottom_masks(x: torch.Tensor, fraction: float) -> torch.Tensor:
    count = max(1, min(x.shape[1] - 1, round(x.shape[1] * fraction)))
    result = torch.zeros_like(x, dtype=torch.bool)
    result.scatter_(1, torch.topk(x, count, dim=1, largest=False).indices, True)
    return result


def mean_jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    intersection = torch.logical_and(a, b).sum(1).float()
    union = torch.logical_or(a, b).sum(1).float().clamp_min(1)
    return float((intersection / union).mean())


def vector_spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(row_correlation(ranks(a[None])[0:1], ranks(b[None])[0:1])[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kfac_file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sampled-timesteps", type=int, default=64)
    parser.add_argument("--low-fraction", type=float, default=0.2)
    args = parser.parse_args()

    payload = torch.load(args.kfac_file, map_location="cpu", weights_only=False, mmap=True)
    first = next(iter(payload))
    all_timesteps = sorted(int(t) for t in payload[first])
    indices = np.linspace(0, len(all_timesteps) - 1, min(args.sampled_timesteps, len(all_timesteps)), dtype=int)
    timesteps = [all_timesteps[i] for i in sorted(set(indices.tolist()))]
    output = []
    for name, by_timestep in payload.items():
        match = LAYER_RE.search(name)
        if not match:
            continue
        activation = torch.stack([by_timestep[t]["diag_A"].detach().float() for t in timesteps])
        input_damage = torch.stack([
            0.5 * by_timestep[t]["diag_A"].detach().float() * by_timestep[t]["diag_WtGW"].detach().float()
            for t in timesteps
        ])
        activation_rank = ranks(activation)
        low_activation = bottom_masks(activation, args.low_fraction)
        low_damage = bottom_masks(input_damage, args.low_fraction)
        frequency = low_activation.float().mean(0)
        normalized = activation / activation.mean(1, keepdim=True).clamp_min(1e-30)
        channel_cv = normalized.std(0, unbiased=False) / normalized.mean(0).clamp_min(1e-30)
        count = low_activation.shape[1] * args.low_fraction
        output.append({
            "layer": name,
            "block": int(match.group(1)),
            "projection": match.group(2),
            "input_channels": activation.shape[1],
            "available_timesteps": len(all_timesteps),
            "sampled_timesteps": len(timesteps),
            "timestep_min": timesteps[0],
            "timestep_max": timesteps[-1],
            "activation_adjacent_spearman": float(row_correlation(activation_rank[:-1], activation_rank[1:]).mean()),
            "activation_early_late_spearman": float(row_correlation(activation_rank[:1], activation_rank[-1:])[0]),
            "low_activation_adjacent_jaccard": mean_jaccard(low_activation[:-1], low_activation[1:]),
            "low_activation_early_late_jaccard": mean_jaccard(low_activation[:1], low_activation[-1:]),
            "persistent_low_activation_90_coverage": float((frequency >= 0.9).sum().item() / count),
            "persistent_low_activation_100_coverage": float((frequency == 1).sum().item() / count),
            "activation_identity_cv_median": float(channel_cv.median()),
            "aggregate_activation_vs_input_damage_spearman": vector_spearman(activation.sum(0), input_damage.sum(0)),
            "low_activation_vs_low_damage_jaccard": mean_jaccard(
                bottom_masks(activation.sum(0, keepdim=True), args.low_fraction),
                bottom_masks(input_damage.sum(0, keepdim=True), args.low_fraction),
            ),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "activation_stability_by_layer.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in output:
        groups[row["projection"]].append(row)
    metrics = list(output[0])[8:]
    projections = []
    for projection, members in sorted(groups.items()):
        projections.append({"projection": projection, "layers": len(members), **{
            metric: float(np.mean([row[metric] for row in members])) for metric in metrics
        }})
    with (args.output_dir / "activation_stability_by_projection.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(projections[0]))
        writer.writeheader()
        writer.writerows(projections)
    summary = {"kfac_file": str(args.kfac_file), "layers": len(output), "available_timesteps": len(all_timesteps),
               "sampled_timestep_values": timesteps, "low_fraction": args.low_fraction,
               **{metric: float(np.mean([row[metric] for row in output])) for metric in metrics}}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
