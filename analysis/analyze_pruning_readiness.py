#!/usr/bin/env python3
"""Measure consensus and uncertainty before committing to pruning masks."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import pickle
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch


LAYER_RE = re.compile(r"\.blocks\.(\d+)\.([^.]+)$")


def bottom_mask(x: torch.Tensor, sparsity: float) -> torch.Tensor:
    count = max(1, min(x.numel() - 1, round(x.numel() * sparsity)))
    mask = torch.zeros(x.numel(), dtype=torch.bool)
    mask[torch.topk(x, count, largest=False).indices] = True
    return mask


def rank_percentile(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x)
    ranks = torch.empty_like(x, dtype=torch.float32)
    ranks[order] = torch.arange(x.numel(), dtype=torch.float32)
    return ranks / max(1, x.numel() - 1)


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra, rb = rank_percentile(a).double(), rank_percentile(b).double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float(torch.dot(ra, rb) / (torch.linalg.vector_norm(ra) * torch.linalg.vector_norm(rb)))


def jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    union = torch.logical_or(a, b).sum().item()
    return float(torch.logical_and(a, b).sum().item() / union) if union else 1.0


def layer_parts(name: str) -> tuple[int, str]:
    match = LAYER_RE.search(name)
    if not match:
        raise ValueError(f"unrecognized layer name: {name}")
    return int(match.group(1)), match.group(2)


def load_aggregates(path: Path) -> tuple[list[str], dict[str, torch.Tensor]]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    names = list(payload["layer_order"])
    values = {name: payload["aggregated"][name].detach().float().cpu().clone() for name in names}
    del payload
    gc.collect()
    return names, values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--independent", type=Path, action="append", required=True)
    parser.add_argument("--sparsity", type=float, action="append", default=[])
    parser.add_argument("--risk-lambda", type=float, default=0.25)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sparsities = args.sparsity or [0.2, 0.3]

    independent = []
    names = None
    for path in args.independent:
        current_names, aggregate = load_aggregates(path)
        names = current_names if names is None else names
        independent.append(aggregate)

    with args.primary.open("rb") as handle:
        primary = pickle.load(handle)
    timesteps = sorted(int(t) for t in primary["timesteps"])
    output_rows = []
    for name in names or []:
        block, projection = layer_parts(name)
        x = torch.stack([primary["raw"][name][t].detach().float().cpu() for t in timesteps])
        mean_score = x.sum(0)
        time_ranks = torch.stack([rank_percentile(row) for row in x])
        risk = torch.quantile(time_ranks, 0.90, dim=0)
        robust = (1 - args.risk_lambda) * rank_percentile(mean_score) + args.risk_lambda * risk
        aggregates = [capture[name] for capture in independent]

        for sparsity in sparsities:
            timestep_masks = torch.stack([bottom_mask(row, sparsity) for row in x])
            frequency = timestep_masks.float().mean(0)
            aggregate_masks = [bottom_mask(value, sparsity) for value in aggregates]
            pair_j = [jaccard(aggregate_masks[i], aggregate_masks[j]) for i, j in combinations(range(len(aggregate_masks)), 2)]
            pair_r = [spearman(aggregates[i], aggregates[j]) for i, j in combinations(range(len(aggregates)), 2)]
            votes = torch.stack(aggregate_masks).sum(0)
            n_prune = aggregate_masks[0].sum().item()
            mean_mask = bottom_mask(mean_score, sparsity)
            robust_mask = bottom_mask(robust, sparsity)
            safe_core = (votes == len(aggregate_masks)) & (frequency >= 0.9) & robust_mask
            output_rows.append({
                "sparsity": sparsity,
                "layer": name,
                "block": block,
                "projection": projection,
                "channels": x.shape[1],
                "independent_pair_spearman_mean": float(np.mean(pair_r)),
                "independent_pair_mask_jaccard_mean": float(np.mean(pair_j)),
                "unanimous_prune_coverage": float((votes == len(aggregate_masks)).sum().item() / n_prune),
                "unanimous_keep_fraction": float((votes == 0).float().mean()),
                "temporal_prune_coverage_90": float((frequency >= 0.9).sum().item() / n_prune),
                "temporal_prune_coverage_100": float((frequency == 1.0).sum().item() / n_prune),
                "temporally_uncertain_fraction": float(((frequency > 0.1) & (frequency < 0.9)).float().mean()),
                "mean_vs_robust_mask_jaccard": jaccard(mean_mask, robust_mask),
                "safe_core_fraction_of_layer": float(safe_core.float().mean()),
                "safe_core_coverage_of_target": float(safe_core.sum().item() / n_prune),
            })
        del x, mean_score, time_ranks, risk, robust

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "readiness_by_layer.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    summaries = []
    for sparsity in sparsities:
        chosen = [row for row in output_rows if row["sparsity"] == sparsity]
        summary = {"sparsity": sparsity, "layers": len(chosen)}
        for key in (
            "independent_pair_spearman_mean", "independent_pair_mask_jaccard_mean",
            "unanimous_prune_coverage", "unanimous_keep_fraction",
            "temporal_prune_coverage_90", "temporal_prune_coverage_100",
            "temporally_uncertain_fraction", "mean_vs_robust_mask_jaccard",
            "safe_core_fraction_of_layer", "safe_core_coverage_of_target",
        ):
            summary[key] = float(np.mean([row[key] for row in chosen]))
        summaries.append(summary)
    (args.output_dir / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")

    groups: dict[tuple[float, str], list[dict]] = defaultdict(list)
    for row in output_rows:
        groups[(row["sparsity"], row["projection"])].append(row)
    projection_rows = []
    for (sparsity, projection), members in sorted(groups.items()):
        projection_rows.append({
            "sparsity": sparsity,
            "projection": projection,
            "independent_mask_jaccard": float(np.mean([m["independent_pair_mask_jaccard_mean"] for m in members])),
            "unanimous_prune_coverage": float(np.mean([m["unanimous_prune_coverage"] for m in members])),
            "temporal_prune_coverage_90": float(np.mean([m["temporal_prune_coverage_90"] for m in members])),
            "temporally_uncertain_fraction": float(np.mean([m["temporally_uncertain_fraction"] for m in members])),
            "mean_vs_robust_mask_jaccard": float(np.mean([m["mean_vs_robust_mask_jaccard"] for m in members])),
            "safe_core_fraction_of_layer": float(np.mean([m["safe_core_fraction_of_layer"] for m in members])),
            "safe_core_coverage_of_target": float(np.mean([m["safe_core_coverage_of_target"] for m in members])),
        })
    with (args.output_dir / "readiness_by_projection.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(projection_rows[0]))
        writer.writeheader()
        writer.writerows(projection_rows)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
