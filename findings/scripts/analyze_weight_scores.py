#!/usr/bin/env python3
"""Relate real LLaDA checkpoint weights to timestep-wise channel Fisher scores."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


CONSUMER_PROJECTIONS = {"ff_out"}
SPARSITIES = (0.2, 0.3)


def ranks(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x)
    result = torch.empty_like(order, dtype=torch.float64)
    result[order] = torch.arange(x.numel(), dtype=torch.float64)
    return result / max(1, x.numel() - 1)


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = ranks(a), ranks(b)
    a, b = a - a.mean(), b - b.mean()
    denominator = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    return float(torch.dot(a, b) / denominator) if denominator else float("nan")


def bottom_mask(x: torch.Tensor, sparsity: float) -> torch.Tensor:
    count = max(1, min(x.numel() - 1, round(x.numel() * sparsity)))
    mask = torch.zeros(x.numel(), dtype=torch.bool)
    mask[torch.topk(x, count, largest=False).indices] = True
    return mask


def jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    union = torch.logical_or(a, b).sum().item()
    return float(torch.logical_and(a, b).sum().item() / union) if union else 1.0


def selected_fraction(values: torch.Tensor, mask: torch.Tensor) -> float:
    denominator = values.double().sum()
    return float(values.double()[mask].sum() / denominator) if denominator > 0 else float("nan")


def projection_axis_energy(weight: torch.Tensor, projection: str) -> tuple[torch.Tensor, torch.Tensor]:
    weight = weight.float()
    reduction = 0 if projection in CONSUMER_PROJECTIONS else 1
    energy = weight.square().sum(dim=reduction)
    magnitude = weight.abs().mean(dim=reduction)
    return energy.cpu(), magnitude.cpu()


def depth_region(block: int) -> str:
    if block <= 3:
        return "blocks_0_3"
    if block <= 9:
        return "blocks_4_9"
    if block <= 19:
        return "blocks_10_19"
    return "blocks_20_31"


def mean_rows(rows: list[dict], keys: list[str]) -> dict[str, float]:
    return {key: float(np.nanmean([float(row[key]) for row in rows])) for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-file", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--risk-lambda", type=float, default=0.25)
    args = parser.parse_args()

    with args.score_file.open("rb") as handle:
        scores = pickle.load(handle)
    index = json.loads((args.model_dir / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    timesteps = sorted(int(t) for t in scores["timesteps"])
    rows = []

    for layer in scores["layer_order"]:
        projection = layer.rsplit(".", 1)[-1]
        block = int(layer.split(".blocks.", 1)[1].split(".", 1)[0])
        weight_name = f"{layer}.weight"
        shard = args.model_dir / weight_map[weight_name]
        with safe_open(shard, framework="pt", device="cpu") as handle:
            weight = handle.get_tensor(weight_name)
        weight_rows, weight_columns = weight.shape
        weight_parameters = weight.numel()
        energy, magnitude = projection_axis_energy(weight, projection)
        del weight

        timestep_scores = torch.stack([
            scores["raw"][layer][t].detach().float().cpu() for t in timesteps
        ])
        mean_damage = timestep_scores.sum(0)
        timestep_ranks = torch.stack([ranks(row).float() for row in timestep_scores])
        risk = torch.quantile(timestep_ranks, 0.90, dim=0)
        robust_score = (1.0 - args.risk_lambda) * ranks(mean_damage).float() + args.risk_lambda * risk
        if mean_damage.numel() != energy.numel():
            raise ValueError(f"{layer}: score channels {mean_damage.numel()} != weight-axis channels {energy.numel()}")

        row = {
            "layer": layer,
            "block": block,
            "depth_region": depth_region(block),
            "projection": projection,
            "score_axis": "input" if projection in CONSUMER_PROJECTIONS else "output",
            "channels": mean_damage.numel(),
            "weight_rows": weight_rows,
            "weight_columns": weight_columns,
            "weight_parameters": weight_parameters,
            "weight_rms": float(torch.sqrt(energy.sum() / weight_parameters)),
            "fisher_energy_spearman": spearman(mean_damage, energy),
            "fisher_absmean_spearman": spearman(mean_damage, magnitude),
        }
        for sparsity in SPARSITIES:
            suffix = str(int(100 * sparsity))
            fisher_mask = bottom_mask(mean_damage, sparsity)
            magnitude_mask = bottom_mask(energy, sparsity)
            robust_mask = bottom_mask(robust_score, sparsity)
            top_mask = bottom_mask(-mean_damage, sparsity)
            row[f"fisher_magnitude_jaccard_s{suffix}"] = jaccard(fisher_mask, magnitude_mask)
            row[f"fisher_robust_jaccard_s{suffix}"] = jaccard(fisher_mask, robust_mask)
            row[f"fisher_pruned_damage_fraction_s{suffix}"] = selected_fraction(mean_damage, fisher_mask)
            row[f"magnitude_pruned_damage_fraction_s{suffix}"] = selected_fraction(mean_damage, magnitude_mask)
            row[f"robust_pruned_damage_fraction_s{suffix}"] = selected_fraction(mean_damage, robust_mask)
            row[f"fisher_pruned_weight_energy_fraction_s{suffix}"] = selected_fraction(energy, fisher_mask)
            row[f"magnitude_pruned_weight_energy_fraction_s{suffix}"] = selected_fraction(energy, magnitude_mask)
            row[f"top_damage_concentration_s{suffix}"] = selected_fraction(mean_damage, top_mask)
        rows.append(row)
        del energy, magnitude, timestep_scores, timestep_ranks, mean_damage, risk, robust_score

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "weight_score_by_layer.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metric_keys = [
        key for key, value in rows[0].items()
        if isinstance(value, (int, float)) and key not in {
            "block", "channels", "weight_rows", "weight_columns", "weight_parameters"
        }
    ]
    projection_groups = defaultdict(list)
    region_groups = defaultdict(list)
    for row in rows:
        projection_groups[row["projection"]].append(row)
        region_groups[row["depth_region"]].append(row)
    summary = {
        "inputs": {
            "score_file": str(args.score_file.resolve()),
            "model_dir": str(args.model_dir.resolve()),
            "timesteps": timesteps,
            "risk_lambda": args.risk_lambda,
            "sparsities": list(SPARSITIES),
        },
        "definitions": {
            "producer_axis": "rows/output channels for attn_out, q_proj, k_proj, v_proj, ff_proj, up_proj",
            "consumer_axis": "columns/input channels for ff_out",
            "robust_score": "(1-lambda)*rank(mean_damage)+lambda*Q0.90(timestep_rank)",
            "fraction_metrics": "fraction of total per-layer Fisher damage or squared weight energy selected by the named mask",
            "aggregation": "unweighted mean over layer rows unless a field says otherwise",
        },
        "layers": len(rows),
        "global_layer_mean": mean_rows(rows, metric_keys),
        "by_projection": {
            key: {"layers": len(group), **mean_rows(group, metric_keys)}
            for key, group in sorted(projection_groups.items())
        },
        "by_depth_region": {
            key: {"layers": len(group), **mean_rows(group, metric_keys)}
            for key, group in sorted(region_groups.items())
        },
    }
    (args.output_dir / "weight_score_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
    print(json.dumps({"layers": len(rows), "outputs": [str(csv_path), str(args.output_dir / 'weight_score_summary.json')]}, indent=2))


if __name__ == "__main__":
    main()
