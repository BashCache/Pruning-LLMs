#!/usr/bin/env python3
"""Memory-conscious analysis of saved timestep-wise Fisher pruning scores.

The score files are trusted pickle files with this schema::

    {"raw": {layer: {timestep: Tensor[channels]}},
     "aggregated": {layer: Tensor[channels]},
     "timesteps": [...], "layer_order": [...]}

Only one pickle is resident at a time.  The retained cross-dataset data is the
small aggregated vector for each layer, not the full timestep history.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


BLOCK_RE = re.compile(r"\.blocks\.(\d+)\.([^.]*)$")
EPS = 1e-30


def parse_dataset(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("dataset must be LABEL=/path/to/pruning_scores.pkl")
    label, path = value.split("=", 1)
    if not label or not path:
        raise argparse.ArgumentTypeError("dataset label and path must be non-empty")
    return label, Path(path).expanduser().resolve()


def layer_parts(name: str) -> tuple[int, str]:
    match = BLOCK_RE.search(name)
    return (int(match.group(1)), match.group(2)) if match else (-1, name.rsplit(".", 1)[-1])


def rankdata(x: torch.Tensor) -> torch.Tensor:
    """Fast ranks; exact ties are rare in positive Fisher scores."""
    order = torch.argsort(x)
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(x.numel(), dtype=torch.float64)
    return ranks


def rank_matrix(x: torch.Tensor) -> torch.Tensor:
    """Rank every row of a [timesteps, channels] matrix in two batched sorts."""
    order = torch.argsort(x, dim=1)
    ranks = torch.empty_like(order, dtype=torch.float32)
    values = torch.arange(x.shape[1], dtype=torch.float32).expand_as(ranks)
    ranks.scatter_(1, order, values)
    return ranks


def rowwise_pearson(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pearson correlation for matching rows, or rows of x versus one y row."""
    x = x.float() - x.float().mean(1, keepdim=True)
    if y.ndim == 1:
        y = y[None, :]
    y = y.float() - y.float().mean(1, keepdim=True)
    denom = torch.linalg.vector_norm(x, dim=1) * torch.linalg.vector_norm(y, dim=1)
    return (x * y).sum(1) / denom.clamp_min(EPS)


def pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.double() - x.double().mean()
    y = y.double() - y.double().mean()
    denom = torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y)
    return float(torch.dot(x, y) / denom) if float(denom) > 0 else float("nan")


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    return pearson(rankdata(x), rankdata(y))


def cosine(x: torch.Tensor, y: torch.Tensor) -> float:
    denom = torch.linalg.vector_norm(x.double()) * torch.linalg.vector_norm(y.double())
    return float(torch.dot(x.double(), y.double()) / denom) if float(denom) > 0 else float("nan")


def bottom_mask(x: torch.Tensor, sparsity: float) -> torch.Tensor:
    n_prune = min(x.numel() - 1, max(1, round(x.numel() * sparsity)))
    mask = torch.zeros(x.numel(), dtype=torch.bool)
    mask[torch.topk(x, n_prune, largest=False).indices] = True
    return mask


def bottom_masks(x: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Batched variant for [timesteps, channels]."""
    n_prune = min(x.shape[1] - 1, max(1, round(x.shape[1] * sparsity)))
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask.scatter_(1, torch.topk(x, n_prune, dim=1, largest=False).indices, True)
    return mask


def jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    union = torch.logical_or(a, b).sum().item()
    return float(torch.logical_and(a, b).sum().item() / union) if union else 1.0


def finite_mean(values: Iterable[float]) -> float:
    vals = [v for v in values if math.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyse_one(label: str, path: Path, sparsity: float):
    with path.open("rb") as handle:
        payload = pickle.load(handle)  # trusted experiment artifact
    required = {"raw", "aggregated", "timesteps", "layer_order"}
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"{path}: missing keys {sorted(missing)}")

    timesteps = sorted(int(t) for t in payload["timesteps"])
    layer_rows: list[dict[str, Any]] = []
    profile_values: dict[tuple[str, int], list[float]] = defaultdict(list)
    retained: dict[str, np.ndarray] = {}

    for name in payload["layer_order"]:
        raw_by_t = payload["raw"][name]
        available = [t for t in timesteps if t in raw_by_t]
        if len(available) < 2:
            continue
        x = torch.stack([raw_by_t[t].detach().float().cpu() for t in available])
        saved = payload["aggregated"][name].detach().float().cpu()
        if x.ndim != 2 or saved.shape != x.shape[1:]:
            raise ValueError(f"{label}/{name}: inconsistent raw/aggregated shapes")

        summed = x.sum(0)
        block, projection = layer_parts(name)
        step_scale = x.abs().mean(1).clamp_min(EPS)
        x_normalized = x / step_scale[:, None]
        channel_mean = x_normalized.mean(0).abs().clamp_min(EPS)
        identity_cv = x_normalized.std(0, unbiased=False) / channel_mean
        static_prune = bottom_mask(summed, sparsity)
        timestep_masks = bottom_masks(x, sparsity)
        ranks = rank_matrix(x)
        summed_rank = rankdata(summed).float()

        adjacent_rank = rowwise_pearson(ranks[:-1], ranks[1:]).tolist()
        static_rank = rowwise_pearson(ranks, summed_rank).tolist()
        adjacent_intersection = torch.logical_and(timestep_masks[:-1], timestep_masks[1:]).sum(1)
        adjacent_union = torch.logical_or(timestep_masks[:-1], timestep_masks[1:]).sum(1)
        adjacent_jaccard = (adjacent_intersection / adjacent_union.clamp_min(1)).tolist()
        static_intersection = torch.logical_and(timestep_masks, static_prune[None, :]).sum(1)
        static_union = torch.logical_or(timestep_masks, static_prune[None, :]).sum(1)
        static_jaccard = (static_intersection / static_union.clamp_min(1)).tolist()
        bucket4_jaccard = []
        for indices in torch.tensor_split(torch.arange(x.shape[0]), 4):
            bucket_prune = bottom_mask(x[indices].sum(0), sparsity)
            intersections = torch.logical_and(timestep_masks[indices], bucket_prune[None, :]).sum(1)
            unions = torch.logical_or(timestep_masks[indices], bucket_prune[None, :]).sum(1)
            bucket4_jaccard.extend((intersections / unions.clamp_min(1)).tolist())

        saved_scale = float(torch.dot(saved.double(), summed.double()) / summed.double().square().sum().clamp_min(EPS))
        layer_rows.append({
            "dataset": label,
            "layer": name,
            "block": block,
            "projection": projection,
            "channels": x.shape[1],
            "timesteps": x.shape[0],
            "score_min": float(x.min()),
            "score_max": float(x.max()),
            "score_nonfinite": int((~torch.isfinite(x)).sum()),
            "scale_max_over_min": float(step_scale.max() / step_scale.min()),
            "early_late_spearman": float(rowwise_pearson(ranks[:1], ranks[-1:])[0]),
            "adjacent_spearman_mean": finite_mean(adjacent_rank),
            "static_spearman_mean": finite_mean(static_rank),
            "early_late_prune_jaccard": jaccard(timestep_masks[0], timestep_masks[-1]),
            "adjacent_prune_jaccard_mean": finite_mean(adjacent_jaccard),
            "static_prune_jaccard_mean": finite_mean(static_jaccard),
            "bucket4_prune_jaccard_mean": finite_mean(bucket4_jaccard),
            "bucket4_gain_over_static": finite_mean(bucket4_jaccard) - finite_mean(static_jaccard),
            "normalized_channel_cv_median": float(identity_cv.median()),
            "saved_vs_sum_spearman": spearman(saved, summed),
            "saved_vs_sum_cosine": cosine(saved, summed),
            "saved_sum_scale": saved_scale,
        })

        mean_scale = float(step_scale.mean())
        for t, value in zip(available, step_scale.tolist()):
            profile_values[(projection, t)].append(value / max(mean_scale, EPS))
        retained[name] = saved.numpy().astype(np.float32, copy=True)
        del x, saved, summed, x_normalized, identity_cv, timestep_masks, ranks

    profile_rows = []
    for (projection, timestep), values in sorted(profile_values.items(), key=lambda item: (item[0][0], item[0][1])):
        profile_rows.append({
            "dataset": label,
            "projection": projection,
            "timestep": timestep,
            "normalized_timestep": timestep / 1000.0,
            "relative_score_mean": float(np.mean(values)),
            "relative_score_median": float(np.median(values)),
            "layers": len(values),
        })

    summary = {
        "label": label,
        "path": str(path),
        "layers": len(layer_rows),
        "timesteps": len(timesteps),
        "timestep_min": min(timesteps),
        "timestep_max": max(timesteps),
        "score_nonfinite": sum(row["score_nonfinite"] for row in layer_rows),
        "early_late_spearman_mean": finite_mean(row["early_late_spearman"] for row in layer_rows),
        "adjacent_spearman_mean": finite_mean(row["adjacent_spearman_mean"] for row in layer_rows),
        "static_prune_jaccard_mean": finite_mean(row["static_prune_jaccard_mean"] for row in layer_rows),
        "bucket4_prune_jaccard_mean": finite_mean(row["bucket4_prune_jaccard_mean"] for row in layer_rows),
        "bucket4_gain_over_static_mean": finite_mean(row["bucket4_gain_over_static"] for row in layer_rows),
        "early_late_prune_jaccard_mean": finite_mean(row["early_late_prune_jaccard"] for row in layer_rows),
        "normalized_channel_cv_median": float(np.median([row["normalized_channel_cv_median"] for row in layer_rows])),
        "saved_vs_sum_spearman_mean": finite_mean(row["saved_vs_sum_spearman"] for row in layer_rows),
        "saved_vs_sum_cosine_mean": finite_mean(row["saved_vs_sum_cosine"] for row in layer_rows),
    }
    del payload
    gc.collect()
    return summary, layer_rows, profile_rows, retained


def compare_datasets(retained: dict[str, dict[str, np.ndarray]], sparsity: float):
    rows = []
    labels = list(retained)
    for i, left in enumerate(labels):
        for right in labels[i + 1 :]:
            common = sorted(set(retained[left]).intersection(retained[right]))
            layer_stats = []
            for name in common:
                a = torch.from_numpy(retained[left][name])
                b = torch.from_numpy(retained[right][name])
                if a.shape != b.shape:
                    continue
                _, projection = layer_parts(name)
                layer_stats.append((
                    projection,
                    spearman(a, b),
                    cosine(a, b),
                    jaccard(bottom_mask(a, sparsity), bottom_mask(b, sparsity)),
                ))
            for projection in ["ALL"] + sorted({item[0] for item in layer_stats}):
                selected = layer_stats if projection == "ALL" else [x for x in layer_stats if x[0] == projection]
                rows.append({
                    "left": left,
                    "right": right,
                    "projection": projection,
                    "layers": len(selected),
                    "spearman_mean": finite_mean(x[1] for x in selected),
                    "cosine_mean": finite_mean(x[2] for x in selected),
                    "prune_jaccard_mean": finite_mean(x[3] for x in selected),
                })
    return rows


def projection_summary(layer_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in layer_rows:
        groups[(row["dataset"], row["projection"])].append(row)
    output = []
    for (dataset, projection), rows in sorted(groups.items()):
        output.append({
            "dataset": dataset,
            "projection": projection,
            "layers": len(rows),
            "early_late_spearman_mean": finite_mean(r["early_late_spearman"] for r in rows),
            "adjacent_spearman_mean": finite_mean(r["adjacent_spearman_mean"] for r in rows),
            "static_prune_jaccard_mean": finite_mean(r["static_prune_jaccard_mean"] for r in rows),
            "bucket4_gain_over_static_mean": finite_mean(r["bucket4_gain_over_static"] for r in rows),
            "early_late_prune_jaccard_mean": finite_mean(r["early_late_prune_jaccard"] for r in rows),
            "normalized_channel_cv_median": float(np.median([r["normalized_channel_cv_median"] for r in rows])),
            "scale_max_over_min_median": float(np.median([r["scale_max_over_min"] for r in rows])),
        })
    return output


def write_report(path: Path, summaries, projection_rows, comparisons, sparsity: float) -> None:
    lines = [
        "# Timestep pruning-score analysis",
        "",
        f"Prune-set overlap uses the bottom {sparsity:.0%} of channels in each layer. Scores are diagonal Fisher damage; lower means safer to prune.",
        "",
        "## Dataset summary",
        "",
        "| Dataset | Steps | Adjacent rank | Early/late rank | Static overlap | 4-bucket gain | Early/late overlap | Identity CV |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['label']} | {row['timesteps']} | {row['adjacent_spearman_mean']:.3f} | "
            f"{row['early_late_spearman_mean']:.3f} | {row['static_prune_jaccard_mean']:.3f} | "
            f"{row['bucket4_gain_over_static_mean']:+.3f} | {row['early_late_prune_jaccard_mean']:.3f} | {row['normalized_channel_cv_median']:.3f} |"
        )
    lines += ["", "## Projection summary", "", "| Dataset | Projection | Early/late rank | Static-mask overlap | Identity CV | Scale range |", "|---|---|---:|---:|---:|---:|"]
    for row in projection_rows:
        lines.append(
            f"| {row['dataset']} | {row['projection']} | {row['early_late_spearman_mean']:.3f} | "
            f"{row['static_prune_jaccard_mean']:.3f} | {row['normalized_channel_cv_median']:.3f} | "
            f"{row['scale_max_over_min_median']:.1f}× |"
        )
    lines += ["", "## Cross-dataset agreement", "", "| Left | Right | Projection | Rank | Prune overlap |", "|---|---|---|---:|---:|"]
    for row in comparisons:
        if row["projection"] == "ALL":
            lines.append(f"| {row['left']} | {row['right']} | all | {row['spearman_mean']:.3f} | {row['prune_jaccard_mean']:.3f} |")
    lines += [
        "",
        "## Interpretation guide",
        "",
        "- High adjacent rank but low early/late rank indicates smooth, systematic timestep drift; contiguous timestep buckets may help.",
        "- High static-mask overlap means a single score summed across calibration timesteps is adequate.",
        "- Identity CV is computed after removing each timestep's global score scale, so it measures channel reordering rather than gradient magnitude alone.",
        "- Only the MLP intermediate axis is directly structurally coupled by these artifacts (`ff_proj` + `up_proj` outputs and `ff_out` inputs).",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", required=True, type=parse_dataset)
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/results/timestep_scores"))
    parser.add_argument("--sparsity", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.sparsity < 1:
        parser.error("--sparsity must be between 0 and 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries, all_layers, all_profiles = [], [], []
    retained: dict[str, dict[str, np.ndarray]] = {}
    for label, path in args.dataset:
        if not path.is_file():
            raise FileNotFoundError(path)
        print(f"analysing {label}: {path}", flush=True)
        summary, layers, profiles, aggregate = analyse_one(label, path, args.sparsity)
        summaries.append(summary)
        all_layers.extend(layers)
        all_profiles.extend(profiles)
        retained[label] = aggregate

    comparisons = compare_datasets(retained, args.sparsity)
    projection_rows = projection_summary(all_layers)
    write_csv(args.output_dir / "layer_metrics.csv", all_layers)
    write_csv(args.output_dir / "projection_metrics.csv", projection_rows)
    write_csv(args.output_dir / "timestep_profiles.csv", all_profiles)
    write_csv(args.output_dir / "dataset_comparisons.csv", comparisons)
    (args.output_dir / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=True) + "\n")
    write_report(args.output_dir / "REPORT.md", summaries, projection_rows, comparisons, args.sparsity)
    print(f"wrote analysis to {args.output_dir}")


if __name__ == "__main__":
    main()
