#!/usr/bin/env python3
"""Visualize magnitude and ordering changes in trajectory-wise pruning scores."""

from __future__ import annotations

import argparse
import csv
import pickle
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


LAYER_RE = re.compile(r"\.blocks\.(\d+)\.([^.]*)$")


def layer_projection(name: str) -> str:
    match = LAYER_RE.search(name)
    return match.group(2) if match else name.rsplit(".", 1)[-1]


def rank_matrix(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x, dim=1)
    ranks = torch.empty_like(order, dtype=torch.float32)
    values = torch.arange(x.shape[1], dtype=torch.float32).expand_as(ranks)
    ranks.scatter_(1, order, values)
    return ranks


def rowwise_correlation(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(1, keepdim=True)
    y = y - y.mean(1, keepdim=True)
    denominator = torch.linalg.vector_norm(x, dim=1) * torch.linalg.vector_norm(y, dim=1)
    return (x * y).sum(1) / denominator.clamp_min(1e-30)


def bottom_masks(x: torch.Tensor, sparsity: float) -> torch.Tensor:
    count = min(x.shape[1] - 1, max(1, round(x.shape[1] * sparsity)))
    result = torch.zeros_like(x, dtype=torch.bool)
    result.scatter_(1, torch.topk(x, count, dim=1, largest=False).indices, True)
    return result


def mask_jaccard(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    intersection = torch.logical_and(left, right).sum(1)
    union = torch.logical_or(left, right).sum(1)
    return intersection / union.clamp_min(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sparsity", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.sparsity < 1:
        parser.error("--sparsity must be between zero and one")

    with args.score_file.open("rb") as handle:
        payload = pickle.load(handle)  # trusted local experiment artifact
    timesteps = sorted(int(t) for t in payload["timesteps"])
    count = len(timesteps)

    relative_scale: dict[str, list[np.ndarray]] = defaultdict(list)
    adjacent_rank: dict[str, list[np.ndarray]] = defaultdict(list)
    adjacent_mask: dict[str, list[np.ndarray]] = defaultdict(list)
    static_mask: dict[str, list[np.ndarray]] = defaultdict(list)
    similarity_sum = np.zeros((count, count), dtype=np.float64)
    similarity_layers = 0

    for name in payload["layer_order"]:
        raw = payload["raw"][name]
        if not all(t in raw for t in timesteps):
            continue
        projection = layer_projection(name)
        x = torch.stack([raw[t].detach().float().cpu() for t in timesteps])
        scale = x.abs().mean(1).clamp_min(1e-30)
        relative_scale[projection].append((scale / scale.mean()).numpy())

        ranks = rank_matrix(x)
        adjacent_rank[projection].append(rowwise_correlation(ranks[:-1], ranks[1:]).numpy())
        masks = bottom_masks(x, args.sparsity)
        adjacent_mask[projection].append(mask_jaccard(masks[:-1], masks[1:]).numpy())
        aggregate_mask = bottom_masks(x.sum(0, keepdim=True), args.sparsity)[0]
        static_mask[projection].append(mask_jaccard(masks, aggregate_mask[None, :].expand_as(masks)).numpy())

        centered = ranks - ranks.mean(1, keepdim=True)
        normalized = centered / torch.linalg.vector_norm(centered, dim=1, keepdim=True).clamp_min(1e-30)
        similarity_sum += (normalized @ normalized.T).numpy()
        similarity_layers += 1

    projections = ["attn_out", "q_proj", "k_proj", "v_proj", "ff_proj", "up_proj", "ff_out"]
    colors = plt.cm.tab10(np.linspace(0, 1, len(projections)))
    midpoint = (np.asarray(timesteps[:-1]) + np.asarray(timesteps[1:])) / 2

    fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)
    magnitude_ax, adjacent_ax, heatmap_ax, static_ax = axes.ravel()

    rows = []
    for projection, color in zip(projections, colors):
        if projection not in relative_scale:
            continue
        scales = np.stack(relative_scale[projection])
        median = np.median(scales, axis=0)
        lower = np.quantile(scales, 0.25, axis=0)
        upper = np.quantile(scales, 0.75, axis=0)
        magnitude_ax.plot(timesteps, median, label=projection, color=color, linewidth=2)
        magnitude_ax.fill_between(timesteps, lower, upper, color=color, alpha=0.10)

        rank_mean = np.mean(np.stack(adjacent_rank[projection]), axis=0)
        mask_mean = np.mean(np.stack(adjacent_mask[projection]), axis=0)
        adjacent_ax.plot(midpoint, rank_mean, color=color, linewidth=1.8, label=f"{projection} rank")
        adjacent_ax.plot(midpoint, mask_mean, color=color, linewidth=1.2, linestyle="--", alpha=0.85)

        static_mean = np.mean(np.stack(static_mask[projection]), axis=0)
        static_ax.plot(timesteps, static_mean, label=projection, color=color, linewidth=2)

        for index, timestep in enumerate(timesteps):
            rows.append({
                "projection": projection,
                "timestep": timestep,
                "relative_scale_median": float(median[index]),
                "relative_scale_q25": float(lower[index]),
                "relative_scale_q75": float(upper[index]),
                "static_mask_jaccard_mean": float(static_mean[index]),
                "adjacent_rank_mean": "" if index == count - 1 else float(rank_mean[index]),
                "adjacent_mask_jaccard_mean": "" if index == count - 1 else float(mask_mean[index]),
            })

    magnitude_ax.set_yscale("log")
    magnitude_ax.set_title("A. Fisher-score scale over the trajectory")
    magnitude_ax.set_xlabel("Diffusion timestep")
    magnitude_ax.set_ylabel("Layer-normalized mean score (log scale)")
    magnitude_ax.grid(True, which="both", alpha=0.25)
    magnitude_ax.legend(ncol=2, fontsize=8)

    adjacent_ax.set_title("B. Local ordering and 50% prune-mask stability")
    adjacent_ax.set_xlabel("Midpoint of adjacent timesteps")
    adjacent_ax.set_ylabel("Mean similarity (solid=rank, dashed=mask)")
    adjacent_ax.set_ylim(-0.05, 1.02)
    adjacent_ax.grid(True, alpha=0.25)

    similarity = similarity_sum / max(similarity_layers, 1)
    image = heatmap_ax.imshow(
        similarity,
        origin="lower",
        aspect="auto",
        extent=[timesteps[0], timesteps[-1], timesteps[0], timesteps[-1]],
        vmin=0,
        vmax=1,
        cmap="viridis",
    )
    heatmap_ax.set_title("C. Mean timestep-to-timestep rank correlation")
    heatmap_ax.set_xlabel("Diffusion timestep")
    heatmap_ax.set_ylabel("Diffusion timestep")
    fig.colorbar(image, ax=heatmap_ax, label="Spearman correlation")

    static_ax.set_title("D. Agreement with one static aggregate mask")
    static_ax.set_xlabel("Diffusion timestep")
    static_ax.set_ylabel(f"Bottom-{args.sparsity:.0%} mask Jaccard overlap")
    static_ax.set_ylim(0, 1.02)
    static_ax.grid(True, alpha=0.25)
    static_ax.legend(ncol=2, fontsize=8)

    fig.suptitle("LLaDA-8B trajectory-wise pruning-score analysis", fontsize=16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    fig.savefig(args.output.with_suffix(".pdf"))
    plt.close(fig)

    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.save(args.output.with_name(args.output.stem + "_rank_similarity.npy"), similarity.astype(np.float32))
    print(f"wrote {args.output}, {args.output.with_suffix('.pdf')}, and {csv_path}")


if __name__ == "__main__":
    main()
