#!/usr/bin/env python3
"""Plot actual activation and gradient magnitudes from trajectory K-FAC data."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


LAYER_RE = re.compile(r"\.blocks\.(\d+)\.([^.]*)$")
METRICS = {
    "input_activation_rms": ("diag_A", "Input activation RMS", r"$\sqrt{\mathrm{mean}(\mathrm{diag}(A))}$"),
    "output_gradient_rms": ("diag_G", "Output-gradient RMS", r"$\sqrt{\mathrm{mean}(\mathrm{diag}(G))}$"),
    "projected_activation_rms": ("diag_WAW", "Weight-projected activation RMS", r"$\sqrt{\mathrm{mean}(\mathrm{diag}(WAW^T))}$"),
    "backprojected_gradient_rms": ("diag_WtGW", "Weight-backprojected gradient RMS", r"$\sqrt{\mathrm{mean}(\mathrm{diag}(W^TG W))}$"),
}
PROJECTIONS = ["attn_out", "q_proj", "k_proj", "v_proj", "ff_proj", "up_proj", "ff_out"]


def layer_parts(name: str) -> tuple[int, str]:
    match = LAYER_RE.search(name)
    return (int(match.group(1)), match.group(2)) if match else (-1, name.rsplit(".", 1)[-1])


def rms_diagonal(value: torch.Tensor) -> float:
    mean = value.detach().float().mean().clamp_min(1e-30)
    return float(torch.sqrt(mean))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kfac_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = torch.load(
        args.kfac_file,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    first_layer = next(iter(payload))
    timesteps = sorted(int(t) for t in payload[first_layer])
    values: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    block_values: dict[tuple[str, int, int], list[float]] = defaultdict(list)

    for layer_name, by_timestep in payload.items():
        block, projection = layer_parts(layer_name)
        if projection not in PROJECTIONS:
            continue
        for timestep in timesteps:
            entry = by_timestep[timestep]
            for metric, (source, _, _) in METRICS.items():
                magnitude = rms_diagonal(entry[source])
                values[(metric, projection, timestep)].append(magnitude)
                block_values[(metric, block, timestep)].append(magnitude)

    rows = []
    for metric in METRICS:
        for projection in PROJECTIONS:
            for timestep in timesteps:
                samples = np.asarray(values[(metric, projection, timestep)], dtype=np.float64)
                rows.append({
                    "metric": metric,
                    "projection": projection,
                    "timestep": timestep,
                    "median": float(np.median(samples)),
                    "q25": float(np.quantile(samples, 0.25)),
                    "q75": float(np.quantile(samples, 0.75)),
                    "mean": float(np.mean(samples)),
                    "minimum": float(np.min(samples)),
                    "maximum": float(np.max(samples)),
                    "layers": samples.size,
                })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    colors = plt.cm.tab10(np.linspace(0, 1, len(PROJECTIONS)))
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)
    for axis, (metric, (_, title, ylabel)) in zip(axes.ravel(), METRICS.items()):
        for projection, color in zip(PROJECTIONS, colors):
            selected = [row for row in rows if row["metric"] == metric and row["projection"] == projection]
            median = np.asarray([row["median"] for row in selected])
            q25 = np.asarray([row["q25"] for row in selected])
            q75 = np.asarray([row["q75"] for row in selected])
            axis.plot(timesteps, median, color=color, linewidth=2, label=projection)
            axis.fill_between(timesteps, q25, q75, color=color, alpha=0.10)
        axis.set_yscale("log")
        axis.set_title(title)
        axis.set_xlabel("Diffusion timestep")
        axis.set_ylabel(ylabel + " (raw value, log scale)")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(ncol=2, fontsize=8)
    fig.suptitle("LLaDA-8B trajectory: actual activation and gradient magnitudes", fontsize=16)
    fig.savefig(args.output, dpi=180)
    fig.savefig(args.output.with_suffix(".pdf"))
    plt.close(fig)

    heatmap_output = args.output.with_name(args.output.stem + "_block_heatmaps.png")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    for axis, (metric, (_, title, _)) in zip(axes.ravel(), METRICS.items()):
        matrix = np.full((32, len(timesteps)), np.nan, dtype=np.float64)
        for block in range(32):
            for timestep_index, timestep in enumerate(timesteps):
                samples = np.asarray(block_values[(metric, block, timestep)], dtype=np.float64)
                matrix[block, timestep_index] = np.median(np.log10(np.clip(samples, 1e-30, None)))
        image = axis.imshow(
            matrix,
            origin="lower",
            aspect="auto",
            extent=[timesteps[0], timesteps[-1], 0, 31],
            cmap="magma",
        )
        axis.set_title(title)
        axis.set_xlabel("Diffusion timestep")
        axis.set_ylabel("Transformer block")
        fig.colorbar(image, ax=axis, label="median log10 RMS across projections")
    fig.suptitle("Layerwise activation/gradient magnitude across the trajectory", fontsize=16)
    fig.savefig(heatmap_output, dpi=180)
    fig.savefig(heatmap_output.with_suffix(".pdf"))
    plt.close(fig)

    print(
        f"wrote {args.output}, {args.output.with_suffix('.pdf')}, {csv_path}, "
        f"{heatmap_output}, and {heatmap_output.with_suffix('.pdf')}"
    )


if __name__ == "__main__":
    main()
