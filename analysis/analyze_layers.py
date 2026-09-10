#!/usr/bin/env python3
"""Summarize timestep pruning behavior separately for every transformer block."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


METRICS = (
    "early_late_spearman",
    "adjacent_spearman_mean",
    "static_prune_jaccard_mean",
    "bucket4_gain_over_static",
    "normalized_channel_cv_median",
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate(rows: list[dict[str, str]], keys: tuple[str, ...]) -> list[dict[str, object]]:
    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output: list[dict[str, object]] = []
    for group, members in sorted(groups.items()):
        record: dict[str, object] = dict(zip(keys, group))
        record["layers"] = len(members)
        for metric in METRICS:
            values = [float(row[metric]) for row in members]
            record[metric] = mean(values)
        output.append(record)
    return output


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify(row: dict[str, object]) -> str:
    static = float(row["static_prune_jaccard_mean"])
    gain = float(row["bucket4_gain_over_static"])
    cv = float(row["normalized_channel_cv_median"])
    if static >= 0.84 and cv <= 0.30:
        return "static-friendly"
    if gain >= 0.08 or static < 0.75:
        return "protect-or-bucket"
    return "moderate-drift"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layer_metrics", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--primary", default="independent_2048_256steps")
    args = parser.parse_args()

    rows = read_rows(args.layer_metrics)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    block_rows = aggregate(rows, ("dataset", "block"))
    block_projection_rows = aggregate(rows, ("dataset", "block", "projection"))
    for row in block_rows:
        row["classification"] = classify(row)
    for row in block_projection_rows:
        row["classification"] = classify(row)
    write_csv(args.output_dir / "block_metrics.csv", block_rows)
    write_csv(args.output_dir / "block_projection_metrics.csv", block_projection_rows)

    primary = [row for row in block_rows if row["dataset"] == args.primary]
    trajectory = {
        int(str(row["block"])): row
        for row in block_rows
        if row["dataset"] == "trajectory_2048"
    }
    primary_sorted_static = sorted(primary, key=lambda row: float(row["static_prune_jaccard_mean"]))
    primary_sorted_gain = sorted(primary, key=lambda row: float(row["bucket4_gain_over_static"]), reverse=True)
    projection_primary = [
        row for row in block_projection_rows if row["dataset"] == args.primary
    ]

    lines = [
        "# Layer-by-layer pruning analysis",
        "",
        f"Primary capture: `{args.primary}`. Metrics use a 50% channel-prune threshold.",
        "The classification is a diagnostic recommendation, not a measured quality result.",
        "",
        "## Every transformer block",
        "",
        "| Block | Adjacent rank | Early/late rank | Static overlap | 4-bucket gain | Identity CV | Trajectory static overlap | Diagnostic |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in sorted(primary, key=lambda item: int(str(item["block"]))):
        block = int(str(row["block"]))
        tr = trajectory.get(block)
        trajectory_static = float(tr["static_prune_jaccard_mean"]) if tr else float("nan")
        lines.append(
            f"| {block} | {float(row['adjacent_spearman_mean']):.3f} | "
            f"{float(row['early_late_spearman']):.3f} | {float(row['static_prune_jaccard_mean']):.3f} | "
            f"{float(row['bucket4_gain_over_static']):+.3f} | {float(row['normalized_channel_cv_median']):.3f} | "
            f"{trajectory_static:.3f} | {row['classification']} |"
        )

    lines += [
        "",
        "## Extremes",
        "",
        "Lowest static agreement: "
        + ", ".join(
            f"block {row['block']} ({float(row['static_prune_jaccard_mean']):.3f})"
            for row in primary_sorted_static[:5]
        )
        + ".",
        "",
        "Largest four-bucket gain: "
        + ", ".join(
            f"block {row['block']} ({float(row['bucket4_gain_over_static']):+.3f})"
            for row in primary_sorted_gain[:5]
        )
        + ".",
        "",
        "## Per-projection extremes",
        "",
        "| Projection | Most timestep-sensitive block | Static overlap | Best static block | Static overlap |",
        "|---|---:|---:|---:|---:|",
    ]
    for projection in sorted({str(row["projection"]) for row in projection_primary}):
        selected = [row for row in projection_primary if row["projection"] == projection]
        ordered = sorted(selected, key=lambda row: float(row["static_prune_jaccard_mean"]))
        lines.append(
            f"| {projection} | {ordered[0]['block']} | {float(ordered[0]['static_prune_jaccard_mean']):.3f} | "
            f"{ordered[-1]['block']} | {float(ordered[-1]['static_prune_jaccard_mean']):.3f} |"
        )

    lines += [
        "",
        "## Reading the metrics",
        "",
        "- `Adjacent rank` measures smoothness between neighboring diffusion timesteps.",
        "- `Early/late rank` measures full-trajectory change in channel ordering.",
        "- `Static overlap` measures agreement between each timestep's bottom-half channels and one aggregate mask.",
        "- `4-bucket gain` is the overlap improvement from four contiguous masks; it is not an accuracy or speed measurement.",
        "- `Identity CV` removes timestep-wide scale first, then measures channel-identity drift.",
        "",
        "Full values for all seven projections in all 32 blocks are in `block_projection_metrics.csv`.",
    ]
    (args.output_dir / "LAYER_REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
