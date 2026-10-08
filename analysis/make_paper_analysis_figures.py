"""Rebuild paper figures from the checked-in analysis result files."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "paper_figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def block_stability() -> None:
    source = ROOT / "results/layerwise_analysis/block_metrics.csv"
    with source.open(newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["dataset"] == "independent_2048_256steps"
        ]
    rows.sort(key=lambda row: int(row["block"]))
    blocks = np.array([int(row["block"]) for row in rows])
    static = np.array([float(row["static_prune_jaccard_mean"]) for row in rows])
    bucket = static + np.array([float(row["bucket4_gain_over_static"]) for row in rows])

    fig, ax = plt.subplots(figsize=(7.0, 2.8), constrained_layout=True)
    ax.axvspan(4.5, 9.5, color="#e9b777", alpha=0.28, lw=0, label="blocks 5--9")
    ax.axvspan(14.5, 19.5, color="#b4d6bd", alpha=0.29, lw=0, label="blocks 15--19")
    ax.plot(blocks, static, marker="o", markersize=2.5, lw=1.6, color="#255681", label="one static mask")
    ax.plot(blocks, bucket, marker="s", markersize=2.4, lw=1.5, color="#b04a37", label="four timestep buckets")
    ax.set(xlim=(-0.5, 31.5), ylim=(0.72, 0.96), xlabel="Transformer block", ylabel="Mean mask Jaccard")
    ax.set_xticks(np.arange(0, 32, 4))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=2, loc="lower right", fontsize=7.3, frameon=False)
    save(fig, "primary_block_stability")


def consensus() -> None:
    source = ROOT / "results/pruning_readiness/summary.json"
    data = {round(row["sparsity"], 2): row for row in json.loads(source.read_text())}
    labels = ["20%", "30%"]
    x = np.arange(2)
    series = [
        ("Cross-run mask Jaccard", "independent_pair_mask_jaccard_mean", "#255681"),
        ("Unanimous within budget", "unanimous_prune_coverage", "#5b8d5b"),
        ("Persistent within budget", "temporal_prune_coverage_90", "#d19536"),
        ("Consensus core / budget", "safe_core_coverage_of_target", "#ad514b"),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 2.8), constrained_layout=True)
    width = 0.19
    for j, (label, key, color) in enumerate(series):
        vals = [data[s][key] for s in (0.2, 0.3)]
        ax.bar(x + (j - 1.5) * width, vals, width=width, color=color, label=label)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.0), ylabel="Fraction", xlabel="Nominal per-projection prune threshold")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, loc="upper center", frameon=False, fontsize=7.5)
    save(fig, "cross_run_consensus")


def causal_intervention() -> None:
    source = ROOT / "findings/results/mlp_causal_micro/consensus_block17/aggregate/cross_state_summary.json"
    data = json.loads(source.read_text())["overall"]["candidate_aggregates"]
    methods = [
        ("Consensus\nFisher", "consensus_fisher", "#255681"),
        ("Mean\nFisher", "fisher_low", "#5990ae"),
        ("Magnitude", "magnitude_low", "#d19536"),
        ("Random", "random", "#ad514b"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 4.0), constrained_layout=True)
    xs = np.arange(len(methods))
    colors = [m[2] for m in methods]
    names = [m[0] for m in methods]
    kl = [data[m[1]]["mean_kl_dense_to_ablated"] * 1000 for m in methods]
    nll = [data[m[1]]["mean_target_nll_delta"] for m in methods]
    axes[0].bar(xs, kl, color=colors, width=0.66)
    axes[0].set(ylabel=r"KL ($\times 10^{-3}$)", ylim=(0, 4.25))
    axes[1].bar(xs, nll, color=colors, width=0.66)
    axes[1].set(ylabel="Mean target NLL change", ylim=(0, 0.032))
    for ax in axes:
        ax.set_xticks(xs, names)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    save(fig, "block17_causal_intervention")


if __name__ == "__main__":
    block_stability()
    consensus()
    causal_intervention()
    print(OUT)
