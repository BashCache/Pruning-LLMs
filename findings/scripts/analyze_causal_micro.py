#!/usr/bin/env python3
"""Aggregate causal micro-interventions across fixed corrupted states."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


CORE_CANDIDATES = ("fisher_low", "fisher_high", "magnitude_low", "random")
METRICS = (
    "target_nll_delta",
    "kl_dense_to_ablated",
    "js_divergence",
    "max_abs_logit_delta",
)


def spearman(left: list[float], right: list[float]) -> float:
    a = rankdata(np.asarray(left, dtype=np.float64))
    b = rankdata(np.asarray(right, dtype=np.float64))
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def load_run(path: Path, candidates: tuple[str, ...]) -> list[dict]:
    summary = json.loads((path / "summary.json").read_text())
    replay = float(summary["dense_replay_max_abs_delta"])
    if replay > 1e-6:
        raise ValueError(f"{path}: dense replay delta {replay} exceeds 1e-6")
    seed = int(summary["config"]["seed"])
    ratio = float(summary["mask_ratio"])
    rows = []
    with (path / "interventions.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["candidate"] not in candidates:
                continue
            rows.append({
                "run": path.name,
                "block": int(row["block"]),
                "state_seed": seed,
                "mask_ratio": ratio,
                "candidate": row["candidate"],
                "predicted_damage_fraction": float(row["predicted_damage_fraction"]),
                "target_nll_delta": float(row["target_nll_delta"]),
                "kl_dense_to_ablated": float(row["kl_dense_to_ablated"]),
                "js_divergence": float(row["js_divergence"]),
                "top1_flip_rate": float(row["top1_flip_rate"]),
                "topk_jaccard": float(row["topk_jaccard"]),
                "max_abs_logit_delta": float(row["max_abs_logit_delta"]),
            })
    names = {row["candidate"] for row in rows}
    if names != set(candidates):
        raise ValueError(f"{path}: selected candidates are {sorted(names)}")
    return rows


def summarize(rows: list[dict], candidates_to_use: tuple[str, ...]) -> dict:
    predicted = [row["predicted_damage_fraction"] for row in rows]
    correlations = {
        metric: spearman(predicted, [row[metric] for row in rows])
        for metric in METRICS
    }
    correlations["absolute_target_nll_delta"] = spearman(
        predicted, [abs(row["target_nll_delta"]) for row in rows]
    )
    candidates = {}
    for candidate in candidates_to_use:
        selected = [row for row in rows if row["candidate"] == candidate]
        candidates[candidate] = {
            "states": len(selected),
            **{
                f"mean_{metric}": mean([row[metric] for row in selected])
                for metric in METRICS
            },
            **{
                f"median_{metric}": median([row[metric] for row in selected])
                for metric in METRICS
            },
            "top1_flip_rate_sum": float(sum(row["top1_flip_rate"] for row in selected)),
        }
    by_state = defaultdict(dict)
    for row in rows:
        key = (
            f"{row['run']}_block_{row['block']}_seed_{row['state_seed']}"
            f"_ratio_{row['mask_ratio']:g}"
        )
        by_state[key][row["candidate"]] = row
    state_comparisons = {}
    for state, candidates_by_name in sorted(by_state.items()):
        comparison = {}
        if {"fisher_low", "magnitude_low"} <= set(candidates_by_name):
            fisher = candidates_by_name["fisher_low"]
            magnitude = candidates_by_name["magnitude_low"]
            comparison["magnitude_to_fisher_low_kl_ratio"] = (
                magnitude["kl_dense_to_ablated"] / fisher["kl_dense_to_ablated"]
            )
            comparison["magnitude_to_fisher_low_js_ratio"] = (
                magnitude["js_divergence"] / fisher["js_divergence"]
            )
        if "fisher_high" in candidates_by_name:
            comparison["fisher_high_has_largest_kl"] = (
                candidates_by_name["fisher_high"]["kl_dense_to_ablated"]
                == max(row["kl_dense_to_ablated"]
                       for row in candidates_by_name.values())
            )
        state_comparisons[state] = comparison
    return {
        "interventions": len(rows),
        "states": len(by_state),
        "descriptive_spearman": correlations,
        "candidate_aggregates": candidates,
        "state_comparisons": state_comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidates", nargs="+", default=list(CORE_CANDIDATES))
    args = parser.parse_args()
    candidates = tuple(dict.fromkeys(args.candidates))
    if len(candidates) < 2:
        parser.error("at least two candidates are required")

    rows = [row for run in args.runs for row in load_run(run, candidates)]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["block"]].append(row)
    summary = {
        "inputs": [str(path.resolve()) for path in args.runs],
        "candidates": list(candidates),
        "warning": "Correlations are descriptive. Candidate scores repeat across states, so intervention rows are not independent and naive correlation p-values are invalid.",
        "overall": summarize(rows, candidates),
        "by_block": {
            str(block): summarize(group, candidates)
            for block, group in sorted(grouped.items())
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "cross_state_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (args.output_dir / "combined_interventions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"rows": len(rows), "blocks": sorted(grouped), "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
