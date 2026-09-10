#!/usr/bin/env python3
"""Compare dense and pruned timestep-wise logit captures.

Expected trusted ``torch.save`` payload schema::

    {
      "logits": {timestep: Tensor[batch, sequence, vocabulary]},
      "mask": {timestep: BoolTensor[batch, sequence]},       # optional
      "targets": LongTensor[batch, sequence],                # optional
      "selected": {timestep: BoolTensor[batch, sequence]},   # optional
    }

Dense and pruned captures must contain the same states. Use teacher-forced
corrupted states for immediate probability attribution; analyze free-running
trajectories separately because their states cease to align after divergence.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch


def load(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "logits" not in payload or not isinstance(payload["logits"], dict):
        raise ValueError(f"{path}: expected a dictionary under 'logits'")
    return payload


def positions(payload: dict, timestep: int, shape: torch.Size) -> torch.Tensor:
    if "mask" not in payload:
        return torch.ones(shape, dtype=torch.bool)
    return payload["mask"][timestep].detach().cpu().bool()


def selected_overlap(dense: dict, pruned: dict, timestep: int) -> float | None:
    if "selected" not in dense or "selected" not in pruned:
        return None
    left = dense["selected"][timestep].detach().cpu().bool()
    right = pruned["selected"][timestep].detach().cpu().bool()
    union = torch.logical_or(left, right).sum().item()
    return float(torch.logical_and(left, right).sum().item() / union) if union else 1.0


def analyze_step(dense: dict, pruned: dict, timestep: int, top_k: int) -> dict[str, float | int | None]:
    dense_logits = dense["logits"][timestep].detach().float().cpu()
    pruned_logits = pruned["logits"][timestep].detach().float().cpu()
    if dense_logits.shape != pruned_logits.shape or dense_logits.ndim != 3:
        raise ValueError(f"timestep {timestep}: logits must have matching [B,S,V] shapes")
    active = positions(dense, timestep, dense_logits.shape[:2])
    if not torch.equal(active, positions(pruned, timestep, pruned_logits.shape[:2])):
        raise ValueError(f"timestep {timestep}: dense and pruned masks differ")
    z_dense = dense_logits[active]
    z_pruned = pruned_logits[active]
    if z_dense.numel() == 0:
        raise ValueError(f"timestep {timestep}: no selected positions")

    log_p = torch.log_softmax(z_dense, dim=-1)
    log_q = torch.log_softmax(z_pruned, dim=-1)
    p, q = log_p.exp(), log_q.exp()
    log_m = torch.logaddexp(log_p, log_q) - math.log(2.0)
    kl = (p * (log_p - log_q)).sum(-1)
    js = 0.5 * (p * (log_p - log_m)).sum(-1) + 0.5 * (q * (log_q - log_m)).sum(-1)
    entropy_p = -(p * log_p).sum(-1)
    entropy_q = -(q * log_q).sum(-1)
    dense_top = z_dense.argmax(-1)
    pruned_top = z_pruned.argmax(-1)
    dense_conf = p.gather(1, dense_top[:, None]).squeeze(1)
    pruned_on_dense = q.gather(1, dense_top[:, None]).squeeze(1)

    k = min(top_k, z_dense.shape[-1])
    top_p = torch.topk(z_dense, k, dim=-1).indices
    top_q = torch.topk(z_pruned, k, dim=-1).indices
    intersections = (top_p[:, :, None] == top_q[:, None, :]).any(-1).sum(-1).float()
    topk_jaccard = intersections / (2 * k - intersections).clamp_min(1)

    row: dict[str, float | int | None] = {
        "timestep": timestep,
        "positions": z_dense.shape[0],
        "kl_dense_to_pruned_mean": float(kl.mean()),
        "js_mean": float(js.mean()),
        "top1_flip_rate": float((dense_top != pruned_top).float().mean()),
        "topk_jaccard_mean": float(topk_jaccard.mean()),
        "dense_entropy_mean": float(entropy_p.mean()),
        "pruned_entropy_mean": float(entropy_q.mean()),
        "entropy_delta_mean": float((entropy_q - entropy_p).mean()),
        "dense_choice_probability_delta_mean": float((pruned_on_dense - dense_conf).mean()),
        "selected_position_jaccard": selected_overlap(dense, pruned, timestep),
        "target_nll_delta_mean": None,
    }
    if "targets" in dense:
        target = dense["targets"].detach().cpu()[active]
        row["target_nll_delta_mean"] = float(
            (-log_q.gather(1, target[:, None]) + log_p.gather(1, target[:, None])).mean()
        )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense", type=Path)
    parser.add_argument("pruned", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    dense, pruned = load(args.dense), load(args.pruned)
    timesteps = sorted(set(dense["logits"]).intersection(pruned["logits"]), key=int)
    if not timesteps:
        raise ValueError("captures have no common timesteps")
    rows = [analyze_step(dense, pruned, timestep, args.top_k) for timestep in timesteps]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "probability_shift.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "dense": str(args.dense),
        "pruned": str(args.pruned),
        "timesteps": len(rows),
        "positions": sum(int(row["positions"]) for row in rows),
        "mean_kl": sum(float(row["kl_dense_to_pruned_mean"]) for row in rows) / len(rows),
        "mean_js": sum(float(row["js_mean"]) for row in rows) / len(rows),
        "mean_top1_flip_rate": sum(float(row["top1_flip_rate"]) for row in rows) / len(rows),
        "final_timestep": rows[-1],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote probability analysis to {args.output_dir}")


if __name__ == "__main__":
    main()
