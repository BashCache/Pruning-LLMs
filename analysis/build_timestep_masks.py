#!/usr/bin/env python3
"""Build static robust and contiguous-bucket MLP channel masks from scores."""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import torch


MLP_RE = re.compile(r"^(.*\.blocks\.(\d+)\.)(ff_proj|up_proj|ff_out)$")


def keep_mask(score: torch.Tensor, sparsity: float) -> torch.Tensor:
    n_keep = max(1, round(score.numel() * (1.0 - sparsity)))
    mask = torch.zeros(score.numel(), dtype=torch.bool)
    mask[torch.topk(score, n_keep, largest=True).indices] = True
    return mask


def normalized_matrix(raw: dict[int, torch.Tensor], timesteps: list[int]) -> torch.Tensor:
    x = torch.stack([raw[t].detach().float().cpu() for t in timesteps])
    return x / x.mean(1).clamp_min(1e-30)[:, None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--risk-lambda", type=float, default=1.0, help="Weight on cross-timestep standard deviation")
    parser.add_argument("--buckets", type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.sparsity < 1:
        parser.error("--sparsity must be between 0 and 1")
    if args.buckets < 1:
        parser.error("--buckets must be positive")

    with args.score_file.open("rb") as handle:
        payload = pickle.load(handle)  # trusted experiment artifact
    timesteps = sorted(int(t) for t in payload["timesteps"])
    grouped: dict[int, dict[str, str]] = {}
    for name in payload["layer_order"]:
        match = MLP_RE.match(name)
        if match:
            grouped.setdefault(int(match.group(2)), {})[match.group(3)] = name

    output = {"metadata": {}, "blocks": {}}
    for block, names in sorted(grouped.items()):
        if set(names) != {"ff_proj", "up_proj", "ff_out"}:
            continue
        matrices = [normalized_matrix(payload["raw"][names[k]], timesteps) for k in ("ff_proj", "up_proj", "ff_out")]
        if len({tuple(x.shape) for x in matrices}) != 1:
            raise ValueError(f"block {block}: coupled MLP score shapes differ")
        joint = torch.stack(matrices).mean(0)
        robust_score = joint.mean(0) + args.risk_lambda * joint.std(0, unbiased=False)
        block_data = {
            "static_keep": keep_mask(robust_score, args.sparsity),
            "bucket_keep": {},
            "layers": names,
        }
        for bucket, indices in enumerate(torch.tensor_split(torch.arange(len(timesteps)), args.buckets)):
            if indices.numel() == 0:
                continue
            start, end = timesteps[int(indices[0])], timesteps[int(indices[-1])]
            block_data["bucket_keep"][f"{start}-{end}"] = keep_mask(joint[indices].mean(0), args.sparsity)
        output["blocks"][block] = block_data

    output["metadata"] = {
        "source": str(args.score_file.resolve()),
        "score_semantics": "keep=True; shared MLP intermediate channel mask",
        "sparsity": args.sparsity,
        "risk_lambda": args.risk_lambda,
        "buckets": args.buckets,
        "timesteps": timesteps,
        "application": {
            "ff_proj": "rows/output channels",
            "up_proj": "rows/output channels",
            "ff_out": "columns/input channels",
        },
        "warning": "Bucket masks require runtime switching and do not accelerate ordinary dense PyTorch kernels.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    metadata_path = args.output.with_suffix(args.output.suffix + ".json")
    metadata_path.write_text(json.dumps(output["metadata"], indent=2) + "\n")
    print(f"wrote {len(output['blocks'])} coupled MLP block masks to {args.output}")


if __name__ == "__main__":
    main()
