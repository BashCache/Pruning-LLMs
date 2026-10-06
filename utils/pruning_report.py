# utils/pruning_report.py

"""
Pruning statistics for transformer Linear layers: overall sparsity, a
breakdown per layer type (q_proj, ff_out, ...) and per transformer block,
and fully-zero rows / columns (= removed output / input neurons under
structured pruning).

Used by run_diffusion_iterative.py after every stage, and runnable on a
saved checkpoint:

    python -m utils.pruning_report /scratch/tris/llada_iterative_snr_30
"""

import argparse
import json
import os
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

_BLOCK_RE = re.compile(r"\.(?:blocks|layers|h)\.(\d+)\.")


def _block_and_type(name: str) -> Tuple[Optional[int], str]:
    m = _BLOCK_RE.search(name)
    block = int(m.group(1)) if m else None
    return block, name.split(".")[-1]


def layer_stats(weight: torch.Tensor) -> Dict[str, int]:
    """Zero counts for one 2-D weight (d_out, d_in)."""
    nz = weight != 0
    return {
        "numel"    : weight.numel(),
        "zeros"    : int((~nz).sum().item()),
        "rows"     : weight.shape[0],
        "cols"     : weight.shape[1],
        "zero_rows": int((~nz.any(dim=1)).sum().item()),
        "zero_cols": int((~nz.any(dim=0)).sum().item()),
    }


def build_report(
    named_weights: Iterable[Tuple[str, torch.Tensor]],
    prev: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Aggregate layer_stats over (name, weight) pairs.  If `prev` (an earlier
    report) is given, also record how much sparsity this step added.
    """
    by_type : Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_block: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    total = defaultdict(int)

    for name, w in named_weights:
        s = layer_stats(w)
        block, ltype = _block_and_type(name)
        for agg in (by_type[ltype], total) + ((by_block[block],) if block is not None else ()):
            for k, v in s.items():
                agg[k] += v
        by_type[ltype]["layers"] += 1

    def _sp(d):  # sparsity of an aggregate
        return d["zeros"] / d["numel"] if d["numel"] else 0.0

    report: Dict[str, Any] = {
        "overall": {
            "sparsity"        : _sp(total),
            "params"          : total["numel"],
            "zero_params"     : total["zeros"],
            "remaining_params": total["numel"] - total["zeros"],
        },
        "by_type": {
            t: {
                "layers"   : d["layers"],
                "sparsity" : _sp(d),
                "zero_rows": d["zero_rows"],
                "rows"     : d["rows"],
                "zero_cols": d["zero_cols"],
                "cols"     : d["cols"],
            }
            for t, d in sorted(by_type.items())
        },
        "by_block": {b: _sp(d) for b, d in sorted(by_block.items())},
    }
    if prev is not None:
        report["overall"]["delta_sparsity"] = (
            report["overall"]["sparsity"] - prev["overall"]["sparsity"]
        )
        report["overall"]["params_pruned_this_step"] = (
            report["overall"]["zero_params"] - prev["overall"]["zero_params"]
        )
    return report


def format_report(report: Dict[str, Any], title: str = "Pruning report") -> List[str]:
    o = report["overall"]
    lines = [f"  {title}"]
    line = (
        f"    prunable-layer sparsity {o['sparsity']:.2%}  "
        f"({o['remaining_params']:,} / {o['params']:,} params remaining)"
    )
    if "delta_sparsity" in o:
        line += (
            f"  |  this step: +{o['delta_sparsity']:.2%} "
            f"({o['params_pruned_this_step']:,} params)"
        )
    lines.append(line)

    lines.append(
        f"    {'layer type':<12s} {'#':>3s} {'sparsity':>9s} "
        f"{'zero rows':>17s} {'zero cols':>17s}"
    )
    for t, d in report["by_type"].items():
        lines.append(
            f"    {t:<12s} {d['layers']:>3d} {d['sparsity']:>9.2%} "
            f"{d['zero_rows']:>8,}/{d['rows']:<8,} {d['zero_cols']:>8,}/{d['cols']:<8,}"
        )

    blocks = report["by_block"]
    if blocks:
        vals = list(blocks.values())
        lo = min(blocks, key=blocks.get)
        hi = max(blocks, key=blocks.get)
        lines.append(
            f"    per-block sparsity: min {blocks[lo]:.2%} (block {lo}), "
            f"mean {sum(vals) / len(vals):.2%}, max {blocks[hi]:.2%} (block {hi})"
        )
    return lines


# ======================================================================== #
#  CLI: inspect a saved checkpoint                                          #
# ======================================================================== #

def _iter_checkpoint_weights(model_dir: str, include_all: bool):
    from safetensors import safe_open

    files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {model_dir}")
    for fname in files:
        with safe_open(os.path.join(model_dir, fname), framework="pt") as f:
            for key in f.keys():
                if not key.endswith(".weight"):
                    continue
                name = key[: -len(".weight")]
                if not include_all and _BLOCK_RE.search(name) is None:
                    continue  # embeddings, LM head, final norm
                w = f.get_tensor(key)
                if w.dim() == 2:
                    yield name, w


def main() -> None:
    p = argparse.ArgumentParser(description="Show pruning statistics of a saved checkpoint.")
    p.add_argument("model_dir")
    p.add_argument("--all_layers", action="store_true",
                   help="Include 2-D weights outside transformer blocks (embeddings, LM head).")
    p.add_argument("--json", metavar="PATH", help="Also write the full report to this file.")
    p.add_argument("--per_block", action="store_true", help="Print sparsity of every block.")
    args = p.parse_args()

    report = build_report(_iter_checkpoint_weights(args.model_dir, args.all_layers))
    print("\n".join(format_report(report, f"Pruning report: {args.model_dir}")))
    if args.per_block:
        for b, sp in report["by_block"].items():
            print(f"    block {b:>3d}: {sp:.2%}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
