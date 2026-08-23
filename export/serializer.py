import json
import logging
import os
from typing import Dict, Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class Serializer:

    @staticmethod
    def save_results(results: Dict[str, Any], output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "pruning_results.json")

        clean = Serializer._clean(results)
        with open(path, "w") as f:
            json.dump(clean, f, indent=2)
        logger.info(f"Results saved to {path}")

        # Also emit a human-readable markdown summary
        Serializer._save_markdown_summary(clean, output_dir)

    @staticmethod
    def _save_markdown_summary(results: Dict[str, Any], output_dir: str) -> None:
        """Write a markdown comparison table for baseline vs pruned."""
        md_path = os.path.join(output_dir, "pruning_summary.md")
        lines = ["# Pruning Summary\n"]

        # Measurement context
        ctx = results.get("measurement_context", {})
        if ctx:
            lines.append("## Measurement Context\n")
            lines.append("| Field | Value |")
            lines.append("|-------|-------|")
            for k, v in ctx.items():
                if isinstance(v, dict):
                    v = ", ".join(f"{dk}={dv}" for dk, dv in v.items())
                lines.append(f"| {k} | {v} |")
            lines.append("")

        baseline = results.get("baseline", {})
        pruned   = results.get("pruned",   {})

        # Quality metrics
        lines.append("## Quality Metrics\n")
        lines.append("| Metric | Baseline | Pruned | Delta |")
        lines.append("|--------|----------|--------|-------|")
        for key in baseline:
            b = baseline[key]
            if isinstance(b, dict) or b is None:
                continue
            if key not in pruned:
                continue
            p = pruned[key]
            if not isinstance(p, (int, float)):
                continue
            d = p - b if isinstance(b, (int, float)) else ""
            lines.append(f"| {key} | {b:.4f} | {p:.4f} | {d:+.4f} |" if isinstance(d, float) else f"| {key} | {b} | {p} | {d} |")
        lines.append("")

        # Efficiency metrics
        be = baseline.get("efficiency", {})
        pe = pruned.get("efficiency", {})
        if be and pe:
            lines.append("## Efficiency Metrics\n")
            lines.append("| Metric | Baseline | Pruned | Delta |")
            lines.append("|--------|----------|--------|-------|")
            for key in be:
                b = be[key]
                if isinstance(b, dict) or b is None:
                    continue
                if key not in pe:
                    continue
                p = pe[key]
                if not isinstance(p, (int, float)):
                    continue
                d = p - b if isinstance(b, (int, float)) else ""
                lines.append(f"| {key} | {b:.4f} | {p:.4f} | {d:+.4f} |" if isinstance(d, float) else f"| {key} | {b} | {p} | {d} |")
            lines.append("")

        # Sparsity metrics
        sp = pruned.get("sparsity", {})
        if sp:
            lines.append("## Sparsity Metrics (Pruned)\n")
            lines.append("| Metric | Value |")
            lines.append("|--------|-------|")
            for k, v in sp.items():
                if isinstance(v, dict):
                    continue
                if k == "global":
                    lines.append(f"| {k} | {v:.4%} |" if isinstance(v, float) else f"| {k} | {v} |")
                elif isinstance(v, float):
                    lines.append(f"| {k} | {v:.4f} |")
                elif v is not None:
                    lines.append(f"| {k} | {v} |")
            lines.append("")

        with open(md_path, "w") as f:
            f.write("\n".join(lines))
        logger.info(f"Markdown summary saved to {md_path}")

    @staticmethod
    def _clean(obj):
        if isinstance(obj, dict):
            return {k: Serializer._clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [Serializer._clean(v) for v in obj]
        if isinstance(obj, torch.Tensor):
            return obj.item() if obj.numel() == 1 else obj.tolist()
        if isinstance(obj, float) and (obj != obj):    # NaN
            return None
        return obj

    # ------------------------------------------------------------------ #
    @staticmethod
    def save_sparse_weights(model: nn.Module, output_dir: str) -> None:
        """
        Save the pruned model in sparse format inside ``<output_dir>/sparse/``.

        Files produced:
          sparse_weights.pt
              State-dict where pruned parameters with zeros are stored in
              PyTorch sparse format (to_sparse()). Dense parameters are stored as-is.

          masks.pt
              Dict[str, BoolTensor].  ``True`` = kept weight, ``False`` = pruned.
              Only parameters with at least one zero are included.

          README.txt
              Reload instructions.
        """
        sparse_dir = os.path.join(output_dir, "sparse")
        os.makedirs(sparse_dir, exist_ok=True)

        sparse_state: Dict[str, torch.Tensor] = {}
        masks:        Dict[str, torch.Tensor] = {}

        for name, param in model.named_parameters():
            data      = param.data.cpu().float()
            is_pruned = (data == 0).any().item()

            if is_pruned:
                sparse_state[name] = data.to_sparse()
                masks[name]        = data != 0     # Boolean keep-mask
            else:
                sparse_state[name] = data          # Fully dense, store as-is

        # ── Save sparse state-dict ────────────────────────────────────── #
        sparse_path = os.path.join(sparse_dir, "sparse_weights.pt")
        torch.save(sparse_state, sparse_path)
        sparse_mb = os.path.getsize(sparse_path) / 1024 ** 2
        logger.info(f"Sparse weights saved to {sparse_path}  ({sparse_mb:.1f} MB)")

        # ── Save masks ───────────────────────────────────────────────── #
        mask_path = os.path.join(sparse_dir, "masks.pt")
        torch.save(masks, mask_path)

        total    = sum(m.numel()      for m in masks.values())
        nonzero  = sum(m.sum().item() for m in masks.values())
        sparsity = 1.0 - nonzero / total if total > 0 else 0.0
        mask_mb  = os.path.getsize(mask_path) / 1024 ** 2
        logger.info(
            f"Masks saved to {mask_path}  "
            f"({len(masks)} pruned layers, global sparsity {sparsity:.2%}, "
            f"{mask_mb:.1f} MB)"
        )

        # ── README ───────────────────────────────────────────────────── #
        readme_path = os.path.join(sparse_dir, "README.txt")
        with open(readme_path, "w") as f:
            f.write(
                "Sparse model representation\n"
                "============================\n\n"
                "sparse_weights.pt\n"
                "  State-dict. Pruned parameters are stored in sparse format;\n"
                "  unpruned parameters are stored as plain dense tensors.\n"
                "  Reload into a dense model:\n"
                "      state = torch.load('sparse_weights.pt')\n"
                "      dense_state = {k: v.to_dense() if v.is_sparse else v\n"
                "                     for k, v in state.items()}\n"
                "      model.load_state_dict(dense_state)\n\n"
                "masks.pt\n"
                "  Dict[str, BoolTensor].  True = kept, False = pruned.\n"
                "  Only layers with at least one zero are included.\n"
                "      masks = torch.load('masks.pt')\n"
            )
        logger.info(f"README written to {readme_path}")

    # ------------------------------------------------------------------ #
    @staticmethod
    def load_sparse_weights(model: nn.Module, output_dir: str, device: str = "cpu") -> nn.Module:
        """
        Reload a model from the sparse weights saved by ``save_sparse_weights``.
        Converts sparse tensors back to dense, loads the state-dict, and moves
        the model to ``device``.

        Args:
            model:      An already-instantiated model with the same architecture.
            output_dir: The same ``output_dir`` passed to ``save_sparse_weights``.
            device:     Target device for the restored model.
        """
        sparse_path = os.path.join(output_dir, "sparse", "sparse_weights.pt")
        if not os.path.exists(sparse_path):
            raise FileNotFoundError(
                f"Sparse weights not found at {sparse_path}. "
                "Run save_sparse_weights first."
            )

        logger.info(f"Loading sparse weights from {sparse_path} ...")
        sparse_state = torch.load(sparse_path, map_location="cpu")

        dense_state = {
            k: v.to_dense() if v.is_sparse else v
            for k, v in sparse_state.items()
        }

        model.load_state_dict(dense_state, strict=True)
        model.to(device)
        model.eval()
        logger.info("Sparse-restored model loaded successfully.")
        return model