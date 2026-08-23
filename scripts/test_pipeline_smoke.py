#!/usr/bin/env python
"""Smoke test: run the full pruning pipeline on a tiny mock model.

This verifies that all methods (wanda, sparsegpt, sink_aware, sink_aware_sgpt,
eigen_damage) work end-to-end without needing the 8B LLaDA model.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import logging

from config.base_config import (
    PruningConfig, CalibrationConfig, SparsityConfig,
    EvalConfig, EfficiencyConfig, SparsityType, SparsityScope,
)
from core.registry import registry
from strategies import get_strategy
import methods  # noqa: F401 — trigger registration
from data.calibration import TokenizedDataset
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


class TinyLM(nn.Module):
    """Tiny causal LM for testing: 4-layer transformer with Linear attention/MLP."""
    def __init__(self, vocab=1000, d=128, n_layers=4):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "wq": nn.Linear(d, d),
                "wk": nn.Linear(d, d),
                "wv": nn.Linear(d, d),
                "wo": nn.Linear(d, d),
                "mlp_up": nn.Linear(d, d * 4),
                "mlp_down": nn.Linear(d * 4, d),
            }) for _ in range(n_layers)
        ])
        self.ln = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.config = type("Cfg", (), {"max_sequence_length": 256, "max_position_embeddings": 256})()

    def forward(self, input_ids, labels=None, **kwargs):
        h = self.embed(input_ids)
        for layer in self.layers:
            q = layer["wq"](h)
            k = layer["wk"](h)
            v = layer["wv"](h)
            attn = torch.softmax(q @ k.transpose(-1, -2) / (q.shape[-1] ** 0.5), dim=-1)
            h = h + layer["wo"](attn @ v)
            h = h + layer["mlp_down"](torch.relu(layer["mlp_up"](h)))
        h = self.ln(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = torch.nn.functional.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
            )
        return type("Out", (), {"logits": logits, "loss": loss})()


def make_calibration_loader(seq_len=64, n_samples=4, vocab=1000):
    samples = []
    for _ in range(n_samples):
        ids = torch.randint(0, vocab, (1, seq_len))
        samples.append((ids, ids.clone()))
    dataset = TokenizedDataset(samples)
    return DataLoader(dataset, batch_size=1, shuffle=False)


def test_method(method_name, extra_kwargs=None):
    logger.info(f"\n{'='*60}\nTesting method: {method_name}\n{'='*60}")
    torch.manual_seed(42)
    model = TinyLM(vocab=1000, d=128, n_layers=4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    kwargs = extra_kwargs or {}
    config = PruningConfig(
        method=method_name,
        model_name_or_path="tiny-test",
        device=device,
        dtype="float32",
        method_kwargs=kwargs,
        calibration=CalibrationConfig(num_samples=4, seq_len=64, batch_size=1),
        sparsity=SparsityConfig(target_sparsity=0.5),
        eval=EvalConfig(datasets=[], tasks=[]),
        efficiency=EfficiencyConfig(measure_generate=False, measure_prefill=False),
    )

    pruner_cls = registry.get(method_name)
    pruner = pruner_cls(model, config)

    cal_loader = make_calibration_loader()

    pruner.prepare()
    pruner.collect(cal_loader)
    scores = pruner.compute_scores()
    strategy = get_strategy(config)
    pruner.apply_pruning(scores, strategy)
    pruner.post_process()
    pruner.cleanup()

    # Check sparsity
    total = 0
    zeros = 0
    for name, p in model.named_parameters():
        if "weight" in name and p.dim() >= 2:
            total += p.numel()
            zeros += (p == 0).sum().item()
    sparsity = zeros / total if total > 0 else 0
    logger.info(f"  {method_name}: achieved sparsity = {sparsity:.2%} (target 50%)")
    assert sparsity > 0, f"{method_name} did not prune anything!"
    logger.info(f"  {method_name}: PASSED")
    return sparsity


if __name__ == "__main__":
    results = {}
    for method in ["wanda", "sparsegpt"]:
        try:
            results[method] = test_method(method)
        except Exception as e:
            logger.error(f"  {method}: FAILED - {e}")
            import traceback; traceback.print_exc()

    for method in ["sink_aware"]:
        try:
            results[method] = test_method(method, {
                "diffusion_steps": 10, "sample_interval": 2,
                "mask_id": 999, "sink_std": 2.0, "sink_alpha": 5.0,
            })
        except Exception as e:
            logger.error(f"  {method}: FAILED - {e}")
            import traceback; traceback.print_exc()

    for method in ["sink_aware_sgpt"]:
        try:
            results[method] = test_method(method, {
                "diffusion_steps": 10, "sample_interval": 2,
                "mask_id": 999, "sink_std": 2.0, "sink_alpha": 5.0,
            })
        except Exception as e:
            logger.error(f"  {method}: FAILED - {e}")
            import traceback; traceback.print_exc()

    for method in ["eigen_damage"]:
        try:
            results[method] = test_method(method, {
                "fisher_type": "true", "eps": 1e-10,
                "normalize": True, "prune_ratio_limit": 0.75,
            })
        except Exception as e:
            logger.error(f"  {method}: FAILED - {e}")
            import traceback; traceback.print_exc()

    logger.info(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    for method, sparsity in results.items():
        logger.info(f"  {method}: {sparsity:.2%} sparsity")
    if len(results) == 5:
        logger.info("ALL METHODS PASSED")
    else:
        logger.warning(f"Only {len(results)}/5 methods passed")
