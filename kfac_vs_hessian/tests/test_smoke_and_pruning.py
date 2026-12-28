"""
Additional tests for pruning algorithms, rank metrics, and non-diffusion skip logic.
"""

from __future__ import annotations

import torch

from kfac_vs_hessian.curvature import KFACEstimator, get_target_blocks
from kfac_vs_hessian.experiments.common import (
    TinyDiffusionTransformer,
    bottomk_overlap,
    kendall_tau,
    load_config,
    spearman_corr,
    topk_overlap,
    trapezoidal_auc,
)
from kfac_vs_hessian.experiments.exp4_timestep_analysis import run_experiment as run_exp4
from kfac_vs_hessian.experiments.exp5_timestep_ablation import run_experiment as run_exp5
from kfac_vs_hessian.pruning import (
    apply_unstructured_masks,
    compute_sparsity_stats,
    eigendamage_structured_prune,
    magnitude_structured_masks,
    magnitude_unstructured_masks,
    random_unstructured_masks,
)


def test_rank_metrics_and_auc():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert abs(spearman_corr(x, y) - 1.0) < 1e-12
    assert abs(kendall_tau(x, y) - 1.0) < 1e-12
    assert abs(spearman_corr(x, list(reversed(y))) + 1.0) < 1e-12
    assert abs(topk_overlap(x, y, k=2) - 1.0) < 1e-12
    assert abs(bottomk_overlap(x, y, k=2) - 1.0) < 1e-12
    assert abs(trapezoidal_auc([0.0, 0.5, 1.0], [2.0, 2.0, 2.0]) - 2.0) < 1e-12


def test_pruning_masks_and_eigendamage_sparsity():
    torch.manual_seed(42)
    model = TinyDiffusionTransformer(vocab_size=12, hidden_size=8, num_layers=1, num_heads=2, intermediate_size=12).double()
    blocks = get_target_blocks(model, in_scope=["mlp_up"])
    b = blocks[0]
    w_orig = b.param.detach().clone()

    m_mag = magnitude_unstructured_masks(blocks, sparsity=0.25)
    apply_unstructured_masks(blocks, m_mag)
    st = compute_sparsity_stats(blocks)
    assert abs(st["overall_block_sparsity"] - 0.25) < 0.02

    with torch.no_grad():
        b.param.copy_(w_orig)
    m_rand = random_unstructured_masks(blocks, sparsity=0.5, seed=7)
    apply_unstructured_masks(blocks, m_rand)
    st2 = compute_sparsity_stats(blocks)
    assert abs(st2["overall_block_sparsity"] - 0.5) < 0.02

    with torch.no_grad():
        b.param.copy_(w_orig)
    m_struct = magnitude_structured_masks(blocks, sparsity=0.25, dim=0)
    apply_unstructured_masks(blocks, m_struct)
    row_norms = b.param.detach().abs().sum(dim=1)
    assert (row_norms == 0).sum().item() == int(round(0.25 * b.shape[0]))

    # EigenDamage bottleneck
    with torch.no_grad():
        b.param.copy_(w_orig)
    est = KFACEstimator(b)
    est.A = torch.eye(b.shape[1], dtype=torch.float64)
    est.G = torch.eye(b.shape[0], dtype=torch.float64)
    ed = eigendamage_structured_prune(blocks, {b.name: est}, sparsity=0.5)
    assert b.name in ed and "net_compression" in ed[b.name]


def test_non_diffusion_skips_timestep_experiments(tmp_path):
    cfg = load_config("kfac_vs_hessian/configs/smoke_tiny.yaml")
    cfg["model"]["is_diffusion"] = False
    r4 = run_exp4(cfg, output_path=tmp_path / "e4.json")
    r5 = run_exp5(cfg, output_path=tmp_path / "e5.json")
    assert r4["status"] == "skipped"
    assert r5["status"] == "skipped"


def test_null_mask_token_id_resolution_and_eigendamage_recovery(tmp_path):
    from kfac_vs_hessian.experiments.common import resolve_mask_token_id
    from kfac_vs_hessian.experiments.exp7_recovery import run_experiment as run_exp7

    cfg = load_config("kfac_vs_hessian/configs/smoke_tiny.yaml")
    cfg["model"]["mask_token_id"] = None
    assert resolve_mask_token_id(cfg) == cfg["model"]["vocab_size"] - 1

    cfg["seeds"] = [42]
    cfg["layers"]["in_scope"] = ["blocks.0.mlp_up"]
    r4 = run_exp4(cfg, output_path=tmp_path / "e4.json")
    r5 = run_exp5(cfg, output_path=tmp_path / "e5.json")
    r7 = run_exp7(cfg, output_path=tmp_path / "e7.json")
    assert r4["status"] == "ok"
    assert r5["status"] == "ok"
    assert r7["per_seed"][0]["methods"]["eigendamage"]["status"] == "ok"


def test_obs_compensation_is_constrained_optimum():
    """delta minimises delta^T H delta over the constraint delta_M = -w_M (checked by stationarity and random feasible points)."""
    from kfac_vs_hessian.pruning.base import obs_compensate_block

    torch.manual_seed(3)
    P = 12
    A = torch.randn(P, P, dtype=torch.float64)
    H = A.t() @ A + 0.5 * torch.eye(P, dtype=torch.float64)
    w = torch.randn(4, 3, dtype=torch.float64)
    keep = torch.ones(4, 3, dtype=torch.bool)
    keep.view(-1)[[1, 5, 8, 11]] = False
    new = obs_compensate_block(w, keep, H, damping=0.0)
    assert torch.all(new.reshape(-1)[~keep.reshape(-1)] == 0)
    delta = (new - w).reshape(-1)
    grad = H @ delta
    # Stationarity on the free (kept) coordinates
    assert torch.allclose(grad[keep.reshape(-1)], torch.zeros(int(keep.sum()), dtype=torch.float64), atol=1e-9)
    cost = float(delta @ H @ delta)
    for _ in range(50):
        pert = torch.randn(P, dtype=torch.float64)
        pert[~keep.reshape(-1)] = 0.0  # keep pruned entries fixed at the constraint
        d2 = delta + 0.05 * pert
        assert float(d2 @ H @ d2) >= cost - 1e-12


def test_eigendamage_matches_parameter_budget():
    from kfac_vs_hessian.curvature import KFACEstimator, BlockSpec
    import torch.nn as nn

    for sp in (0.1, 0.3, 0.5):
        # Larger block: one rank step changes the parameter count by ~(d_in + d_out) params,
        # so the budget can only be matched to that granularity.
        lin = nn.Linear(96, 128, bias=False).double()
        b = BlockSpec(name="lin", module=lin, param=lin.weight, shape=(128, 96))
        est = KFACEstimator(b)
        est.A = torch.eye(96, dtype=torch.float64) + 0.1 * torch.ones(96, 96, dtype=torch.float64) / 96
        est.G = torch.eye(128, dtype=torch.float64) + 0.1 * torch.ones(128, 128, dtype=torch.float64) / 128
        stats = eigendamage_structured_prune([b], {b.name: est}, sparsity=sp)[b.name]
        # Never over budget; under by less than one rank step, (d_in + d_out) / (d_in * d_out).
        assert stats["net_compression"] >= sp - 1e-12, (sp, stats)
        assert stats["net_compression"] - sp < (96 + 128) / (96 * 128), (sp, stats)


def test_scope_pattern_matching_nothing_raises():
    import pytest
    from kfac_vs_hessian.curvature import get_target_blocks
    model = TinyDiffusionTransformer(vocab_size=12, hidden_size=8, num_layers=1, num_heads=2, intermediate_size=12)
    with pytest.raises(ValueError):
        get_target_blocks(model, in_scope=["blocks.0.attn_out"])
