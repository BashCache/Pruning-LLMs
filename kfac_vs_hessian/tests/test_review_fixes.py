"""
Regression tests for the issues found in the design review (see SKILL.md fairness rules):
  - every Fisher-type estimator weights batches uniformly on the Hessian scale (no hidden
    reweighting of timesteps by mask ratio),
  - OBS damping is shifted by the lambda_min of the matrix it actually inverts,
  - structured KFAC uses the exact closed-form unit score at any block size,
  - Exp 7 recovery only allocates gradients for the pruned blocks,
  - invalid token conventions are rejected,
  - shifted-logit (Dream) models are scored by the Dream scorer,
  - Exp 3 keeps curvature methods when blocks exceed explicit_max_params (mask only),
  - Exp 4/5 timestep bins are disjoint.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from kfac_vs_hessian.curvature import (
    BlockSpec,
    DiagFisherEstimator,
    EKFACEstimator,
    KFACEstimator,
    OBSEstimator,
    WoodFisherEstimator,
    compute_damping_value,
    explicit_block_hessian,
    get_target_blocks,
)
from kfac_vs_hessian.experiments.common import load_config


# ---------------------------------------------------------------------------
# Uniform per-batch weighting on the Hessian scale
# ---------------------------------------------------------------------------

def _linear_softmax_setup(ratios, n_batches_per_ratio=96, B=2, L=16, d=4, V=5):
    """Single linear softmax layer: H equals the GGN exactly, so scales are unambiguous.
    Each batch has ONE mask ratio (like one diffusion timestep per batch)."""
    torch.manual_seed(0)
    lin = nn.Linear(d, V, bias=False).double()
    blk = BlockSpec("lin", lin, lin.weight, tuple(lin.weight.shape))
    gen = torch.Generator().manual_seed(1)
    batches = []
    for r in ratios:
        for _ in range(n_batches_per_ratio):
            X = torch.randn(B, L, d, dtype=torch.float64, generator=gen)
            Y = torch.randint(0, V, (B, L), generator=gen)
            mask = torch.rand(B, L, generator=gen) < r
            mask[:, 0] = True
            batches.append({"noisy_ids": X, "clean_ids": Y, "mask": mask})

    def loss_fn(m, b):
        lg = m(b["noisy_ids"])
        mk = b["mask"].reshape(-1)
        return F.cross_entropy(lg.reshape(-1, V)[mk], b["clean_ids"].reshape(-1)[mk])

    return lin, blk, batches, loss_fn


@pytest.mark.parametrize("ratios", [(0.125,), (1.0,), (0.125, 1.0)])
def test_fisher_estimators_match_hessian_scale_at_any_mask_ratio(ratios):
    lin, blk, batches, loss_fn = _linear_softmax_setup(ratios)
    H = explicit_block_hessian(loss_fn, lin, batches, lin.weight)  # uniform over batches
    trH = float(H.trace())
    k = KFACEstimator(blk, seed=0).fit(lin, batches)
    d = DiagFisherEstimator(blk, seed=0, mc_samples=8).fit(lin, batches)
    e = EKFACEstimator(blk, seed=0).fit(lin, batches, kfac_estimator=k)
    # Before the fix: KFAC ~ r * H (0.125 at r=0.125, ~0.56 for the mixture) and
    # DiagFisher ~ H / M_seq (~0.06 at r=1).
    assert abs(float(k.dense().trace()) / trH - 1.0) < 0.1
    assert abs(float(d.diag().sum()) / trH - 1.0) < 0.1
    assert abs(float(e.diag().sum()) / trH - 1.0) < 0.15


def test_woodfisher_uses_uniform_batch_weights():
    lin, blk, batches, loss_fn = _linear_softmax_setup((0.125, 1.0), n_batches_per_ratio=3)
    wf = WoodFisherEstimator(blk).fit(lin, batches, loss_fn=loss_fn)
    expected = torch.zeros(blk.numel, blk.numel, dtype=torch.float64)
    for b in batches:
        m_b = float(b["mask"].sum())
        for i in range(b["mask"].shape[0]):
            sb = {k: v[i : i + 1] for k, v in b.items()}
            g = torch.autograd.grad(loss_fn(lin, sb), lin.weight)[0].reshape(-1)
            m_n = float(sb["mask"].sum())
            expected += (m_n * m_n / m_b) * torch.outer(g, g)
    expected /= len(batches)
    assert torch.allclose(wf.dense(), expected, atol=1e-12, rtol=1e-10)


def test_invalid_token_convention_raises():
    lin, blk, batches, _ = _linear_softmax_setup((0.5,), n_batches_per_ratio=1)
    with pytest.raises(ValueError):
        KFACEstimator(blk, token_convention="mean").fit(lin, batches)


# ---------------------------------------------------------------------------
# OBS damping uses the lambda_min of its own matrix
# ---------------------------------------------------------------------------

def test_damping_shift_keeps_every_alpha_distinct_and_positive_definite():
    diag = torch.ones(2, 2, dtype=torch.float64)
    lams = [compute_damping_value(diag, alpha=a, min_eig=-0.5)[0] for a in (1e-4, 1e-2, 1.0)]
    assert len(set(lams)) == 3
    for a, lam in zip((1e-4, 1e-2, 1.0), lams):
        assert abs((lam - 0.5) - a * 1.0) < 1e-12


def _tiny():
    from kfac_vs_hessian.experiments.common import TinyDiffusionTransformer, disable_dropout

    torch.manual_seed(3)
    model = TinyDiffusionTransformer(
        vocab_size=12, hidden_size=6, num_layers=1, num_heads=2, intermediate_size=8, max_seq_len=8
    ).double()
    disable_dropout(model)
    gen = torch.Generator().manual_seed(5)
    clean = torch.randint(0, 11, (8, 6), generator=gen)
    mask = torch.rand(8, 6, generator=gen) < 0.5
    mask[:, 2] = True
    noisy = clean.clone()
    noisy[mask] = 11
    batches = [
        {"noisy_ids": noisy[i : i + 2], "clean_ids": clean[i : i + 2], "mask": mask[i : i + 2]}
        for i in range(0, 8, 2)
    ]

    def loss_fn(m, b):
        logits = m(b["noisy_ids"])
        Bn, Ln, Vn = logits.shape
        mf = b["mask"].reshape(Bn * Ln)
        return F.cross_entropy(logits.reshape(Bn * Ln, Vn)[mf], b["clean_ids"].reshape(Bn * Ln)[mf])

    return model, batches, loss_fn


def test_obs_damping_sweep_shifts_by_its_own_min_eig():
    from kfac_vs_hessian.experiments.common import select_damping_on_validation

    model, batches, loss_fn = _tiny()
    cal, val = batches[:2], batches[2:]
    block = get_target_blocks(model, in_scope=["mlp_up"])[0]
    obs = OBSEstimator(block).fit(model, cal, loss_fn=loss_fn)
    H = obs.dense()
    _, info = select_damping_on_validation(model, obs, block, val, loss_fn, 0.3, [1e-4, 1e-2, 1.0])
    lams = [e["lambda"] for e in info["sweep"]]
    assert len(set(lams)) == len(lams)  # the sweep no longer collapses to one value
    for lam in lams:
        assert float(torch.linalg.eigvalsh(H + lam * torch.eye(H.shape[0], dtype=H.dtype)).min()) > 0.0
    if obs.min_eig is not None and obs.min_eig < 0:
        assert all(e["floor_triggered"] and abs(e["floor_value"] + obs.min_eig) < 1e-12 for e in info["sweep"])


def test_compensated_damping_selection_matches_applied_pipeline():
    from kfac_vs_hessian.experiments.common import select_damping_on_validation

    model, batches, loss_fn = _tiny()
    block = get_target_blocks(model, in_scope=["mlp_up"])[0]
    est = KFACEstimator(block, seed=0).fit(model, batches[:2])
    w0 = block.param.detach().clone()
    _, info = select_damping_on_validation(
        model, est, block, batches[2:], loss_fn, 0.3, [1e-3, 1e-1], compensate=True
    )
    assert info["criterion"].endswith("_with_obs_compensation")
    assert torch.equal(block.param.detach(), w0)  # weights restored


# ---------------------------------------------------------------------------
# Structured KFAC: exact closed form at any size
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dim", [0, 1])
def test_structured_kfac_closed_form_matches_mvp(dim):
    from kfac_vs_hessian.pruning.unstructured import kfac_unit_scores

    torch.manual_seed(0)
    lin = nn.Linear(7, 5, bias=False).double()
    blk = BlockSpec("lin", lin, lin.weight, (5, 7))
    est = KFACEstimator(blk)
    Ra, Rg = torch.randn(7, 7, dtype=torch.float64), torch.randn(5, 5, dtype=torch.float64)
    est.A, est.G = Ra @ Ra.t(), Rg @ Rg.t()
    w = lin.weight.detach()
    closed = kfac_unit_scores(est, w, dim=dim)
    for u in range(w.shape[dim]):
        dvec = torch.zeros_like(w)
        if dim == 0:
            dvec[u, :] = -w[u, :]
        else:
            dvec[:, u] = -w[:, u]
        ref = 0.5 * (dvec * est.mvp(dvec)).sum()
        assert torch.allclose(closed[u], ref, atol=1e-12, rtol=1e-10)


# ---------------------------------------------------------------------------
# Exp 7: only pruned blocks get gradients
# ---------------------------------------------------------------------------

def test_recovery_only_allocates_block_gradients():
    from kfac_vs_hessian.experiments.exp7_recovery import _run_masked_recovery

    model, batches, loss_fn = _tiny()
    blocks = get_target_blocks(model, in_scope=["mlp_up"])
    block_ids = {id(b.param) for b in blocks}
    seen = {}

    def spy_loss(m, b):
        # record which parameters are trainable while recovery runs
        seen["trainable"] = {id(p) for p in m.parameters() if p.requires_grad}
        return loss_fn(m, b)

    _run_masked_recovery(model, blocks, None, batches, spy_loss, steps=2, lr=1e-3)
    assert seen["trainable"] == block_ids
    for p in model.parameters():
        assert p.requires_grad  # restored afterwards
        assert p.grad is None


# ---------------------------------------------------------------------------
# Downstream: Dream (shifted logits) uses the Dream scorer
# ---------------------------------------------------------------------------

def test_shifted_logit_models_use_dream_scorer():
    pytest.importorskip("lm_eval")
    pytest.importorskip("datasets")
    from types import SimpleNamespace

    from kfac_vs_hessian.experiments.downstream import make_diffusion_lm

    torch.manual_seed(0)
    lin = nn.Sequential(nn.Embedding(10, 10)).double()
    tok = SimpleNamespace(mask_token_id=None, bos_token="<b>", eos_token_id=9, bos_token_id=8)
    cfg = {"model": {"shift_logits": True, "mask_token_id": 7}, "downstream": {"batch_size": 2, "mc_num": 4}}
    lm = make_diffusion_lm(lin, tok, cfg)
    assert type(lm).__name__ == "DreamLM"
    assert lm.mask_id == 7
    x = torch.randint(0, 10, (1, 5))
    raw = lin(x)
    got = lm.get_logits(x)
    assert torch.allclose(got[:, 1:].double(), raw[:, :-1].double(), atol=1e-2)  # shifted by one

    cfg["model"]["shift_logits"] = False
    assert type(make_diffusion_lm(lin, tok, cfg)).__name__ == "LLaDiffusionLM"


# ---------------------------------------------------------------------------
# Exp 3 / Exp 4 plumbing
# ---------------------------------------------------------------------------

def test_exp3_keeps_curvature_methods_on_blocks_above_explicit_limit(tmp_path):
    from kfac_vs_hessian.experiments.exp3_pruning_performance import run_experiment as run_exp3

    cfg = load_config("kfac_vs_hessian/configs/smoke_tiny.yaml")
    cfg["seeds"] = [42]
    cfg["layers"]["in_scope"] = ["blocks.0.mlp_up"]  # 12 x 8 = 96 params
    cfg["layers"]["explicit_hessian_max_params"] = 50  # mimic LLaDA: every block too large
    cfg["pruning"]["sparsity_levels"] = [0.3]
    res = run_exp3(cfg, output_path=tmp_path / "e3.json")
    un = res["per_seed"][0]["unstructured"]
    for m in ("obd", "diag_fisher", "woodfisher", "kfac", "ekfac", "sparsegpt"):
        assert un[m]["status"] == "ok", (m, un[m])
        rec = un[m]["by_sparsity"]["0.3"]
        assert rec["compensation"] == "none" and rec["uncompensated_blocks"] == ["blocks.0.mlp_up"]
    assert un["obs"]["status"] == "skipped"


def test_timestep_bins_are_disjoint_and_avoid_t1():
    from kfac_vs_hessian.experiments.exp4_timestep_analysis import make_timestep_bins

    for T, nb, k in ((1000, 4, 4), (100, 2, 2), (1000, 8, 3)):
        bins = make_timestep_bins(T, nb, k)
        all_ts = [t for b in bins for t in b["timesteps"]]
        assert len(all_ts) == len(set(all_ts))
        for b, nxt in zip(bins, bins[1:]):
            assert b["range"][1] + 1 == nxt["range"][0]
            assert max(b["timesteps"]) < min(nxt["timesteps"])
        assert bins[0]["range"][0] == 1 and bins[-1]["range"][1] == T
        assert 1 not in all_ts
