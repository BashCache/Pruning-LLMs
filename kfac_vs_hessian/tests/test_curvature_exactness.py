"""
Required float64 unit tests before any real run (per kfac_vs_hessian/SKILL.md):
  1. HVP matches an explicit Hessian.
  2. Each estimator's mvp, inv_mvp, and diag matches its dense matrix.
  3. KFAC matches the exact Fisher for a single linear layer with one input vector.
  4. vec ordering in the Kronecker product is correct.
  5. TimestepWeightedKFAC, WoodFisher (Sherman-Morrison vs dual Woodbury), EKFAC,
     SparseGPT, OBD, OBS, DiagFisher, damping floor on indefinite Hessian, and OBA HVP.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from kfac_vs_hessian.curvature import (
    BlockSpec,
    DiagFisherEstimator,
    EKFACEstimator,
    ExactHessianEstimator,
    KFACEstimator,
    OBDEstimator,
    OBSEstimator,
    SparseGPTEstimator,
    TimestepWeightedKFACEstimator,
    WoodFisherEstimator,
    block_hvp,
    compute_damping_value,
    explicit_block_hessian,
    get_target_blocks,
)
from kfac_vs_hessian.experiments.common import TinyDiffusionTransformer, disable_dropout
from kfac_vs_hessian.pruning.oba import compute_oba_scores


def _make_tiny_diffusion_model_and_batches():
    torch.manual_seed(0)
    model = TinyDiffusionTransformer(
        vocab_size=12,
        hidden_size=6,
        num_layers=1,
        num_heads=2,
        intermediate_size=8,
        max_seq_len=8,
    ).double()
    disable_dropout(model)

    clean = torch.randint(0, 11, (3, 5))
    mask = torch.zeros_like(clean, dtype=torch.bool)
    mask[:, 1] = True
    mask[:, 3] = True
    noisy = clean.clone()
    noisy[mask] = 11
    batches = [{"noisy_ids": noisy[:2], "clean_ids": clean[:2], "mask": mask[:2]},
               {"noisy_ids": noisy[2:], "clean_ids": clean[2:], "mask": mask[2:]}]

    def loss_fn(m, b):
        logits = m(b["noisy_ids"])
        B, L, V = logits.shape
        mf = b["mask"].reshape(B * L)
        return F.cross_entropy(logits.reshape(B * L, V)[mf], b["clean_ids"].reshape(B * L)[mf], reduction="mean")

    def sampled_loss_fn(m, b, gen):
        logits = m(b["noisy_ids"])
        B, L, V = logits.shape
        mf = b["mask"].reshape(B * L)
        lf = logits.reshape(B * L, V)[mf]
        probs = F.softmax(lf.detach(), dim=-1)
        y_hat = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
        return F.cross_entropy(lf, y_hat, reduction="mean")

    return model, batches, loss_fn, sampled_loss_fn


def test_hvp_matches_explicit_hessian_float64():
    model, batches, loss_fn, _ = _make_tiny_diffusion_model_and_batches()
    blocks = get_target_blocks(model, in_scope=["mlp_up", "attn_out"])
    assert len(blocks) == 2

    for block in blocks:
        H = explicit_block_hessian(loss_fn, model, batches, block.param, reduction="mean")
        torch.manual_seed(123)
        for _ in range(3):
            v = torch.randn(block.shape, dtype=torch.float64)
            hv_pearlmutter = block_hvp(loss_fn, model, batches, block.param, v, reduction="mean").reshape(-1)
            hv_dense = H @ v.reshape(-1)
            assert torch.allclose(hv_pearlmutter, hv_dense, atol=1e-10, rtol=1e-10)


def test_vec_ordering_in_kronecker_product():
    torch.manual_seed(7)
    d_out, d_in = 4, 5
    A = torch.randn(d_in, d_in, dtype=torch.float64)
    A = A.t() @ A + 0.1 * torch.eye(d_in, dtype=torch.float64)
    G = torch.randn(d_out, d_out, dtype=torch.float64)
    G = G.t() @ G + 0.1 * torch.eye(d_out, dtype=torch.float64)

    lin = nn.Linear(d_in, d_out, bias=False).double()
    block = BlockSpec(name="lin", module=lin, param=lin.weight, shape=(d_out, d_in))
    est = KFACEstimator(block)
    est.A = A
    est.G = G

    V = torch.randn(d_out, d_in, dtype=torch.float64)
    kron_mat = torch.kron(G, A)

    # Row-major vec ordering check: (G kron A) @ vec_row(V) == vec_row(G @ V @ A^T)
    mvp_dense = (kron_mat @ V.reshape(-1)).reshape(d_out, d_in)
    mvp_kfac = est.mvp(V)
    assert torch.allclose(mvp_kfac, mvp_dense, atol=1e-11, rtol=1e-11)

    # Outer product identity: vec_row(g x^T) vec_row(g x^T)^T == (g g^T) kron (x x^T)
    x = torch.randn(d_in, dtype=torch.float64)
    g = torch.randn(d_out, dtype=torch.float64)
    grad_w = torch.outer(g, x).reshape(-1)
    assert torch.allclose(torch.outer(grad_w, grad_w), torch.kron(torch.outer(g, g), torch.outer(x, x)), atol=1e-12)


def test_kfac_matches_exact_fisher_single_linear_one_vector():
    """
    For a single linear layer y = W x with one input vector x and softmax cross-entropy loss,
    the exact Fisher F = E_{y ~ p}[(grad_W)(grad_W)^T] equals G kron A = E[g g^T] kron (x x^T) exactly.
    """
    torch.manual_seed(11)
    d_in, d_out = 4, 3
    layer = nn.Linear(d_in, d_out, bias=False).double()
    x = torch.randn(1, d_in, dtype=torch.float64)

    with torch.no_grad():
        probs = F.softmax(layer(x).squeeze(0), dim=-1)

    # Exact analytical Fisher: sum_c p_c (grad_W log p_c)(grad_W log p_c)^T
    P = d_out * d_in
    F_exact = torch.zeros((P, P), dtype=torch.float64)
    for c in range(d_out):
        logits = layer(x)
        loss_c = F.cross_entropy(logits, torch.tensor([c]))
        g_c = torch.autograd.grad(loss_c, layer.weight)[0].reshape(-1)
        F_exact += probs[c] * torch.outer(g_c, g_c)

    # KFAC using exact class-weighted gradient covariance (deterministic equivalence check
    # via single-input analytical outer product and sampled MC convergence)
    block = BlockSpec(name="layer", module=layer, param=layer.weight, shape=(d_out, d_in))

    # Analytical G = sum_c p_c g_y(c) g_y(c)^T where g_y(c) = p - e_c
    eye = torch.eye(d_out, dtype=torch.float64)
    G_exact = torch.zeros((d_out, d_out), dtype=torch.float64)
    for c in range(d_out):
        g_y = probs - eye[c]
        G_exact += probs[c] * torch.outer(g_y, g_y)
    A_exact = x.t() @ x
    assert torch.allclose(torch.kron(G_exact, A_exact), F_exact, atol=1e-12, rtol=1e-12)

    # Also verify KFACEstimator converges to F_exact as sampled labels increase
    batches = [x] * 2000

    def sampled_loss(m, inp, gen):
        logits = m(inp)
        p = F.softmax(logits.detach(), dim=-1)
        y = torch.multinomial(p, num_samples=1, generator=gen).squeeze(-1)
        return F.cross_entropy(logits, y, reduction="mean")

    kfac = KFACEstimator(block, reduction="mean", token_convention="per_token", use_sampled_labels=True, seed=0)
    kfac.fit(layer, batches, sampled_loss_fn=sampled_loss)
    F_kfac = torch.kron(kfac.G, kfac.A)
    rel_err = (F_kfac - F_exact).norm() / F_exact.norm()
    assert rel_err < 0.05, f"MC sampled-label KFAC rel_err={rel_err:.4f}"


def test_all_estimators_mvp_inv_mvp_diag_match_dense_float64():
    model, batches, loss_fn, sampled_loss_fn = _make_tiny_diffusion_model_and_batches()
    block = get_target_blocks(model, in_scope=["mlp_up"])[0]
    torch.manual_seed(99)
    v = torch.randn(block.shape, dtype=torch.float64)
    damping = 0.05

    estimators = [
        ExactHessianEstimator(block, explicit_max_params=5000).fit(model, batches, loss_fn),
        OBDEstimator(block, explicit_max_params=5000).fit(model, batches, loss_fn),
        DiagFisherEstimator(block, seed=42).fit(model, batches, sampled_loss_fn=sampled_loss_fn),
        OBSEstimator(block, explicit_max_params=5000).fit(model, batches, loss_fn),
        WoodFisherEstimator(block, explicit_max_params=5000).fit(model, batches, loss_fn),
        KFACEstimator(block, seed=42).fit(model, batches, sampled_loss_fn=sampled_loss_fn),
        EKFACEstimator(block, seed=42).fit(model, batches, sampled_loss_fn=sampled_loss_fn),
        SparseGPTEstimator(block).fit(model, batches),
    ]

    for est in estimators:
        D = est.dense()
        assert D.norm().item() > 0.0, f"{est.name} fitted zero matrix"
        assert torch.allclose(D, D.t(), atol=1e-10), f"{est.name} not symmetric"

        # diag matches dense diagonal
        assert torch.allclose(est.diag().reshape(-1), D.diagonal(), atol=1e-10, rtol=1e-10), f"{est.name} diag mismatch"

        # mvp matches D @ v
        mvp_out = est.mvp(v).reshape(-1)
        mvp_dense = D @ v.reshape(-1)
        assert torch.allclose(mvp_out, mvp_dense, atol=1e-10, rtol=1e-10), f"{est.name} mvp mismatch"

        # inv_mvp matches (D + damping * I)^-1 @ v
        # Ensure SPD damping for exact Hessian / OBS
        eig_min = float(torch.linalg.eigvalsh(D).min().item())
        lam = max(damping, -eig_min + 0.1 if eig_min < 0 else damping)
        inv_out = est.inv_mvp(v, damping=lam).reshape(-1)
        inv_dense = torch.linalg.solve(D + lam * torch.eye(D.shape[0], dtype=torch.float64), v.reshape(-1))
        assert torch.allclose(inv_out, inv_dense, atol=1e-9, rtol=1e-9), f"{est.name} inv_mvp mismatch"


def test_woodfisher_dual_matches_sherman_morrison():
    model, batches, loss_fn, _ = _make_tiny_diffusion_model_and_batches()
    block = get_target_blocks(model, in_scope=["mlp_up"])[0]
    wf_small = WoodFisherEstimator(block, explicit_max_params=5000).fit(model, batches, loss_fn)
    wf_large = WoodFisherEstimator(block, explicit_max_params=1).fit(model, batches, loss_fn)  # forces dual Woodbury

    v = torch.randn(block.shape, dtype=torch.float64)
    lam = 0.02
    assert torch.allclose(wf_small.inv_mvp(v, lam), wf_large.inv_mvp(v, lam), atol=1e-10, rtol=1e-10)
    assert torch.allclose(wf_small.inv_diag(lam), wf_large.inv_diag(lam), atol=1e-10, rtol=1e-10)


def test_timestep_weighted_kfac_matches_dense_sum():
    model, batches, _, sampled_loss_fn = _make_tiny_diffusion_model_and_batches()
    block = get_target_blocks(model, in_scope=["mlp_up"])[0]
    k1 = KFACEstimator(block, seed=1).fit(model, [batches[0]], sampled_loss_fn=sampled_loss_fn)
    k2 = KFACEstimator(block, seed=2).fit(model, [batches[1]], sampled_loss_fn=sampled_loss_fn)
    tw = TimestepWeightedKFACEstimator(block, {0: 0.7, 1: 0.3}, {0: k1, 1: k2})

    D_dense = 0.7 * torch.kron(k1.G, k1.A) + 0.3 * torch.kron(k2.G, k2.A)
    v = torch.randn(block.shape, dtype=torch.float64)
    lam = 0.05
    assert torch.allclose(tw.mvp(v).reshape(-1), D_dense @ v.reshape(-1), atol=1e-11)
    assert torch.allclose(tw.diag().reshape(-1), D_dense.diagonal(), atol=1e-11)
    inv_dense = torch.linalg.solve(D_dense + lam * torch.eye(D_dense.shape[0], dtype=torch.float64), v.reshape(-1))
    assert torch.allclose(tw.inv_mvp(v, damping=lam).reshape(-1), inv_dense, atol=1e-8, rtol=1e-8)


def test_indefinite_damping_floor_and_oba_hvp():
    diag = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    lam, info = compute_damping_value(diag, alpha=1e-3, min_eig=-0.5)
    assert info["floor_triggered"] is True
    assert lam > 0.5

    model, batches, loss_fn, _ = _make_tiny_diffusion_model_and_batches()
    block = get_target_blocks(model, in_scope=["mlp_up"])[0]
    H = explicit_block_hessian(loss_fn, model, batches, block.param, reduction="mean")
    w = block.param.detach().reshape(-1)
    expected_oba = 0.5 * (w * (H @ w)).abs().reshape(block.shape)
    oba_scores = compute_oba_scores(model, [block], batches, loss_fn, use_abs=True)[block.name]
    assert torch.allclose(oba_scores, expected_oba, atol=1e-10, rtol=1e-10)


def test_kfac_fit_nonzero_on_multilayer_and_raises_on_empty():
    import pytest

    model, batches, loss_fn, sampled_loss_fn = _make_tiny_diffusion_model_and_batches()
    for block in get_target_blocks(model, in_scope=["mlp_up", "attn_out"]):
        est = KFACEstimator(block, seed=0).fit(model, batches, loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn)
        assert est.metadata["n_batches"] == len(batches)
        assert est.A.norm().item() > 0.0
        assert est.G.norm().item() > 0.0

    block0 = get_target_blocks(model, in_scope=["mlp_up"])[0]
    with pytest.raises(RuntimeError, match="0 batches"):
        KFACEstimator(block0, seed=0).fit(model, [], loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn)


def test_timestep_weighted_inv_diag_matches_dense_hutchinson():
    """Hutchinson estimate of diag((H~ + lam I)^-1) converges to the dense inverse diagonal."""
    model, batches, _, sampled_loss_fn = _make_tiny_diffusion_model_and_batches()
    block = get_target_blocks(model, in_scope=["mlp_up"])[0]
    k1 = KFACEstimator(block, seed=1).fit(model, [batches[0]], sampled_loss_fn=sampled_loss_fn)
    k2 = KFACEstimator(block, seed=2).fit(model, [batches[1]], sampled_loss_fn=sampled_loss_fn)
    tw = TimestepWeightedKFACEstimator(block, {0: 0.7, 1: 0.3}, {0: k1, 1: k2}, inv_diag_probes=3000, seed=5)

    D = 0.7 * torch.kron(k1.G, k1.A) + 0.3 * torch.kron(k2.G, k2.A)
    lam = 0.05
    dense_inv_diag = torch.linalg.inv(D + lam * torch.eye(D.shape[0], dtype=torch.float64)).diagonal()
    est = tw.inv_diag(damping=lam).reshape(-1)
    rel = (est - dense_inv_diag).abs().max() / dense_inv_diag.abs().max()
    assert rel < 0.1, f"Hutchinson inv_diag relative error {rel:.3f}"


def test_timestep_weighted_variant_uses_obs_scoring():
    """Timestep-weighted KFAC must be scored with OBS (inverse-diagonal), not diagonal OBD scoring."""
    from kfac_vs_hessian.pruning.base import obs_single_weight_scores
    from kfac_vs_hessian.pruning.unstructured import score_unstructured_weights

    model, batches, _, sampled_loss_fn = _make_tiny_diffusion_model_and_batches()
    block = get_target_blocks(model, in_scope=["mlp_up"])[0]
    k1 = KFACEstimator(block, seed=1).fit(model, [batches[0]], sampled_loss_fn=sampled_loss_fn)
    k2 = KFACEstimator(block, seed=2).fit(model, [batches[1]], sampled_loss_fn=sampled_loss_fn)
    tw = TimestepWeightedKFACEstimator(block, {0: 0.5, 1: 0.5}, {0: k1, 1: k2}, inv_diag_probes=8, seed=3)
    scores = score_unstructured_weights(block, tw, mode="auto", damping=0.05)
    expected = obs_single_weight_scores(tw, block.param.detach(), damping=0.05)
    assert torch.allclose(scores, expected, atol=1e-12, rtol=1e-10)
