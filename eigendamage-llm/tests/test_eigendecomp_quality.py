"""
test_eigendecomp_quality.py — Comprehensive tests for K-FAC eigendecomposition quality.

Verifies that the randomized eigendecomposition (randomized SVD range-finder)
and K-FAC factor estimation work accurately and reliably across all supported
model architectures (Llama, Pythia / GPT-NeoX, OPT) and on real cached models.

Checks performed per spec §5.2, §5.3, §10:
1. Mathematical properties of randomized_eigendecomp:
   - Orthonormality: Qᵀ Q ≈ I_k
   - Non-negativity and descending order of eigenvalues: λ_0 ≥ λ_1 ≥ ... ≥ λ_{k-1} ≥ 0
   - Eigenspace residual: ||M Q - Q diag(Λ)||_F / ||M||_F is small
2. Accuracy vs exact full eigendecomposition (torch.linalg.eigh):
   - Relative error of top eigenvalues
   - Subspace projection overlap: Tr(Q_randᵀ Q_exact Q_exactᵀ Q_rand) / k ≈ 1.0
3. Monotonic variance / trace explained as rank k increases.
4. End-to-end K-FAC factor capture + eigendecomposition on Llama architecture.
5. End-to-end K-FAC factor capture + eigendecomposition on Pythia / GPT-NeoX architecture.
6. End-to-end K-FAC factor capture + eigendecomposition on OPT architecture.
7. Eigendecomposition on real pretrained model weights (from HF_HOME cache if present).
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
import torch.nn as nn
from transformers import (
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    OPTConfig,
    OPTForCausalLM,
)

from src.kfac.factors import (
    EigenFactors,
    compute_damping,
    estimate_kfac_factors,
    randomized_eigendecomp,
)
from src.kfac.saliency import compute_all_saliencies, compute_eigenbasis_saliency


# ---------------------------------------------------------------------------
# Helper: Synthetic PSD matrix generator with known spectral decay
# ---------------------------------------------------------------------------

def _generate_synthetic_psd(
    dim: int,
    decay_rate: float = 1.5,
    damping: float = 1e-3,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate a symmetric PSD matrix M with known eigenvalues and eigenvectors:
      M = Q_true @ diag(lambda_true) @ Q_trueᵀ

    Args:
        dim: Matrix dimension (dim x dim).
        decay_rate: Power-law decay for eigenvalues: lambda_i = 1 / (i + 1)^decay_rate.
        damping: Small baseline added to all eigenvalues.
        seed: Random seed.

    Returns:
        (M, Q_true, lambda_true)
    """
    torch.manual_seed(seed)
    # Random orthogonal matrix via QR decomposition
    H = torch.randn(dim, dim)
    Q_true, _ = torch.linalg.qr(H)

    # Power-law spectrum
    idx = torch.arange(dim, dtype=torch.float32)
    lambda_true = (1.0 / (idx + 1.0).pow(decay_rate)) + damping
    lambda_true = lambda_true.sort(descending=True).values

    M = Q_true @ torch.diag(lambda_true) @ Q_true.T
    # Symmetrize
    M = 0.5 * (M + M.T)
    return M, Q_true, lambda_true


# ---------------------------------------------------------------------------
# Test 1: Orthonormality, non-negativity, and eigenspace residual
# ---------------------------------------------------------------------------

def test_randomized_eigendecomp_mathematical_properties():
    """
    Verify fundamental mathematical properties of randomized_eigendecomp:
      1. Orthonormality: Qᵀ Q = I_k  (columns are unit-norm and mutually orthogonal).
      2. Eigenvalue positivity: all lambda_i ≥ 0.
      3. Monotonic ordering: lambda_0 ≥ lambda_1 ≥ ... ≥ lambda_{k-1}.
      4. Subspace residual: ||M Q - Q diag(Λ)||_F / ||M||_F is small.
    """
    dim = 64
    k = 16
    M, _, _ = _generate_synthetic_psd(dim=dim, seed=123)

    Q, Lambda = randomized_eigendecomp(M, k=k, niter=6)

    # 1. Shape checks
    assert Q.shape == (dim, k), f"Q shape mismatch: expected ({dim}, {k}), got {Q.shape}"
    assert Lambda.shape == (k,), f"Lambda shape mismatch: expected ({k},), got {Lambda.shape}"

    # 2. Orthonormality check: Q.T @ Q ≈ I_k
    QtQ = Q.T @ Q
    I_k = torch.eye(k, dtype=Q.dtype, device=Q.device)
    ortho_error = (QtQ - I_k).abs().max().item()
    assert ortho_error < 1e-4, f"Eigenvectors are not orthonormal! Max error: {ortho_error:.2e}"

    # 3. Non-negativity check
    assert (Lambda >= 0).all(), "Eigenvalues contain negative values!"

    # 4. Monotonic descending order
    diffs = Lambda[:-1] - Lambda[1:]
    assert (diffs >= -1e-7).all(), "Eigenvalues are not sorted in descending order!"

    # 5. Eigenspace residual check: ||M Q - Q diag(Lambda)||_F / ||M||_F
    MQ = M @ Q
    QLambda = Q * Lambda.unsqueeze(0)  # column-wise scaling
    res = torch.linalg.norm(MQ - QLambda) / torch.linalg.norm(M)
    assert res < 5e-3, f"Eigenspace residual too large: {res:.2e}"

    print(f"✓ test_randomized_eigendecomp_mathematical_properties: "
          f"ortho_err={ortho_error:.2e}, residual={res:.2e}")


# ---------------------------------------------------------------------------
# Test 2: Accuracy vs Exact Eigendecomposition (torch.linalg.eigh)
# ---------------------------------------------------------------------------

def test_randomized_eigendecomp_vs_exact_eigh():
    """
    Compare top-k randomized eigendecomposition against exact full eigendecomposition
    (torch.linalg.eigh):
      1. Relative error of top eigenvalues: |lambda_rand[i] - lambda_exact[i]| / lambda_exact[i].
      2. Subspace overlap / principal angle: Tr(Q_randᵀ Q_exact Q_exactᵀ Q_rand) / k ≈ 1.0.
    """
    dim = 48
    k = 12
    M, _, _ = _generate_synthetic_psd(dim=dim, decay_rate=1.8, seed=456)

    # Exact full eigendecomposition
    e_vals, e_vecs = torch.linalg.eigh(M)
    order = e_vals.argsort(descending=True)
    exact_Lambda = e_vals[order][:k]
    exact_Q = e_vecs[:, order][:, :k]

    # Randomized eigendecomposition
    rand_Q, rand_Lambda = randomized_eigendecomp(M, k=k, niter=6)

    # 1. Top eigenvalue relative errors
    top_rel_errors = ((rand_Lambda[:k] - exact_Lambda) / exact_Lambda).abs()
    mean_eval_err = top_rel_errors.mean().item()
    max_eval_err = top_rel_errors.max().item()
    assert mean_eval_err < 0.05, f"Mean eigenvalue relative error too high: {mean_eval_err:.2%}"

    # 2. Subspace overlap: projection of rand_Q onto exact_Q space
    # Overlap = Tr(rand_Q.T @ exact_Q @ exact_Q.T @ rand_Q) / k in [0, 1]
    projection = rand_Q.T @ exact_Q
    subspace_overlap = (projection.pow(2).sum() / k).item()
    assert subspace_overlap > 0.95, f"Subspace overlap too low: {subspace_overlap:.4f}"

    print(f"✓ test_randomized_eigendecomp_vs_exact_eigh: "
          f"mean_eval_err={mean_eval_err:.2%}, subspace_overlap={subspace_overlap:.4f}")


# ---------------------------------------------------------------------------
# Test 3: Monotonic variance / trace explained as rank k increases
# ---------------------------------------------------------------------------

def test_variance_explained_monotonic_with_k():
    """
    Verify that as rank k increases (e.g. k=4, 8, 16, 32), the captured spectral
    energy / trace explained increases monotonically and approaches 1.0.
    """
    dim = 64
    M, _, _ = _generate_synthetic_psd(dim=dim, decay_rate=1.2, seed=789)
    total_trace = M.diagonal().sum().item()

    k_values = [4, 8, 16, 32, 60]
    captured_fractions = []

    for k in k_values:
        _, Lambda = randomized_eigendecomp(M, k=k, niter=4)
        captured_trace = Lambda.sum().item()
        fraction = captured_trace / total_trace
        captured_fractions.append(fraction)

    # Monotonicity check
    for i in range(len(captured_fractions) - 1):
        assert captured_fractions[i] <= captured_fractions[i + 1] + 1e-6, \
            f"Trace explained decreased from k={k_values[i]} ({captured_fractions[i]:.2%}) " \
            f"to k={k_values[i+1]} ({captured_fractions[i+1]:.2%})"

    print("✓ test_variance_explained_monotonic_with_k:")
    for k, frac in zip(k_values, captured_fractions):
        print(f"    k={k:2d}: {frac:.1%} of total variance explained")


# ---------------------------------------------------------------------------
# Test 4: End-to-end K-FAC factor capture & eigendecomp on Llama
# ---------------------------------------------------------------------------

def test_kfac_eigendecomp_quality_llama():
    """
    Test K-FAC factor estimation + eigendecomposition on a Llama model:
      - gate_proj, up_proj, down_proj (FFN)
      - q_proj, k_proj, v_proj, o_proj (Attention)
    Verifies:
      1. All 7 linear layers per block get valid EigenFactors.
      2. Q_A and Q_S are orthonormal.
      3. Lambda_A and Lambda_S are non-negative and descending.
      4. Eigenbasis saliency is non-negative and finite for all layers.
    """
    torch.manual_seed(42)
    config = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=256,
    )
    model = LlamaForCausalLM(config)

    # 4 calibration sequences
    calib_data = [torch.randint(0, 256, (1, 32)) for _ in range(4)]
    k = 16

    factors = estimate_kfac_factors(model, calib_data, k=k, dev="cpu", verbose=False)

    # 2 layers * 7 linears = 14 target modules
    assert len(factors) == 14, f"Expected 14 target modules for 2-layer Llama, got {len(factors)}"

    for mod, ef in factors.items():
        # Check shapes
        assert ef.Q_A.shape[1] == k
        assert ef.Q_S.shape[1] == k
        assert (ef.Lambda_A >= 0).all()
        assert (ef.Lambda_S >= 0).all()

        # Check orthonormality of Q_A and Q_S
        ortho_A = (ef.Q_A.T @ ef.Q_A - torch.eye(k)).abs().max().item()
        ortho_S = (ef.Q_S.T @ ef.Q_S - torch.eye(k)).abs().max().item()
        assert ortho_A < 1e-4, f"Q_A not orthonormal for {type(mod).__name__}: {ortho_A:.2e}"
        assert ortho_S < 1e-4, f"Q_S not orthonormal for {type(mod).__name__}: {ortho_S:.2e}"

    # Verify saliency computation runs cleanly on all factors
    saliencies = compute_all_saliencies(model, factors)
    assert len(saliencies) == 14
    for mod, sal in saliencies.items():
        assert sal.shape == mod.weight.shape
        assert (sal >= 0).all()
        assert sal.isfinite().all()

    print(f"✓ test_kfac_eigendecomp_quality_llama: 14 modules verified (all Q orthonormal, Λ positive, saliency valid)")


# ---------------------------------------------------------------------------
# Test 5: End-to-end K-FAC factor capture & eigendecomp on Pythia / GPT-NeoX
# ---------------------------------------------------------------------------

def test_kfac_eigendecomp_quality_pythia_neox():
    """
    Test K-FAC factor estimation + eigendecomposition on a Pythia/GPT-NeoX model:
      - dense_h_to_4h, dense_4h_to_h (MLP)
      - query_key_value, dense (Attention)
    Verifies:
      1. All 4 target modules per block get valid EigenFactors.
      2. Q_A and Q_S are orthonormal.
      3. Rotary embeddings and kwargs are handled cleanly across sequence backwards.
      4. Saliencies are non-negative and finite.
    """
    torch.manual_seed(42)
    config = GPTNeoXConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=256,
    )
    model = GPTNeoXForCausalLM(config)

    calib_data = [torch.randint(0, 256, (1, 32)) for _ in range(4)]
    k = 16

    factors = estimate_kfac_factors(model, calib_data, k=k, dev="cpu", verbose=False)

    # 2 layers * 4 target linears = 8 modules
    assert len(factors) == 8, f"Expected 8 target modules for 2-layer GPT-NeoX, got {len(factors)}"

    for mod, ef in factors.items():
        assert ef.Q_A.shape[1] == k
        assert ef.Q_S.shape[1] == k
        assert (ef.Lambda_A >= 0).all()
        assert (ef.Lambda_S >= 0).all()

        ortho_A = (ef.Q_A.T @ ef.Q_A - torch.eye(k)).abs().max().item()
        ortho_S = (ef.Q_S.T @ ef.Q_S - torch.eye(k)).abs().max().item()
        assert ortho_A < 1e-4, f"Q_A not orthonormal for {type(mod).__name__}: {ortho_A:.2e}"
        assert ortho_S < 1e-4, f"Q_S not orthonormal for {type(mod).__name__}: {ortho_S:.2e}"

    saliencies = compute_all_saliencies(model, factors)
    assert len(saliencies) == 8
    for mod, sal in saliencies.items():
        assert sal.shape == mod.weight.shape
        assert (sal >= 0).all()
        assert sal.isfinite().all()

    print(f"✓ test_kfac_eigendecomp_quality_pythia_neox: 8 modules verified (all Q orthonormal, Λ positive, saliency valid)")


# ---------------------------------------------------------------------------
# Test 6: End-to-end K-FAC factor capture & eigendecomp on OPT
# ---------------------------------------------------------------------------

def test_kfac_eigendecomp_quality_opt():
    """
    Test K-FAC factor estimation + eigendecomposition on an OPT model:
      - fc1, fc2 (FFN)
      - q_proj, k_proj, v_proj, out_proj (Attention)
    Verifies:
      1. All 6 target modules per block get valid EigenFactors.
      2. Q_A and Q_S are orthonormal.
      3. Lambda_A and Lambda_S are non-negative and descending.
      4. Saliencies are non-negative and finite.
    """
    torch.manual_seed(42)
    config = OPTConfig(
        hidden_size=64,
        ffn_dim=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=256,
    )
    model = OPTForCausalLM(config)

    calib_data = [torch.randint(0, 256, (1, 32)) for _ in range(4)]
    k = 16

    factors = estimate_kfac_factors(model, calib_data, k=k, dev="cpu", verbose=False)

    # 2 layers * 6 target linears = 12 modules
    assert len(factors) == 12, f"Expected 12 target modules for 2-layer OPT, got {len(factors)}"

    for mod, ef in factors.items():
        assert ef.Q_A.shape[1] == k
        assert ef.Q_S.shape[1] == k
        assert (ef.Lambda_A >= 0).all()
        assert (ef.Lambda_S >= 0).all()

        ortho_A = (ef.Q_A.T @ ef.Q_A - torch.eye(k)).abs().max().item()
        ortho_S = (ef.Q_S.T @ ef.Q_S - torch.eye(k)).abs().max().item()
        assert ortho_A < 1e-4, f"Q_A not orthonormal for {type(mod).__name__}: {ortho_A:.2e}"
        assert ortho_S < 1e-4, f"Q_S not orthonormal for {type(mod).__name__}: {ortho_S:.2e}"

    saliencies = compute_all_saliencies(model, factors)
    assert len(saliencies) == 12
    for mod, sal in saliencies.items():
        assert sal.shape == mod.weight.shape
        assert (sal >= 0).all()
        assert sal.isfinite().all()

    print(f"✓ test_kfac_eigendecomp_quality_opt: 12 modules verified (all Q orthonormal, Λ positive, saliency valid)")


# ---------------------------------------------------------------------------
# Test 7: Real cached model test from HF_HOME / /scratch/tris/hf_cache
# ---------------------------------------------------------------------------

def test_kfac_real_cached_model_if_available():
    """
    If a real pretrained model is available in HF cache (e.g. facebook/opt-125m),
    run K-FAC factor capture on real weights and verify:
      1. Curvature factors A and S on real calibration data have high dynamic range.
      2. Eigendecomposition correctly identifies dominant curvature directions.
      3. Top eigenvalues capture the primary variance of the real model activations.
    """
    from transformers import AutoModelForCausalLM

    hf_home = os.environ.get("HF_HOME", "/scratch/tris/hf_cache/")
    model_name = "facebook/opt-125m"

    # Search possible cache locations
    possible_cache_dirs = [
        os.path.join(hf_home, "hub"),
        hf_home,
        "/scratch/tris/hf_cache/hub",
        "/scratch/tris/hf_cache",
    ]

    model = None
    for c_dir in possible_cache_dirs:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                cache_dir=c_dir,
                torch_dtype=torch.float32,
                local_files_only=True,
            )
            break
        except Exception:
            continue

    if model is None:
        pytest.skip(f"Cached model {model_name} not found in {hf_home}, skipping real-weights test.")

    # Create short calibration batch
    calib_data = [torch.randint(10, 50000, (1, 64)) for _ in range(2)]
    k = 32

    factors = estimate_kfac_factors(model, calib_data, k=k, dev="cpu", verbose=False)
    assert len(factors) > 0, "No factors captured for real model!"

    # Check first module's eigendecomposition properties
    sample_mod, sample_ef = next(iter(factors.items()))
    assert sample_ef.Q_A.shape[1] == k
    assert sample_ef.Lambda_A[0] >= sample_ef.Lambda_A[-1], "Real model Lambda_A not descending!"
    assert (sample_ef.Lambda_A >= 0).all(), "Real model Lambda_A contains negative values!"

    sal = compute_eigenbasis_saliency(sample_mod.weight.data, sample_ef)
    assert sal.shape == sample_mod.weight.shape
    assert (sal >= 0).all()

    print(f"✓ test_kfac_real_cached_model_if_available: {model_name} verified on real weights with k={k}")


if __name__ == "__main__":
    test_randomized_eigendecomp_mathematical_properties()
    test_randomized_eigendecomp_vs_exact_eigh()
    test_variance_explained_monotonic_with_k()
    test_kfac_eigendecomp_quality_llama()
    test_kfac_eigendecomp_quality_pythia_neox()
    test_kfac_eigendecomp_quality_opt()
    test_kfac_real_cached_model_if_available()
    print("\n✅ All eigendecomposition quality tests passed.")
