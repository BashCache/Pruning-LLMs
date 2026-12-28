"""
KFAC curvature estimator: H~ = G kron A.

For a Linear layer y = W x + b with W in R^{d_out x d_in} stored in row-major
order vec(W) = W.reshape(-1):
  - A = E[x x^T] in R^{d_in x d_in}   (layer input covariance)
  - G = E[g g^T] in R^{d_out x d_out} (output gradient covariance, labels sampled from model)
  - (G kron A) @ vec(V) = vec(G @ V @ A^T) = vec(G @ V @ A)

Also supports Experiment 5 timestep-aware variants:
  - Global KFAC: one G, A over all timesteps
  - Per-timestep KFAC: one (G_t, A_t) per timestep bin
  - Timestep-weighted KFAC: sum_t w_t (G_t kron A_t)
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .base import BlockSpec, CurvatureEstimator, LossFn, infer_loss_token_count, unflatten_vec
from .diag_fisher import default_sampled_label_loss

_infer_loss_token_count = infer_loss_token_count  # backwards-compatible name

# 'per_token' is the only convention: per-batch Hessian scale, batches weighted uniformly
# (see the convention block in base.py). Anything else is rejected rather than silently ignored.
TOKEN_CONVENTIONS = {"per_token"}


def _infer_batch_size(batch: Any) -> int:
    if isinstance(batch, dict):
        for v in batch.values():
            if isinstance(v, torch.Tensor) and v.dim() >= 1:
                return int(v.shape[0])
    elif isinstance(batch, (tuple, list)) and len(batch) > 0 and isinstance(batch[0], torch.Tensor):
        return int(batch[0].shape[0])
    elif isinstance(batch, torch.Tensor) and batch.dim() >= 1:
        return int(batch.shape[0])
    return 1


def compute_timestep_weights(
    rule: str,
    bins: List[Any],
    total_timesteps: int = 1000,
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
) -> Dict[Any, float]:
    """
    Fixed pre-specified timestep weighting rules for Experiment 5.
    `bins` can be integer timesteps or bin center floats/ints.
    Returns normalized weights summing to 1.0.
    """
    w: Dict[Any, float] = {}
    T = float(max(total_timesteps, 1))
    for b in bins:
        t = float(b)
        r = max(0.0, 1.0 - t / T)
        if rule == "uniform":
            w[b] = 1.0
        elif rule == "inv_linear":
            w[b] = max(r, 1e-6)
        elif rule == "inv_quadratic":
            w[b] = max(r * r, 1e-6)
        elif rule == "snr":
            w[b] = max(1e-6, (T - t) / (t + 10.0))
        elif rule == "log_decay":
            log_T = math.log(T) if T > 1.0 else 1.0
            t_term = max(1.0, T - t + 1.0)
            w[b] = max(1e-6, alpha_min + ((alpha_max - alpha_min) / log_T) * math.log(t_term))
        else:
            raise ValueError(f"Unknown timestep weighting rule '{rule}'.")
    total = sum(w.values()) or 1.0
    return {k: v / total for k, v in w.items()}


def collect_kronecker_factors(
    model: nn.Module,
    block: BlockSpec,
    batches: List[Any],
    loss_fn: Optional[LossFn] = None,
    sampled_loss_fn: Optional[Callable[[nn.Module, Any, Optional[torch.Generator]], torch.Tensor]] = None,
    use_sampled_labels: bool = True,
    reduction: str = "mean",
    token_convention: str = "per_token",
    shift_logits: bool = False,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Collect Kronecker factors (A, G) for a single nn.Linear block.

    Convention 'per_token' (the only one; see base.py): for batch b with N_b layer positions,
    M_b loss tokens and g_s = dL_b/d out_s the gradient of the batch-MEAN loss,
        A_b = (1 / N_b) sum_s x_s x_s^T
        G_b = M_b * sum_s g_s g_s^T          ( = (1/M_b) sum_s (M_b g_s)(M_b g_s)^T )
    so that G_b kron A_b approximates H_b, the Hessian of batch b's mean loss, at any mask
    ratio; then A = mean_b A_b, G = mean_b G_b (each batch weighted equally, like the exact
    Hessian reference). Previously G_b was divided by N_b, which made KFAC ~ r_b * H_b and
    weighted high-mask-ratio timesteps up to 8x more than the reference.
    For 1 input vector (B=1, S=1) this equals the exact Fisher G kron A.
    """
    if not isinstance(block.module, nn.Linear):
        raise TypeError(f"KFAC only supports nn.Linear modules, got {type(block.module)}")
    if token_convention not in TOKEN_CONVENTIONS:
        raise ValueError(f"token_convention must be one of {sorted(TOKEN_CONVENTIONS)}, got '{token_convention}'")

    d_out, d_in = block.shape
    dtype = block.param.dtype
    device = block.param.device

    A_acc = torch.zeros((d_in, d_in), dtype=dtype, device=device)
    G_acc = torch.zeros((d_out, d_out), dtype=dtype, device=device)
    n_act_tokens = 0
    n_batches = 0
    n_seqs = 0
    total_loss_tokens = 0

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    state: Dict[str, Optional[torch.Tensor]] = {"inp": None, "out": None}

    def fwd_hook(_mod, inp, out):
        x = inp[0].detach()
        if x.dim() >= 3:
            x = x.reshape(-1, x.shape[-1])
        elif x.dim() == 1:
            x = x.unsqueeze(0)
        state["inp"] = x
        state["out"] = out

    h_fwd = block.module.register_forward_hook(fwd_hook)
    try:
        for batch in batches:
            state["inp"] = None
            state["out"] = None

            if use_sampled_labels:
                if sampled_loss_fn is not None:
                    loss = sampled_loss_fn(model, batch, gen)
                else:
                    loss = default_sampled_label_loss(model, batch, generator=gen, shift_logits=shift_logits)
            else:
                assert loss_fn is not None, "loss_fn must be provided when use_sampled_labels=False"
                loss = loss_fn(model, batch)

            x = state["inp"]
            out = state["out"]
            if x is None or out is None:
                continue

            # Differentiate directly w.r.t. the layer output so gradients always flow
            # cleanly in multi-layer models without relying on module backward hooks.
            g = torch.autograd.grad(loss, out, retain_graph=False)[0].detach()
            state["out"] = None
            if g.dim() >= 3:
                g = g.reshape(-1, g.shape[-1])
            elif g.dim() == 1:
                g = g.unsqueeze(0)

            loss_tokens = infer_loss_token_count(batch)
            b_size = _infer_batch_size(batch)
            n_b = int(x.shape[0])
            if reduction == "mean":
                # Per-batch Hessian scale, then uniform average over batches (see docstring).
                A_acc += x.t().mm(x) / float(n_b)
                G_acc += float(loss_tokens) * g.t().mm(g)
            else:
                A_acc += x.t().mm(x)
                G_acc += g.t().mm(g)
            n_act_tokens += n_b
            total_loss_tokens += loss_tokens
            n_seqs += b_size
            n_batches += 1
    finally:
        state["inp"] = None
        state["out"] = None
        h_fwd.remove()

    if n_batches == 0:
        raise RuntimeError(
            f"KFAC fit collected 0 batches for block '{block.name}'. "
            "Verify the module is executed in the forward pass and batches are non-empty."
        )

    if reduction == "mean":
        A = A_acc / float(n_batches)
        G = G_acc / float(n_batches)
    else:
        A = A_acc
        G = G_acc

    A = 0.5 * (A + A.t())
    G = 0.5 * (G + G.t())
    meta = {
        "n_act_tokens": n_act_tokens,
        "n_sequences": n_seqs,
        "n_batches": n_batches,
        "total_loss_tokens": total_loss_tokens,
        "token_convention": token_convention,
        "use_sampled_labels": use_sampled_labels,
    }
    return A.detach(), G.detach(), meta


class KFACEstimator(CurvatureEstimator):
    name = "kfac"

    def __init__(
        self,
        block: BlockSpec,
        reduction: str = "mean",
        token_convention: str = "per_token",
        use_sampled_labels: bool = True,
        shift_logits: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__(block, reduction=reduction)
        self.token_convention = token_convention
        self.use_sampled_labels = use_sampled_labels
        self.shift_logits = shift_logits
        self.seed = seed

        self.A: Optional[torch.Tensor] = None
        self.G: Optional[torch.Tensor] = None
        self._eig_A: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._eig_G: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.metadata["token_convention"] = token_convention
        self.metadata["labels"] = "sampled_from_model" if use_sampled_labels else "empirical"

    def fit(
        self,
        model: nn.Module,
        batches: List[Any],
        loss_fn: Optional[LossFn] = None,
        sampled_loss_fn: Optional[Callable[[nn.Module, Any, Optional[torch.Generator]], torch.Tensor]] = None,
        **kwargs: Any,
    ) -> "KFACEstimator":
        A, G, meta = collect_kronecker_factors(
            model=model,
            block=self.block,
            batches=batches,
            loss_fn=loss_fn,
            sampled_loss_fn=sampled_loss_fn,
            use_sampled_labels=self.use_sampled_labels,
            reduction=self.reduction,
            token_convention=self.token_convention,
            shift_logits=self.shift_logits,
            seed=self.seed,
        )
        self.A = A
        self.G = G
        self._eig_A = None
        self._eig_G = None
        self.metadata.update(meta)
        return self

    def _ensure_eigs(self) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        assert self.A is not None and self.G is not None
        if self._eig_A is None:
            lam_A, Q_A = torch.linalg.eigh(self.A.double())
            self._eig_A = (lam_A.clamp(min=0.0).to(self.A.dtype), Q_A.to(self.A.dtype))
        if self._eig_G is None:
            lam_G, Q_G = torch.linalg.eigh(self.G.double())
            self._eig_G = (lam_G.clamp(min=0.0).to(self.G.dtype), Q_G.to(self.G.dtype))
        return self._eig_A, self._eig_G

    def eigendecomposition(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (Q_A, lam_A, Q_G, lam_G)."""
        (lam_A, Q_A), (lam_G, Q_G) = self._ensure_eigs()
        return Q_A, lam_A, Q_G, lam_G

    def mvp(self, v: torch.Tensor) -> torch.Tensor:
        assert self.A is not None and self.G is not None
        V = unflatten_vec(v, self.block.shape).to(self.A.device, self.A.dtype)
        # (G kron A) @ vec_row(V) == vec_row(G @ V @ A^T) == vec_row(G @ V @ A)
        out = self.G @ V @ self.A
        return out.reshape(v.shape).to(v.dtype)

    def inv_mvp(self, v: torch.Tensor, damping: float = 0.0) -> torch.Tensor:
        """
        Exact inverse of (G kron A + damping * I) via Kronecker eigendecomposition:
            (G kron A + lam I)^{-1} vec(V) = vec( Q_G ( (Q_G^T V Q_A) / (lam_G lam_A^T + lam) ) Q_A^T )
        """
        (lam_A, Q_A), (lam_G, Q_G) = self._ensure_eigs()
        V = unflatten_vec(v, self.block.shape).to(Q_A.device, Q_A.dtype)
        V_rot = Q_G.t() @ V @ Q_A
        denom = torch.outer(lam_G, lam_A) + max(float(damping), 1e-12)
        out = Q_G @ (V_rot / denom) @ Q_A.t()
        return out.reshape(v.shape).to(v.dtype)

    def inv_diag(self, damping: float = 0.0) -> torch.Tensor:
        """Exact diagonal of (G kron A + damping * I)^{-1}."""
        (lam_A, Q_A), (lam_G, Q_G) = self._ensure_eigs()
        inv_eig = 1.0 / (torch.outer(lam_G, lam_A) + max(float(damping), 1e-12))
        return (Q_G * Q_G) @ inv_eig @ (Q_A * Q_A).t()

    def diag(self) -> torch.Tensor:
        assert self.A is not None and self.G is not None
        return torch.outer(self.G.diagonal(), self.A.diagonal())


class TimestepWeightedKFACEstimator(CurvatureEstimator):
    """
    Timestep-weighted KFAC for Experiment 5:
        H~ = sum_t w_t (G_t kron A_t), with sum_t w_t = 1.
    """

    name = "kfac_timestep_weighted"

    def __init__(
        self,
        block: BlockSpec,
        weights: Dict[Any, float],
        estimators: Dict[Any, KFACEstimator],
        reduction: str = "mean",
        inv_diag_probes: int = 64,
        seed: int = 0,
    ) -> None:
        super().__init__(block, reduction=reduction)
        total = sum(weights.values()) or 1.0
        self.weights: Dict[Any, float] = {k: float(v) / total for k, v in weights.items()}
        self.estimators = estimators
        # The inverse diagonal of a sum of Kronecker products has no closed form; it is
        # estimated by Hutchinson probes (see inv_diag). Probe count and seed are fixed per run.
        self.inv_diag_probes = int(inv_diag_probes)
        self.seed = int(seed)
        # Build average Kronecker preconditioner (G_bar kron A_bar) for fast PCG inv_mvp
        A_bar = None
        G_bar = None
        for bin_id, w in self.weights.items():
            est = self.estimators[bin_id]
            assert est.A is not None and est.G is not None
            A_bar = w * est.A if A_bar is None else A_bar + w * est.A
            G_bar = w * est.G if G_bar is None else G_bar + w * est.G
        self._precond = KFACEstimator(block, reduction=reduction)
        self._precond.A = A_bar
        self._precond.G = G_bar

    def fit(
        self,
        model: nn.Module,
        batches: List[Any],
        loss_fn: LossFn,
        **kwargs: Any,
    ) -> "TimestepWeightedKFACEstimator":
        return self

    def mvp(self, v: torch.Tensor) -> torch.Tensor:
        out: Optional[torch.Tensor] = None
        for bin_id, w in self.weights.items():
            term = w * self.estimators[bin_id].mvp(v)
            out = term if out is None else out + term
        assert out is not None
        return out

    def inv_mvp(self, v: torch.Tensor, damping: float = 0.0, tol: float = 1e-10, max_iter: int = 200) -> torch.Tensor:
        """Solve (sum_t w_t (G_t kron A_t) + damping * I) x = v via Kronecker-preconditioned CG."""
        lam = max(float(damping), 1e-12)
        b = v.reshape(self.block.shape)
        x = torch.zeros_like(b)
        r = b - (self.mvp(x) + lam * x)
        z = self._precond.inv_mvp(r, damping=lam)
        p = z.clone()
        rz_old = (r * z).sum()
        if r.norm().item() < tol:
            return x.reshape(v.shape)
        for _ in range(max_iter):
            Ap = self.mvp(p) + lam * p
            denom = (p * Ap).sum()
            if denom.abs().item() < 1e-30:
                break
            alpha = rz_old / denom
            x = x + alpha * p
            r = r - alpha * Ap
            if r.norm().item() < tol:
                break
            z = self._precond.inv_mvp(r, damping=lam)
            rz_new = (r * z).sum()
            p = z + (rz_new / rz_old) * p
            rz_old = rz_new
        return x.reshape(v.shape)

    def inv_diag(self, damping: float = 0.0) -> torch.Tensor:
        """
        Hutchinson estimate of diag((H~ + damping I)^-1) with Rademacher probes z:
            E[z * (H~ + damping I)^-1 z] = diag((H~ + damping I)^-1).
        Unbiased, with variance from off-diagonal entries; the probe count is reported in
        metadata so the noise can be checked. Deterministic given (seed, probe count).
        """
        gen = torch.Generator(device=self.block.param.device)
        gen.manual_seed(self.seed)
        acc = torch.zeros(self.block.shape, dtype=self.block.param.dtype, device=self.block.param.device)
        for _ in range(self.inv_diag_probes):
            z = (
                torch.randint(0, 2, self.block.shape, generator=gen, device=self.block.param.device)
                .to(self.block.param.dtype)
                * 2.0
                - 1.0
            )
            acc += z * self.inv_mvp(z, damping=damping)
        self.metadata["inv_diag_probes"] = self.inv_diag_probes
        return acc / max(self.inv_diag_probes, 1)

    def diag(self) -> torch.Tensor:
        out: Optional[torch.Tensor] = None
        for bin_id, w in self.weights.items():
            term = w * self.estimators[bin_id].diag()
            out = term if out is None else out + term
        assert out is not None
        return out
