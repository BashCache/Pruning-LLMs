"""
WoodFisher: Iterative rank-one inverse of the block empirical Fisher.

Empirical Fisher on N per-sequence gradients {g_1, ..., g_N}:
    F_emp = (1 / N) sum_n g_n g_n^T   (or sum if reduction == 'sum')

Sherman-Morrison iterative update (used explicitly on small blocks):
    H_0^{-1} = lambda^{-1} I
    H_n^{-1} = H_{n-1}^{-1} - (H_{n-1}^{-1} g_n g_n^T H_{n-1}^{-1}) / (scale + g_n^T H_{n-1}^{-1} g_n)

On large blocks (> explicit_max_params), uses the algebraically equivalent
N x N Woodbury identity:
    (lambda I + U U^T)^{-1} = lambda^{-1} I - lambda^{-2} U (I_N + lambda^{-1} U^T U)^{-1} U^T
where U = [g_1, ..., g_N] / sqrt(scale).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from .base import (
    BlockSpec,
    CurvatureEstimator,
    LossFn,
    flatten_vec,
    infer_loss_token_count,
    per_sequence_weight,
    unflatten_vec,
)
from .diag_fisher import iter_single_sequences


class WoodFisherEstimator(CurvatureEstimator):
    name = "woodfisher"

    def __init__(
        self,
        block: BlockSpec,
        reduction: str = "mean",
        explicit_max_params: int = 5000,
    ) -> None:
        super().__init__(block, reduction=reduction)
        self.explicit_max_params = explicit_max_params
        self._grads: Optional[torch.Tensor] = None  # shape (N, P)
        self._scale: float = 1.0
        self._inv_cache: Dict[float, torch.Tensor] = {}

    def fit(
        self,
        model: nn.Module,
        batches: List[Any],
        loss_fn: LossFn,
        **kwargs: Any,
    ) -> "WoodFisherEstimator":
        # Batch weighting (base.py): F = (1/B) sum_b sum_{n in b} (M_n^2 / M_b) g_n g_n^T.
        # Stored as rows u_n = g_n * sqrt(M_n^2 / M_b) with scale = number of batches, so the
        # Sherman-Morrison / Woodbury code below is unchanged.
        grads: List[torch.Tensor] = []
        n_batches = 0
        for batch in batches:
            m_b = infer_loss_token_count(batch)
            n_batches += 1
            for seq_batch in iter_single_sequences(batch):
                loss = loss_fn(model, seq_batch)
                g = torch.autograd.grad(loss, self.block.param, retain_graph=False)[0].detach()
                if self.reduction == "mean":
                    g = g * (per_sequence_weight(seq_batch, m_b) ** 0.5)
                grads.append(g.reshape(-1))
        if not grads:
            self._grads = torch.zeros((0, self.block.numel), dtype=self.block.param.dtype, device=self.block.param.device)
            self._scale = 1.0
        else:
            self._grads = torch.stack(grads, dim=0)
            self._scale = float(n_batches) if self.reduction == "mean" else 1.0
        self.metadata["batch_weighting"] = "uniform_per_batch_hessian_scale"
        self._inv_cache.clear()
        self.metadata["n_sequences"] = len(grads)
        self.metadata["fisher_type"] = "empirical"
        return self

    def _build_sherman_morrison_inv(self, damping: float) -> torch.Tensor:
        """Exact iterative rank-one Sherman-Morrison inverse (small blocks)."""
        assert self._grads is not None
        p = self.block.numel
        lam = max(float(damping), 1e-12)
        H_inv = (1.0 / lam) * torch.eye(p, dtype=self._grads.dtype, device=self._grads.device)
        for i in range(self._grads.shape[0]):
            g = self._grads[i]
            Hg = H_inv @ g
            denom = self._scale + torch.dot(g, Hg)
            H_inv = H_inv - torch.outer(Hg, Hg) / denom
        return 0.5 * (H_inv + H_inv.t())

    def mvp(self, v: torch.Tensor) -> torch.Tensor:
        assert self._grads is not None
        vf = flatten_vec(v, self.block.shape).to(self._grads.device, self._grads.dtype)
        if self._grads.shape[0] == 0:
            return torch.zeros_like(v)
        gv = self._grads @ vf  # (N,)
        out = (self._grads.t() @ gv) / self._scale
        return unflatten_vec(out, self.block.shape).to(v.dtype)

    def inv_mvp(self, v: torch.Tensor, damping: float = 0.0) -> torch.Tensor:
        assert self._grads is not None
        lam = max(float(damping), 1e-12)
        vf = flatten_vec(v, self.block.shape).to(self._grads.device, self._grads.dtype)
        if self._grads.shape[0] == 0:
            return unflatten_vec(vf / lam, self.block.shape).to(v.dtype)

        if self.block.numel <= self.explicit_max_params:
            key = float(lam)
            if key not in self._inv_cache:
                self._inv_cache[key] = self._build_sherman_morrison_inv(lam)
            out = self._inv_cache[key] @ vf
            return unflatten_vec(out, self.block.shape).to(v.dtype)

        # Dual N x N Woodbury identity for large blocks
        # Solve in float64: torch.linalg.solve has no bfloat16/float16 CPU kernel.
        U = (self._grads / (self._scale ** 0.5)).double()  # (N, P)
        vf64 = vf.double()
        n = U.shape[0]
        gram = U @ U.t()  # (N, N)
        M = torch.eye(n, dtype=U.dtype, device=U.device) + gram / lam
        Uv = U @ vf64
        sol_n = torch.linalg.solve(M, Uv)
        out = vf64 / lam - (U.t() @ sol_n) / (lam * lam)
        return unflatten_vec(out, self.block.shape).to(v.dtype)

    def inv_diag(self, damping: float = 0.0) -> torch.Tensor:
        assert self._grads is not None
        lam = max(float(damping), 1e-12)
        if self.block.numel <= self.explicit_max_params:
            key = float(lam)
            if key not in self._inv_cache:
                self._inv_cache[key] = self._build_sherman_morrison_inv(lam)
            return self._inv_cache[key].diagonal().reshape(self.block.shape)
        if self._grads.shape[0] == 0:
            return torch.full(self.block.shape, 1.0 / lam, dtype=self.block.param.dtype, device=self.block.param.device)
        # Computed in float64 (linalg.inv has no bfloat16/float16 CPU kernel), cast back at the end.
        U = (self._grads / (self._scale ** 0.5)).double()
        n = U.shape[0]
        M_inv = torch.linalg.inv(torch.eye(n, dtype=U.dtype, device=U.device) + (U @ U.t()) / lam)
        # diag(lambda^-1 I - lambda^-2 U^T M_inv U)
        corr = (U * (M_inv @ U)).sum(dim=0) / (lam * lam)
        d = (1.0 / lam) - corr
        return d.reshape(self.block.shape).to(self._grads.dtype)

    def diag(self) -> torch.Tensor:
        assert self._grads is not None
        if self._grads.shape[0] == 0:
            return torch.zeros(self.block.shape, dtype=self.block.param.dtype, device=self.block.param.device)
        d = (self._grads * self._grads).sum(dim=0) / self._scale
        return d.reshape(self.block.shape)
