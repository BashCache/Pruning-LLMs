"""
Exact block Hessian curvature estimator.

Uses explicit row-by-row second derivatives when block.numel <= explicit_max_params,
and Hessian-vector products (Pearlmutter double backward) + iterative solver above.
"""

from __future__ import annotations

from typing import Any, List, Optional

import torch
import torch.nn as nn

from .base import (
    BlockSpec,
    CurvatureEstimator,
    LossFn,
    block_hvp,
    explicit_block_hessian,
    flatten_vec,
    unflatten_vec,
)


def _minres_or_cg_solve(
    matvec,
    b: torch.Tensor,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> torch.Tensor:
    """Conjugate gradient / fallback solver for SPD damped Hessian systems."""
    x = torch.zeros_like(b)
    r = b - matvec(x)
    p = r.clone()
    rs_old = torch.dot(r, r)
    if rs_old.sqrt().item() < tol:
        return x
    for _ in range(min(max_iter, b.numel())):
        Ap = matvec(p)
        denom = torch.dot(p, Ap)
        if denom.abs().item() < 1e-30:
            break
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = torch.dot(r, r)
        if rs_new.sqrt().item() < tol:
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x


class ExactHessianEstimator(CurvatureEstimator):
    name = "exact_hessian"

    def __init__(
        self,
        block: BlockSpec,
        reduction: str = "mean",
        explicit_max_params: int = 5000,
        hutchinson_probes: int = 32,
        cg_max_iter: int = 200,
        cg_tol: float = 1e-8,
        seed: int = 42,
    ) -> None:
        super().__init__(block, reduction=reduction)
        self.explicit_max_params = explicit_max_params
        self.hutchinson_probes = hutchinson_probes
        self.cg_max_iter = cg_max_iter
        self.cg_tol = cg_tol
        self.seed = seed

        self._H: Optional[torch.Tensor] = None
        self._eigvals: Optional[torch.Tensor] = None
        self._diag: Optional[torch.Tensor] = None
        self._model: Optional[nn.Module] = None
        self._batches: Optional[List[Any]] = None
        self._loss_fn: Optional[LossFn] = None
        self.is_explicit: bool = False
        self.min_eig: Optional[float] = None

    def fit(
        self,
        model: nn.Module,
        batches: List[Any],
        loss_fn: LossFn,
        **kwargs: Any,
    ) -> "ExactHessianEstimator":
        self._model = model
        self._batches = list(batches)
        self._loss_fn = loss_fn

        if self.block.numel <= self.explicit_max_params:
            self.is_explicit = True
            H = explicit_block_hessian(
                loss_fn=loss_fn,
                model=model,
                batches=self._batches,
                param=self.block.param,
                reduction=self.reduction,
            )
            self._H = H
            eigvals = torch.linalg.eigvalsh(H.double())
            self._eigvals = eigvals.to(H.dtype)
            self.min_eig = float(eigvals.min().item())
            self._diag = H.diagonal().reshape(self.block.shape).detach()
            self.metadata["mode"] = "explicit"
            self.metadata["min_eig"] = self.min_eig
            self.metadata["max_eig"] = float(eigvals.max().item())
        else:
            self.is_explicit = False
            self._H = None
            self._diag = self._estimate_hutchinson_diag()
            self.min_eig = self._estimate_min_eig_power()
            self.metadata["mode"] = "hvp"
            self.metadata["min_eig"] = self.min_eig
            self.metadata["hutchinson_probes"] = self.hutchinson_probes
        return self

    def _estimate_hutchinson_diag(self) -> torch.Tensor:
        assert self._model is not None and self._batches is not None and self._loss_fn is not None
        gen = torch.Generator(device=self.block.param.device)
        gen.manual_seed(self.seed)
        acc = torch.zeros_like(self.block.param)
        for _ in range(self.hutchinson_probes):
            z = (
                torch.randint(0, 2, self.block.shape, generator=gen, device=self.block.param.device)
                .to(self.block.param.dtype)
                * 2.0
                - 1.0
            )
            hz = block_hvp(
                self._loss_fn,
                self._model,
                self._batches,
                self.block.param,
                z,
                reduction=self.reduction,
            )
            acc += z * hz
        return (acc / max(self.hutchinson_probes, 1)).detach()

    def _estimate_min_eig_power(self, iters: int = 20) -> Optional[float]:
        """Rough Lanczos/power-iteration estimate of min eigenvalue for large blocks."""
        if self._model is None or self._batches is None or self._loss_fn is None:
            return None
        gen = torch.Generator(device=self.block.param.device)
        gen.manual_seed(self.seed + 101)
        v = torch.randn(self.block.shape, generator=gen, device=self.block.param.device, dtype=self.block.param.dtype)
        v = v / (v.norm() + 1e-12)
        # First estimate max eigenvalue magnitude via power iteration
        max_abs = 0.0
        w = v.clone()
        for _ in range(min(iters, 10)):
            hw = block_hvp(self._loss_fn, self._model, self._batches, self.block.param, w, reduction=self.reduction)
            norm_hw = float(hw.norm().item())
            if norm_hw < 1e-12:
                break
            max_abs = max(max_abs, norm_hw)
            w = hw / norm_hw
        # Shift by max_abs * I to find minimum eigenvalue of H
        shift = max_abs * 1.1 + 1e-6
        u = v.clone()
        min_est = 0.0
        for _ in range(iters):
            hu = block_hvp(self._loss_fn, self._model, self._batches, self.block.param, u, reduction=self.reduction)
            shifted = shift * u - hu
            rayleigh = float((u * hu).sum().item())
            min_est = rayleigh
            norm_s = float(shifted.norm().item())
            if norm_s < 1e-12:
                break
            u = shifted / norm_s
        return min_est

    def mvp(self, v: torch.Tensor) -> torch.Tensor:
        if self._H is not None:
            vf = flatten_vec(v, self.block.shape).to(self._H.device, self._H.dtype)
            out = self._H @ vf
            return unflatten_vec(out, self.block.shape).to(v.dtype)
        assert self._model is not None and self._batches is not None and self._loss_fn is not None
        return block_hvp(
            self._loss_fn,
            self._model,
            self._batches,
            self.block.param,
            v,
            reduction=self.reduction,
        )

    def inv_mvp(self, v: torch.Tensor, damping: float = 0.0) -> torch.Tensor:
        if self._H is not None:
            p = self.block.numel
            H_d = self._H + damping * torch.eye(p, dtype=self._H.dtype, device=self._H.device)
            vf = flatten_vec(v, self.block.shape).to(self._H.device, self._H.dtype)
            sol = torch.linalg.solve(H_d, vf)
            return unflatten_vec(sol, self.block.shape).to(v.dtype)

        vf = flatten_vec(v, self.block.shape)

        def matvec(x_flat: torch.Tensor) -> torch.Tensor:
            hx = self.mvp(unflatten_vec(x_flat, self.block.shape)).reshape(-1)
            return hx + damping * x_flat

        sol = _minres_or_cg_solve(matvec, vf, tol=self.cg_tol, max_iter=self.cg_max_iter)
        return unflatten_vec(sol, self.block.shape).to(v.dtype)

    def diag(self) -> torch.Tensor:
        assert self._diag is not None
        return self._diag

    def dense(self) -> torch.Tensor:
        if self._H is not None:
            return self._H
        return super().dense()
