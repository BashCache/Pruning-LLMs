"""
SparseGPT (ablation): Hessian of layer reconstruction error ||(W - W') X||_F^2.

    H_SparseGPT = I_{d_out} kron (2 E[a a^T])

Equivalent to KFAC with G = I and A = 2 E[a a^T].
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn

from .base import BlockSpec, CurvatureEstimator, LossFn, unflatten_vec


class SparseGPTEstimator(CurvatureEstimator):
    name = "sparsegpt"

    def __init__(self, block: BlockSpec, reduction: str = "mean") -> None:
        super().__init__(block, reduction=reduction)
        self.H_in: Optional[torch.Tensor] = None  # 2 * E[a a^T], shape (d_in, d_in)
        self._eig_in: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def fit(
        self,
        model: nn.Module,
        batches: List[Any],
        loss_fn: Optional[LossFn] = None,
        **kwargs: Any,
    ) -> "SparseGPTEstimator":
        if not isinstance(block := self.block, BlockSpec) or not isinstance(block.module, nn.Linear):
            raise TypeError(f"SparseGPT requires nn.Linear block, got {type(self.block.module)}")

        d_in = block.shape[1]
        dtype = block.param.dtype
        device = block.param.device
        A_acc = torch.zeros((d_in, d_in), dtype=dtype, device=device)
        n_tokens = 0

        def fwd_hook(_mod, inp, _out):
            nonlocal n_tokens
            x = inp[0].detach()
            if x.dim() >= 3:
                x = x.reshape(-1, x.shape[-1])
            elif x.dim() == 1:
                x = x.unsqueeze(0)
            A_acc.add_(x.t().mm(x))
            n_tokens += int(x.shape[0])

        handle = block.module.register_forward_hook(fwd_hook)
        try:
            with torch.no_grad():
                for batch in batches:
                    if isinstance(batch, dict):
                        inp = batch.get("noisy_ids", batch.get("input_ids"))
                    elif isinstance(batch, (tuple, list)):
                        inp = batch[0]
                    else:
                        inp = batch
                    model(inp)
        finally:
            handle.remove()

        if self.reduction == "mean" and n_tokens > 0:
            A = A_acc / float(n_tokens)
        else:
            A = A_acc
        H_in = 2.0 * 0.5 * (A + A.t())
        self.H_in = H_in.detach()
        self._eig_in = None
        self.metadata["n_tokens"] = n_tokens
        return self

    def _ensure_eig(self) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.H_in is not None
        if self._eig_in is None:
            lam, Q = torch.linalg.eigh(self.H_in.double())
            self._eig_in = (lam.clamp(min=0.0).to(self.H_in.dtype), Q.to(self.H_in.dtype))
        return self._eig_in

    def mvp(self, v: torch.Tensor) -> torch.Tensor:
        assert self.H_in is not None
        V = unflatten_vec(v, self.block.shape).to(self.H_in.device, self.H_in.dtype)
        # (I kron H_in) @ vec_row(V) = vec_row(V @ H_in)
        out = V @ self.H_in
        return out.reshape(v.shape).to(v.dtype)

    def inv_mvp(self, v: torch.Tensor, damping: float = 0.0) -> torch.Tensor:
        lam, Q = self._ensure_eig()
        V = unflatten_vec(v, self.block.shape).to(Q.device, Q.dtype)
        inv_lam = 1.0 / (lam + max(float(damping), 1e-12))
        out = (V @ Q) * inv_lam.unsqueeze(0) @ Q.t()
        return out.reshape(v.shape).to(v.dtype)

    def inv_diag(self, damping: float = 0.0) -> torch.Tensor:
        lam, Q = self._ensure_eig()
        inv_lam = 1.0 / (lam + max(float(damping), 1e-12))
        h_inv_diag = ((Q * Q) @ inv_lam).unsqueeze(0)  # (1, d_in)
        return h_inv_diag.expand(self.block.shape)

    def diag(self) -> torch.Tensor:
        assert self.H_in is not None
        d_in = self.H_in.diagonal().unsqueeze(0)
        return d_in.expand(self.block.shape).clone()
