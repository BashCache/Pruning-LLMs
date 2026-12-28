"""
OBS (Optimal Brain Surgeon): Damped inverse of the exact block Hessian, small blocks only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from .base import (
    BlockSpec,
    CurvatureEstimator,
    LossFn,
    explicit_block_hessian,
    flatten_vec,
    unflatten_vec,
)


class OBSEstimator(CurvatureEstimator):
    name = "obs"

    def __init__(
        self,
        block: BlockSpec,
        reduction: str = "mean",
        explicit_max_params: int = 5000,
    ) -> None:
        super().__init__(block, reduction=reduction)
        self.explicit_max_params = explicit_max_params
        self._H: Optional[torch.Tensor] = None
        self._inv_cache: Dict[float, torch.Tensor] = {}
        self.min_eig: Optional[float] = None

    def fit(
        self,
        model: nn.Module,
        batches: List[Any],
        loss_fn: LossFn,
        exact_hessian: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> "OBSEstimator":
        if self.block.numel > self.explicit_max_params:
            raise ValueError(
                f"OBS is restricted to small blocks (<= {self.explicit_max_params} params); "
                f"got {self.block.name} with {self.block.numel} params."
            )
        if exact_hessian is not None:
            H = exact_hessian.detach().clone()
        else:
            H = explicit_block_hessian(
                loss_fn=loss_fn,
                model=model,
                batches=batches,
                param=self.block.param,
                reduction=self.reduction,
            )
        self._H = 0.5 * (H + H.t())
        self._inv_cache.clear()
        eigvals = torch.linalg.eigvalsh(self._H.double())
        self.min_eig = float(eigvals.min().item())
        self.metadata["min_eig"] = self.min_eig
        return self

    def _get_inv(self, damping: float) -> torch.Tensor:
        assert self._H is not None
        key = float(damping)
        if key not in self._inv_cache:
            p = self.block.numel
            H_d = self._H + key * torch.eye(p, dtype=self._H.dtype, device=self._H.device)
            self._inv_cache[key] = torch.linalg.inv(H_d)
        return self._inv_cache[key]

    def mvp(self, v: torch.Tensor) -> torch.Tensor:
        assert self._H is not None
        vf = flatten_vec(v, self.block.shape).to(self._H.device, self._H.dtype)
        return unflatten_vec(self._H @ vf, self.block.shape).to(v.dtype)

    def inv_mvp(self, v: torch.Tensor, damping: float = 0.0) -> torch.Tensor:
        H_inv = self._get_inv(damping)
        vf = flatten_vec(v, self.block.shape).to(H_inv.device, H_inv.dtype)
        return unflatten_vec(H_inv @ vf, self.block.shape).to(v.dtype)

    def inv_diag(self, damping: float = 0.0) -> torch.Tensor:
        H_inv = self._get_inv(damping)
        return H_inv.diagonal().reshape(self.block.shape)

    def diag(self) -> torch.Tensor:
        assert self._H is not None
        return self._H.diagonal().reshape(self.block.shape)

    def dense(self) -> torch.Tensor:
        assert self._H is not None
        return self._H
