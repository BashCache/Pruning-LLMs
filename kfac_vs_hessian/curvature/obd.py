"""
OBD (Optimal Brain Damage): Diagonal of the Hessian.

Exact diagonal for small blocks (<= explicit_max_params),
else Hutchinson unbiased diagonal estimator with reported standard error.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional

import torch
import torch.nn as nn

from .base import (
    BlockSpec,
    CurvatureEstimator,
    LossFn,
    block_hvp,
    explicit_block_hessian,
)


class OBDEstimator(CurvatureEstimator):
    name = "obd"

    def __init__(
        self,
        block: BlockSpec,
        reduction: str = "mean",
        explicit_max_params: int = 5000,
        hutchinson_probes: int = 32,
        seed: int = 42,
    ) -> None:
        super().__init__(block, reduction=reduction)
        self.explicit_max_params = explicit_max_params
        self.hutchinson_probes = hutchinson_probes
        self.seed = seed
        self._diag: Optional[torch.Tensor] = None
        self.hutchinson_se: Optional[float] = None

    def fit(
        self,
        model: nn.Module,
        batches: List[Any],
        loss_fn: LossFn,
        exact_hessian_diag: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> "OBDEstimator":
        if exact_hessian_diag is not None:
            self._diag = exact_hessian_diag.detach().reshape(self.block.shape).clone()
            self.hutchinson_se = 0.0
            self.metadata["mode"] = "exact_from_hessian"
            self.metadata["hutchinson_se"] = 0.0
            return self

        if self.block.numel <= self.explicit_max_params:
            H = explicit_block_hessian(
                loss_fn=loss_fn,
                model=model,
                batches=batches,
                param=self.block.param,
                reduction=self.reduction,
            )
            self._diag = H.diagonal().reshape(self.block.shape).detach()
            self.hutchinson_se = 0.0
            self.metadata["mode"] = "exact_diagonal"
            self.metadata["hutchinson_se"] = 0.0
        else:
            gen = torch.Generator(device=self.block.param.device)
            gen.manual_seed(self.seed)
            estimates = []
            for _ in range(self.hutchinson_probes):
                z = (
                    torch.randint(
                        0,
                        2,
                        self.block.shape,
                        generator=gen,
                        device=self.block.param.device,
                    ).to(self.block.param.dtype)
                    * 2.0
                    - 1.0
                )
                hz = block_hvp(
                    loss_fn,
                    model,
                    batches,
                    self.block.param,
                    z,
                    reduction=self.reduction,
                )
                estimates.append((z * hz).detach())
            stack = torch.stack(estimates, dim=0)
            self._diag = stack.mean(dim=0)
            if self.hutchinson_probes > 1:
                per_elem_se = stack.std(dim=0, unbiased=True) / math.sqrt(self.hutchinson_probes)
                self.hutchinson_se = float(per_elem_se.mean().item())
            else:
                self.hutchinson_se = float("nan")
            self.metadata["mode"] = "hutchinson"
            self.metadata["hutchinson_probes"] = self.hutchinson_probes
            self.metadata["hutchinson_se"] = self.hutchinson_se
        return self

    def mvp(self, v: torch.Tensor) -> torch.Tensor:
        assert self._diag is not None
        return self._diag.to(v.device, v.dtype) * v.reshape(self.block.shape) if v.shape != self._diag.shape else self._diag.to(v.device, v.dtype) * v

    def inv_mvp(self, v: torch.Tensor, damping: float = 0.0) -> torch.Tensor:
        assert self._diag is not None
        d = self._diag.to(v.device, v.dtype) + damping
        if v.shape == d.shape:
            return v / d
        return (v.reshape(d.shape) / d).reshape(v.shape)

    def diag(self) -> torch.Tensor:
        assert self._diag is not None
        return self._diag
