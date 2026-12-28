"""
Common interface and shared utilities for block curvature estimators.

Every curvature method exposes the same interface on a target parameter block
(e.g., an nn.Linear weight matrix W of shape (d_out, d_in)):
  - fit(...)
  - mvp(v)
  - inv_mvp(v, damping=...)
  - diag()
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn


LossFn = Callable[[nn.Module, Any], torch.Tensor]
SampledLossFn = Callable[[nn.Module, Any, torch.Generator | None], torch.Tensor]


@dataclass
class BlockSpec:
    """Identifies a parameter block (typically a single nn.Linear weight)."""

    name: str
    module: nn.Module
    param: nn.Parameter
    shape: Tuple[int, ...]

    @property
    def numel(self) -> int:
        return int(self.param.numel())


def get_target_blocks(
    model: nn.Module,
    in_scope: Optional[List[str]] = None,
    exclude_patterns: Optional[List[str]] = None,
    include_bias: bool = False,
) -> List[BlockSpec]:
    """Return Linear parameter blocks matching scope and exclusion patterns."""
    exclude_patterns = exclude_patterns or []
    blocks: List[BlockSpec] = []
    matched_scope: set = set()
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(pat in name for pat in exclude_patterns):
            continue
        if in_scope and not any(pat in name for pat in in_scope):
            continue
        matched_scope.update(p for p in (in_scope or []) if p in name)
        blocks.append(
            BlockSpec(
                name=name,
                module=module,
                param=module.weight,
                shape=tuple(module.weight.shape),
            )
        )
        if include_bias and module.bias is not None:
            blocks.append(
                BlockSpec(
                    name=f"{name}.bias",
                    module=module,
                    param=module.bias,
                    shape=tuple(module.bias.shape),
                )
            )
    unmatched = [p for p in (in_scope or []) if p not in matched_scope]
    if unmatched:
        # A silently dropped pattern changes what is being compared; fail loudly instead.
        raise ValueError(f"in_scope patterns matched no Linear layer: {unmatched}")
    return blocks


def infer_loss_token_count(batch: Any) -> int:
    """How many tokens/examples a mean-reduced loss on `batch` divides by (masked tokens if a
    'mask' is present; else B*L for integer (B, L) ids; else B for float (B, D) inputs)."""
    def _tensor_count(t: torch.Tensor) -> int:
        if t.dim() >= 3:
            return int(t.shape[0] * t.shape[1])
        if t.dim() == 2:
            return int(t.numel()) if not t.is_floating_point() else int(t.shape[0])
        return int(t.shape[0]) if t.dim() == 1 else 1

    if isinstance(batch, dict):
        mask = batch.get("mask", None)
        if isinstance(mask, torch.Tensor) and mask.numel() > 0:
            s = int(mask.sum().item())
            if s > 0:
                return s
        inp = batch.get("noisy_ids", batch.get("input_ids", None))
        if isinstance(inp, torch.Tensor):
            return _tensor_count(inp)
    elif isinstance(batch, (tuple, list)) and len(batch) > 0:
        if len(batch) > 2 and isinstance(batch[2], torch.Tensor) and batch[2].sum().item() > 0:
            return int(batch[2].sum().item())
        inp = batch[0]
        if isinstance(inp, torch.Tensor):
            return _tensor_count(inp)
    elif isinstance(batch, torch.Tensor):
        return _tensor_count(batch)
    return 1


# ---------------------------------------------------------------------------
# Batch weighting convention shared by EVERY Fisher-type estimator
# ---------------------------------------------------------------------------
# The reference (exact block Hessian, evaluation loss) is the plain average over batches of
# the Hessian of a loss that is the MEAN over the batch's M_b masked tokens:
#     H = (1/B) sum_b H_b,   H_b = (1/M_b) sum_{i in b} hess(l_i)  ~  (1/M_b) sum_i F_i.
# With labels sampled from the model, per-token gradients are uncorrelated, so
#   - for the batch-mean loss gradient g_b:   sum_i F_i = M_b^2 E[g_b g_b^T]  ->  H_b ~ M_b g_b g_b^T
#   - for a per-sequence mean loss gradient g_n (M_n masked tokens):  sum_{i in n} F_i = M_n^2 E[g_n g_n^T]
#                                              ->  H_b ~ sum_{n in b} (M_n^2 / M_b) g_n g_n^T
# Every estimator uses these weights and then averages batches uniformly, so all of them
# target the same timestep mixture as the reference (no hidden reweighting by mask ratio).

def per_sequence_weight(seq_batch: Any, batch_tokens: int) -> float:
    """Weight M_n^2 / M_b of one sequence's squared mean-loss gradient (see convention above)."""
    m_n = float(infer_loss_token_count(seq_batch))
    return m_n * m_n / float(max(batch_tokens, 1))


def flatten_vec(v: torch.Tensor, param_shape: Tuple[int, ...]) -> torch.Tensor:
    """Convert vector v (1D or param_shape) to 1D contiguous row-major vector."""
    if v.shape == param_shape:
        return v.reshape(-1)
    if v.dim() == 1 and v.numel() == int(torch.tensor(param_shape).prod().item()):
        return v
    raise ValueError(f"Expected shape {param_shape} or flat ({int(torch.tensor(param_shape).prod().item())},), got {tuple(v.shape)}")


def unflatten_vec(v: torch.Tensor, param_shape: Tuple[int, ...]) -> torch.Tensor:
    """Convert 1D vector back to param_shape."""
    if v.shape == param_shape:
        return v
    return v.reshape(param_shape)


def compute_damping_value(
    diag_vals: torch.Tensor,
    alpha: float,
    min_eig: Optional[float] = None,
    safety_eps: float = 1e-8,
) -> Tuple[float, Dict[str, Any]]:
    """
    Fairness rule:
        lambda = alpha * mean(|diag|)
    If the matrix being inverted can be indefinite (exact Hessian; min_eig is the smallest
    eigenvalue OF THAT SAME MATRIX) and min_eig < 0, the grid is shifted instead:
        lambda = -min_eig + alpha * mean(|diag|)
    so H + lambda I has smallest eigenvalue alpha * mean(|diag|) > 0 for every alpha.
    (A hard floor max(alpha*mean|diag|, -min_eig + eps) collapsed every alpha to the same
    near-singular lambda whenever -min_eig exceeded the grid.)
    """
    mean_abs_diag = float(diag_vals.abs().mean().item())
    lam = float(alpha) * mean_abs_diag
    floor_triggered = False
    floor_val = 0.0
    if min_eig is not None and min_eig < 0.0:
        floor_val = -float(min_eig)
        lam = floor_val + max(lam, safety_eps * max(1.0, abs(float(min_eig))))
        floor_triggered = True
    if lam <= 0.0:
        lam = safety_eps
    info = {
        "alpha": float(alpha),
        "mean_abs_diag": mean_abs_diag,
        "min_eig": min_eig,
        "floor_triggered": floor_triggered,
        "floor_value": floor_val,
        "lambda": lam,
    }
    return lam, info


def block_hvp(
    loss_fn: LossFn,
    model: nn.Module,
    batches: Iterable[Any],
    param: nn.Parameter,
    v: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Exact Hessian-vector product H_block @ v using double backward (Pearlmutter trick).
    Returns tensor of same shape as `param`.
    """
    v_mat = unflatten_vec(v, tuple(param.shape)).to(device=param.device, dtype=param.dtype)
    acc: Optional[torch.Tensor] = None
    count = 0
    for batch in batches:
        loss = loss_fn(model, batch)
        grad = torch.autograd.grad(loss, param, create_graph=True)[0]
        grad_dot_v = (grad * v_mat).sum()
        hv = torch.autograd.grad(grad_dot_v, param, retain_graph=False)[0].detach()
        if acc is None:
            acc = hv.clone()
        else:
            acc = acc + hv
        count += 1
    if acc is None:
        return torch.zeros_like(param)
    if reduction == "mean" and count > 0:
        acc = acc / count
    return acc


def block_grad(
    loss_fn: LossFn,
    model: nn.Module,
    batches: Iterable[Any],
    param: nn.Parameter,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute average gradient dL/d(param) over batches."""
    acc: Optional[torch.Tensor] = None
    count = 0
    for batch in batches:
        loss = loss_fn(model, batch)
        grad = torch.autograd.grad(loss, param, retain_graph=False)[0].detach()
        if acc is None:
            acc = grad.clone()
        else:
            acc = acc + grad
        count += 1
    if acc is None:
        return torch.zeros_like(param)
    if reduction == "mean" and count > 0:
        acc = acc / count
    return acc


def explicit_block_hessian(
    loss_fn: LossFn,
    model: nn.Module,
    batches: Iterable[Any],
    param: nn.Parameter,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Compute the exact dense (P x P) block Hessian by differentiating each gradient element.
    Only feasible for small blocks (<= ~5,000 parameters).
    """
    p_numel = param.numel()
    H = torch.zeros((p_numel, p_numel), dtype=param.dtype, device=param.device)
    batches_list = list(batches)
    if not batches_list:
        return H
    for batch in batches_list:
        loss = loss_fn(model, batch)
        grad = torch.autograd.grad(loss, param, create_graph=True)[0].reshape(-1)
        for i in range(p_numel):
            row_i = torch.autograd.grad(
                grad[i],
                param,
                retain_graph=(i + 1 < p_numel),
            )[0].detach().reshape(-1)
            H[i] += row_i
    if reduction == "mean":
        H = H / len(batches_list)
    # Symmetrize minor floating-point asymmetry
    return 0.5 * (H + H.t())


class CurvatureEstimator(ABC):
    """
    Common interface required by SKILL.md for all curvature methods:
      - fit(...)
      - mvp(v)
      - inv_mvp(v, damping=...)
      - diag()
    """

    name: str = "base"

    def __init__(self, block: BlockSpec, reduction: str = "mean") -> None:
        self.block = block
        self.reduction = reduction
        self.metadata: Dict[str, Any] = {
            "method": self.name,
            "block": block.name,
            "shape": list(block.shape),
            "numel": block.numel,
            "reduction": reduction,
        }

    @abstractmethod
    def fit(
        self,
        model: nn.Module,
        batches: List[Any],
        loss_fn: LossFn,
        **kwargs: Any,
    ) -> "CurvatureEstimator":
        """Fit curvature representation for self.block on calibration batches."""

    @abstractmethod
    def mvp(self, v: torch.Tensor) -> torch.Tensor:
        """Return matrix-vector product H~ @ v with the same shape as v."""

    @abstractmethod
    def inv_mvp(
        self,
        v: torch.Tensor,
        damping: float = 0.0,
    ) -> torch.Tensor:
        """Return damped inverse product (H~ + damping * I)^{-1} @ v with same shape as v."""

    @abstractmethod
    def diag(self) -> torch.Tensor:
        """Return diagonal of H~ shaped as self.block.shape."""

    def dense(self) -> torch.Tensor:
        """Materialize dense (P x P) matrix by probing basis vectors (for small blocks)."""
        p = self.block.numel
        cols = []
        eye = torch.eye(p, dtype=self.block.param.dtype, device=self.block.param.device)
        for i in range(p):
            col = self.mvp(eye[i].reshape(self.block.shape)).reshape(-1)
            cols.append(col)
        return torch.stack(cols, dim=1)

    def resolve_damping(
        self,
        alpha: float,
        min_eig: Optional[float] = None,
    ) -> Tuple[float, Dict[str, Any]]:
        return compute_damping_value(self.diag(), alpha=alpha, min_eig=min_eig)
