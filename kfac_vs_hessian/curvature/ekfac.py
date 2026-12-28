"""
EKFAC (Eigenvalue-corrected KFAC, George et al. NeurIPS 2018) — reference method.

Uses the KFAC eigenbasis (Q_G kron Q_A) and replaces the Kronecker eigenvalues
(lam_G kron lam_A) with the second moments of per-sequence gradients projected
onto that eigenbasis:
    s*_{ij} = (1 / N) sum_{n=1}^N ( (Q_G^T g_n Q_A)_{ij} )^2
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional

import torch
import torch.nn as nn

from .base import (
    BlockSpec,
    CurvatureEstimator,
    LossFn,
    infer_loss_token_count,
    per_sequence_weight,
    unflatten_vec,
)
from .diag_fisher import default_sampled_label_loss, iter_single_sequences
from .kfac import KFACEstimator


class EKFACEstimator(CurvatureEstimator):
    name = "ekfac"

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

        self.Q_A: Optional[torch.Tensor] = None
        self.Q_G: Optional[torch.Tensor] = None
        self.S_star: Optional[torch.Tensor] = None  # shape (d_out, d_in)
        self.kfac_base: Optional[KFACEstimator] = None

    def fit(
        self,
        model: nn.Module,
        batches: List[Any],
        loss_fn: Optional[LossFn] = None,
        sampled_loss_fn: Optional[Callable[[nn.Module, Any, Optional[torch.Generator]], torch.Tensor]] = None,
        kfac_estimator: Optional[KFACEstimator] = None,
        **kwargs: Any,
    ) -> "EKFACEstimator":
        if kfac_estimator is None:
            kfac_estimator = KFACEstimator(
                block=self.block,
                reduction=self.reduction,
                token_convention=self.token_convention,
                use_sampled_labels=self.use_sampled_labels,
                shift_logits=self.shift_logits,
                seed=self.seed,
            ).fit(model, batches, loss_fn=loss_fn, sampled_loss_fn=sampled_loss_fn)

        self.kfac_base = kfac_estimator
        Q_A, _, Q_G, _ = kfac_estimator.eigendecomposition()
        self.Q_A = Q_A
        self.Q_G = Q_G

        gen = torch.Generator(device=self.block.param.device)
        gen.manual_seed(self.seed + 7)

        # Same batch weighting as every other estimator (base.py): weight M_n^2 / M_b per
        # sequence, uniform over batches. Matches the KFAC eigenbasis' own weighting.
        s_acc = torch.zeros(self.block.shape, dtype=Q_A.dtype, device=Q_A.device)
        n_seqs = 0
        n_batches = 0
        for batch in batches:
            m_b = infer_loss_token_count(batch)
            n_batches += 1
            for seq_batch in iter_single_sequences(batch):
                wgt = per_sequence_weight(seq_batch, m_b) if self.reduction == "mean" else 1.0
                if self.use_sampled_labels:
                    if sampled_loss_fn is not None:
                        loss = sampled_loss_fn(model, seq_batch, gen)
                    else:
                        loss = default_sampled_label_loss(
                            model, seq_batch, generator=gen, shift_logits=self.shift_logits
                        )
                else:
                    assert loss_fn is not None
                    loss = loss_fn(model, seq_batch)
                g = torch.autograd.grad(loss, self.block.param, retain_graph=False)[0].detach()
                g_proj = Q_G.t() @ g.to(Q_G.dtype) @ Q_A
                s_acc += wgt * (g_proj * g_proj)
                n_seqs += 1

        if self.reduction == "mean" and n_batches > 0:
            s_acc = s_acc / float(n_batches)
        self.metadata["batch_weighting"] = "uniform_per_batch_hessian_scale"
        self.S_star = s_acc.detach()
        self.metadata["n_sequences"] = n_seqs
        self.metadata["labels"] = "sampled_from_model" if self.use_sampled_labels else "empirical"
        return self

    def mvp(self, v: torch.Tensor) -> torch.Tensor:
        assert self.Q_A is not None and self.Q_G is not None and self.S_star is not None
        V = unflatten_vec(v, self.block.shape).to(self.Q_A.device, self.Q_A.dtype)
        V_rot = self.Q_G.t() @ V @ self.Q_A
        out = self.Q_G @ (self.S_star * V_rot) @ self.Q_A.t()
        return out.reshape(v.shape).to(v.dtype)

    def inv_mvp(self, v: torch.Tensor, damping: float = 0.0) -> torch.Tensor:
        assert self.Q_A is not None and self.Q_G is not None and self.S_star is not None
        V = unflatten_vec(v, self.block.shape).to(self.Q_A.device, self.Q_A.dtype)
        V_rot = self.Q_G.t() @ V @ self.Q_A
        denom = self.S_star + max(float(damping), 1e-12)
        out = self.Q_G @ (V_rot / denom) @ self.Q_A.t()
        return out.reshape(v.shape).to(v.dtype)

    def inv_diag(self, damping: float = 0.0) -> torch.Tensor:
        assert self.Q_A is not None and self.Q_G is not None and self.S_star is not None
        inv_s = 1.0 / (self.S_star + max(float(damping), 1e-12))
        return (self.Q_G * self.Q_G) @ inv_s @ (self.Q_A * self.Q_A).t()

    def diag(self) -> torch.Tensor:
        assert self.Q_A is not None and self.Q_G is not None and self.S_star is not None
        return (self.Q_G * self.Q_G) @ self.S_star @ (self.Q_A * self.Q_A).t()
