"""
Diagonal Fisher: mean of squared per-sequence gradients, labels sampled from the model.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BlockSpec, CurvatureEstimator, LossFn, infer_loss_token_count, per_sequence_weight


def iter_single_sequences(batch: Any) -> Iterable[Any]:
    """Yield single-sequence sub-batches from a tensor or dict batch."""
    if isinstance(batch, dict):
        # Find batch dimension from the first tensor value
        b_size = None
        for val in batch.values():
            if isinstance(val, torch.Tensor) and val.dim() >= 1:
                b_size = val.shape[0]
                break
        if b_size is None or b_size <= 1:
            yield batch
            return
        for idx in range(b_size):
            sub = {}
            for k, val in batch.items():
                if isinstance(val, torch.Tensor) and val.dim() >= 1 and val.shape[0] == b_size:
                    sub[k] = val[idx : idx + 1]
                else:
                    sub[k] = val
            yield sub
    elif isinstance(batch, torch.Tensor):
        if batch.dim() <= 1 or batch.shape[0] <= 1:
            yield batch
            return
        for idx in range(batch.shape[0]):
            yield batch[idx : idx + 1]
    elif isinstance(batch, (tuple, list)) and len(batch) > 0 and isinstance(batch[0], torch.Tensor):
        b_size = batch[0].shape[0]
        if b_size <= 1:
            yield batch
            return
        for idx in range(b_size):
            yield tuple(
                el[idx : idx + 1] if isinstance(el, torch.Tensor) and el.dim() >= 1 and el.shape[0] == b_size else el
                for el in batch
            )
    else:
        yield batch


def default_sampled_label_loss(
    model: nn.Module,
    batch: Any,
    generator: Optional[torch.Generator] = None,
    shift_logits: bool = False,
) -> torch.Tensor:
    """
    Compute cross-entropy loss with labels sampled from the model's predictive distribution:
        y_hat ~ Categorical(softmax(logits.detach()))
    Supports dict batches with keys: input_ids (or noisy_ids), mask (optional).
    """
    if isinstance(batch, dict):
        inp = batch.get("noisy_ids", batch.get("input_ids"))
        mask = batch.get("mask", None)
    elif isinstance(batch, (tuple, list)):
        inp = batch[0]
        mask = batch[2] if len(batch) > 2 else None
    else:
        inp = batch
        mask = None

    out = model(inp)
    logits = out.logits if hasattr(out, "logits") else out
    if shift_logits:
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

    logits = logits.float()  # float32 loss; bf16 logits quantise the loss value
    if logits.dim() == 2:
        probs = F.softmax(logits.detach(), dim=-1)
        sampled = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        return F.cross_entropy(logits, sampled, reduction="mean")

    B, L, V = logits.shape
    logits_flat = logits.reshape(B * L, V)
    probs = F.softmax(logits_flat.detach(), dim=-1)
    sampled = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    if mask is not None and mask.sum() > 0:
        mask_flat = mask.reshape(B * L)
        return F.cross_entropy(logits_flat[mask_flat], sampled[mask_flat], reduction="mean")
    return F.cross_entropy(logits_flat, sampled, reduction="mean")


class DiagFisherEstimator(CurvatureEstimator):
    name = "diag_fisher"

    def __init__(
        self,
        block: BlockSpec,
        reduction: str = "mean",
        seed: int = 42,
        mc_samples: int = 1,
        shift_logits: bool = False,
    ) -> None:
        super().__init__(block, reduction=reduction)
        self.seed = seed
        self.mc_samples = mc_samples
        self.shift_logits = shift_logits
        self._diag: Optional[torch.Tensor] = None
        self.metadata["labels"] = "sampled_from_model"
        self.metadata["mc_samples"] = mc_samples

    def fit(
        self,
        model: nn.Module,
        batches: List[Any],
        loss_fn: Optional[LossFn] = None,
        sampled_loss_fn: Optional[Callable[[nn.Module, Any, Optional[torch.Generator]], torch.Tensor]] = None,
        **kwargs: Any,
    ) -> "DiagFisherEstimator":
        gen = torch.Generator(device=self.block.param.device)
        gen.manual_seed(self.seed)

        def _loss_call(m: nn.Module, seq_batch: Any) -> torch.Tensor:
            if sampled_loss_fn is not None:
                return sampled_loss_fn(m, seq_batch, gen)
            return default_sampled_label_loss(m, seq_batch, generator=gen, shift_logits=self.shift_logits)

        # Batch weighting (base.py): sequence n of batch b gets weight M_n^2 / M_b, batches are
        # averaged uniformly, so the estimate targets the same Hessian scale as the reference.
        acc = torch.zeros_like(self.block.param)
        n_seqs = 0
        n_batches = 0
        for batch in batches:
            m_b = infer_loss_token_count(batch)
            for seq_batch in iter_single_sequences(batch):
                wgt = per_sequence_weight(seq_batch, m_b) if self.reduction == "mean" else 1.0
                for _ in range(self.mc_samples):
                    loss = _loss_call(model, seq_batch)
                    g = torch.autograd.grad(loss, self.block.param, retain_graph=False)[0].detach()
                    acc += wgt * (g * g)
                n_seqs += 1
            n_batches += 1

        denom = max(n_batches * self.mc_samples, 1) if self.reduction == "mean" else max(self.mc_samples, 1)
        self._diag = (acc / denom).detach()
        self.metadata["n_sequences"] = n_seqs
        self.metadata["n_batches"] = n_batches
        self.metadata["batch_weighting"] = "uniform_per_batch_hessian_scale"
        return self

    def mvp(self, v: torch.Tensor) -> torch.Tensor:
        assert self._diag is not None
        d = self._diag.to(v.device, v.dtype)
        if v.shape == d.shape:
            return d * v
        return (d * v.reshape(d.shape)).reshape(v.shape)

    def inv_mvp(self, v: torch.Tensor, damping: float = 0.0) -> torch.Tensor:
        assert self._diag is not None
        d = self._diag.to(v.device, v.dtype) + damping
        if v.shape == d.shape:
            return v / d
        return (v.reshape(d.shape) / d).reshape(v.shape)

    def diag(self) -> torch.Tensor:
        assert self._diag is not None
        return self._diag
