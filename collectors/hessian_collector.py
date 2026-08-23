# collectors/hessian_collector.py

"""Collect Hessian matrices (X^T X) for Linear layers during calibration.

This mirrors the SparseGPT Hessian accumulator: a running average of
H = X^T X is maintained across calibration batches using the formula

    H *= nsamples / (nsamples + n)
    nsamples += n
    H += sqrt(2 / nsamples) * X^T X

where X is the flattened input activation of shape
[num_samples * seq_len, in_features].
"""

import logging
import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class HessianCollector:
    """Accumulate Hessian matrices H = X^T X for target nn.Linear modules.

    A forward hook is registered on every target layer.  For each batch the
    input tensor is flattened to [num_tokens, in_features] and the running
    average Hessian is updated following the SparseGPT formulation.

    The result is a dict mapping layer_name -> H of shape
    [in_features, in_features].
    """

    def __init__(
        self,
        model: nn.Module,
        target_layers: List[Tuple[str, nn.Module]],
    ):
        self.model = model
        self.target_layers = target_layers
        self._hooks: List[object] = []

        self._hessian: Dict[str, torch.Tensor] = {}
        self._nsamples: Dict[str, int] = {}

        for name, module in target_layers:
            in_features = module.weight.shape[1]
            device = module.weight.device
            self._hessian[name] = torch.zeros(
                (in_features, in_features), dtype=torch.float32, device=device
            )
            self._nsamples[name] = 0

        self._register_hooks()

    # ------------------------------------------------------------------ #
    #  Hook management                                                    #
    # ------------------------------------------------------------------ #
    def _register_hooks(self) -> None:
        for name, module in self.target_layers:
            hook = module.register_forward_hook(self._make_hook(name))
            self._hooks.append(hook)
        logger.debug(
            f"HessianCollector: registered {len(self._hooks)} forward hooks"
        )

    def _make_hook(self, name: str):
        def hook_fn(module: nn.Module, inp: tuple, out: torch.Tensor) -> None:
            self.add_batch(inp[0], out, name=name)

        return hook_fn

    def remove_hooks(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        logger.debug("HessianCollector: hooks removed")

    # ------------------------------------------------------------------ #
    #  Accumulation                                                       #
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Zero all Hessian accumulators and sample counters."""
        for name, module in self.target_layers:
            in_features = module.weight.shape[1]
            device = module.weight.device
            self._hessian[name] = torch.zeros(
                (in_features, in_features), dtype=torch.float32, device=device
            )
            self._nsamples[name] = 0
        logger.debug("HessianCollector: reset")

    @torch.no_grad()
    def add_batch(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        name: str | None = None,
    ) -> None:
        """Accumulate H = X^T X for one batch.

        Parameters
        ----------
        inp : Tensor
            Input activation to the Linear layer.  May be [tokens, feat],
            [batch, seq, feat] or [seq, feat].
        out : Tensor
            Output activation (unused, kept for API symmetry with the
            reference SparseGPT.add_batch).
        name : str, optional
            Layer name.  When None the batch is added to every tracked
            layer (used by the hook-free path).
        """
        if name is not None:
            self._accumulate_one(name, inp)
        else:
            for layer_name in self._hessian:
                self._accumulate_one(layer_name, inp)

    def _accumulate_one(self, name: str, inp: torch.Tensor) -> None:
        if name not in self._hessian:
            return

        device = self._hessian[name].device
        inp = inp.detach().to(device=device, dtype=torch.float32)

        if inp.dim() == 1:
            inp = inp.unsqueeze(0)
        if inp.dim() == 2:
            inp = inp.unsqueeze(0)

        tmp = inp.shape[0]
        if inp.dim() == 3:
            inp = inp.reshape(-1, inp.shape[-1])

        inp = inp.t()  # [in_features, num_tokens]

        H = self._hessian[name]
        H *= self._nsamples[name] / (self._nsamples[name] + tmp)
        self._nsamples[name] += tmp

        inp = math.sqrt(2 / self._nsamples[name]) * inp
        H += inp.matmul(inp.t())

    # ------------------------------------------------------------------ #
    #  Accessors                                                          #
    # ------------------------------------------------------------------ #
    def get_hessian(self, layer_name: str | None = None) -> torch.Tensor | Dict[str, torch.Tensor]:
        """Return the Hessian for a single layer or a dict of all Hessians.

        Parameters
        ----------
        layer_name : str, optional
            If provided, returns the Hessian tensor for that layer.
            If None, returns a dict mapping layer_name -> H.
        """
        if layer_name is not None:
            if layer_name not in self._hessian:
                raise KeyError(
                    f"No Hessian found for layer '{layer_name}'. "
                    f"Available: {list(self._hessian.keys())}"
                )
            return self._hessian[layer_name].clone()

        return {
            name: tensor.clone() for name, tensor in self._hessian.items()
        }

    def free(self) -> None:
        """Release accumulated Hessian tensors and remove hooks."""
        self.remove_hooks()
        self._hessian.clear()
        self._nsamples.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.debug("HessianCollector: freed")
