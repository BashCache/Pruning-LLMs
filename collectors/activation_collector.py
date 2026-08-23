# collectors/activation_collector.py

"""Collect per-feature L2 norms of input activations to Linear layers.

This mirrors the WrappedGPT accumulator from the Wanda / Sink-Aware-Pruning
references: a running average of squared L2 norms of the flattened input
activations (scaler_row) is maintained across calibration batches.
"""

import logging
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class ActivationCollector:
    """Accumulate input-activation L2 norms for target nn.Linear modules.

    A forward hook is registered on every target layer.  For each batch the
    input tensor is flattened to [num_tokens, in_features] and a running
    average of the squared column norms is maintained:

        scaler_row *= nsamples / (nsamples + n)
        nsamples   += n
        scaler_row += ||X||_2^2 / nsamples

    The result is a dict mapping layer_name -> scaler_row of shape
    [in_features].
    """

    def __init__(
        self,
        model: nn.Module,
        target_layers: List[Tuple[str, nn.Module]],
    ):
        self.model = model
        self.target_layers = target_layers
        self._hooks: List[object] = []

        self._scaler_row: Dict[str, torch.Tensor] = {}
        self._nsamples: Dict[str, int] = {}

        for name, module in target_layers:
            in_features = module.weight.shape[1]
            device = module.weight.device
            self._scaler_row[name] = torch.zeros(
                (in_features,), dtype=torch.float32, device=device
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
            f"ActivationCollector: registered {len(self._hooks)} forward hooks"
        )

    def _make_hook(self, name: str):
        def hook_fn(module: nn.Module, inp: tuple, out: torch.Tensor) -> None:
            self.add_batch(inp[0], out, name=name)

        return hook_fn

    def remove_hooks(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        logger.debug("ActivationCollector: hooks removed")

    # ------------------------------------------------------------------ #
    #  Accumulation                                                       #
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Zero all accumulators and sample counters."""
        for name, module in self.target_layers:
            in_features = module.weight.shape[1]
            device = module.weight.device
            self._scaler_row[name] = torch.zeros(
                (in_features,), dtype=torch.float32, device=device
            )
            self._nsamples[name] = 0
        logger.debug("ActivationCollector: reset")

    @torch.no_grad()
    def add_batch(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        name: str | None = None,
    ) -> None:
        """Accumulate squared L2 norms for one batch.

        Parameters
        ----------
        inp : Tensor
            Input activation to the Linear layer.  May be [tokens, feat],
            [batch, seq, feat] or [seq, feat].
        out : Tensor
            Output activation (unused, kept for API symmetry with the
            reference WrappedGPT.add_batch).
        name : str, optional
            Layer name.  When None the batch is added to every tracked
            layer (used by the hook-free path).
        """
        if name is not None:
            self._accumulate_one(name, inp)
        else:
            for layer_name in self._scaler_row:
                self._accumulate_one(layer_name, inp)

    def _accumulate_one(self, name: str, inp: torch.Tensor) -> None:
        if name not in self._scaler_row:
            return

        device = self._scaler_row[name].device
        inp = inp.detach().to(device=device, dtype=torch.float32)

        if inp.dim() == 1:
            inp = inp.unsqueeze(0)
        if inp.dim() == 2:
            inp = inp.unsqueeze(0)

        tmp = inp.shape[0]
        if inp.dim() == 3:
            inp = inp.reshape(-1, inp.shape[-1])

        inp = inp.t()  # [in_features, num_tokens]

        scaler = self._scaler_row[name]
        scaler *= self._nsamples[name] / (self._nsamples[name] + tmp)
        self._nsamples[name] += tmp

        scaler += torch.norm(inp, p=2, dim=1) ** 2 / self._nsamples[name]

    # ------------------------------------------------------------------ #
    #  Accessors                                                          #
    # ------------------------------------------------------------------ #
    def get_scaler_row(self) -> Dict[str, torch.Tensor]:
        """Return a dict mapping layer_name -> scaler_row [in_features]."""
        return {name: tensor.clone() for name, tensor in self._scaler_row.items()}

    def free(self) -> None:
        """Release accumulated tensors and remove hooks."""
        self.remove_hooks()
        self._scaler_row.clear()
        self._nsamples.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.debug("ActivationCollector: freed")
