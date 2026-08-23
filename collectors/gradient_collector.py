# collectors/gradient_collector.py

"""Collect Kronecker-factored Fisher (K-FAC) covariance matrices for Linear layers.

This mirrors the EigenDamage / K-FAC approach: the Fisher information matrix
is approximated as the Kronecker product of two smaller covariance matrices

    F ~= CovA (x) CovG

where CovA = a^T @ (a / batch_size) is the covariance of input activations
and CovG = g^T @ (g / batch_size) is the covariance of output gradients.

A forward pre-hook captures input activations (-> CovA) and a full backward
hook captures output gradients (-> CovG).  Both are accumulated with an
exponential moving average (stat_decay) following the K-FAC convention.
"""

import logging
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class GradientCollector:
    """Accumulate K-FAC covariance matrices (CovA, CovG) for nn.Linear modules.

    Parameters
    ----------
    model : nn.Module
        The model being pruned.
    target_layers : List[Tuple[str, nn.Module]]
        (name, module) pairs for every layer to track.
    fisher_type : str
        ``"empirical"`` uses the gradient w.r.t. the labels supplied at
        forward time; ``"true"`` samples from the model's own output
        distribution (via torch.autograd) before computing gradients.
    stat_decay : float
        EMA decay factor for the running covariance estimates.  A value of
        1.0 keeps a simple running average (no decay).
    """

    def __init__(
        self,
        model: nn.Module,
        target_layers: List[Tuple[str, nn.Module]],
        fisher_type: str = "empirical",
        stat_decay: float = 0.95,
    ):
        if fisher_type not in ("empirical", "true"):
            raise ValueError(
                f"fisher_type must be 'empirical' or 'true', got '{fisher_type}'"
            )

        self.model = model
        self.target_layers = target_layers
        self.fisher_type = fisher_type
        self.stat_decay = stat_decay

        self._hooks: List[object] = []

        self._cov_a: Dict[str, torch.Tensor] = {}
        self._cov_g: Dict[str, torch.Tensor] = {}

        self._inp_buffer: Dict[str, torch.Tensor] = {}
        self._out_buffer: Dict[str, torch.Tensor] = {}
        self._n_updates: Dict[str, int] = {}

        for name, module in target_layers:
            in_features = module.weight.shape[1]
            out_features = module.weight.shape[0]
            device = module.weight.device
            self._cov_a[name] = torch.zeros(
                (in_features, in_features), dtype=torch.float32, device=device
            )
            self._cov_g[name] = torch.zeros(
                (out_features, out_features), dtype=torch.float32, device=device
            )
            self._n_updates[name] = 0

        self._register_hooks()

    # ------------------------------------------------------------------ #
    #  Hook management                                                    #
    # ------------------------------------------------------------------ #
    def _register_hooks(self) -> None:
        for name, module in self.target_layers:
            pre_hook = module.register_forward_pre_hook(self._make_pre_hook(name))
            fwd_hook = module.register_forward_hook(self._make_fwd_hook(name))
            full_bwd_hook = module.register_full_backward_hook(
                self._make_bwd_hook(name)
            )
            self._hooks.extend([pre_hook, fwd_hook, full_bwd_hook])
        logger.debug(
            f"GradientCollector: registered {len(self._hooks)} hooks "
            f"({len(self.target_layers)} pre-forward + "
            f"{len(self.target_layers)} forward + {len(self.target_layers)} backward)"
        )

    def _make_pre_hook(self, name: str):
        def pre_hook_fn(module: nn.Module, inp: tuple) -> None:
            self._inp_buffer[name] = inp[0].detach()

        return pre_hook_fn

    def _make_fwd_hook(self, name: str):
        def fwd_hook_fn(module: nn.Module, inp: tuple, out: torch.Tensor) -> None:
            self._out_buffer[name] = out.detach()

        return fwd_hook_fn

    def _make_bwd_hook(self, name: str):
        def bwd_hook_fn(
            module: nn.Module,
            grad_input: tuple,
            grad_output: tuple,
        ) -> None:
            if grad_output is None or grad_output[0] is None:
                return
            inp = self._inp_buffer.get(name)
            if inp is None:
                return
            self._accumulate(inp, grad_output[0].detach(), name)

        return bwd_hook_fn

    def remove_hooks(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        logger.debug("GradientCollector: hooks removed")

    # ------------------------------------------------------------------ #
    #  Accumulation                                                       #
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Zero all covariance accumulators and clear buffers."""
        for name, module in self.target_layers:
            in_features = module.weight.shape[1]
            out_features = module.weight.shape[0]
            device = module.weight.device
            self._cov_a[name] = torch.zeros(
                (in_features, in_features), dtype=torch.float32, device=device
            )
            self._cov_g[name] = torch.zeros(
                (out_features, out_features), dtype=torch.float32, device=device
            )
        self._inp_buffer.clear()
        self._out_buffer.clear()
        for name in self._n_updates:
            self._n_updates[name] = 0
        logger.debug("GradientCollector: reset")

    def _accumulate(
        self,
        inp: torch.Tensor,
        grad_output: torch.Tensor,
        name: str,
    ) -> None:
        if name not in self._cov_a:
            return

        device = self._cov_a[name].device
        a = inp.to(device=device, dtype=torch.float32)
        g = grad_output.to(device=device, dtype=torch.float32)

        if a.dim() == 1:
            a = a.unsqueeze(0)
        if a.dim() == 3:
            a = a.reshape(-1, a.shape[-1])

        if g.dim() == 1:
            g = g.unsqueeze(0)
        if g.dim() == 3:
            g = g.reshape(-1, g.shape[-1])

        batch_size = a.shape[0]
        cov_a = a.t() @ (a / batch_size)
        cov_g = g.t() @ (g / batch_size)

        self._n_updates[name] += 1
        self._update_running_stat(self._cov_a[name], cov_a, name)
        self._update_running_stat(self._cov_g[name], cov_g, name)

    def _update_running_stat(
        self, m_stat: torch.Tensor, new_stat: torch.Tensor, name: str
    ) -> None:
        """EMA update following the K-FAC convention.

        When stat_decay == 1.0 this degenerates to a simple running average
        over all batches seen so far.
        """
        n = self._n_updates[name]
        if self.stat_decay >= 1.0:
            m_stat += (new_stat - m_stat) / n
        else:
            m_stat *= self.stat_decay
            m_stat += (1.0 - self.stat_decay) * new_stat

    def step(self) -> None:
        """Trigger backward pass for true Fisher estimation.

        For ``fisher_type="true"`` the caller should run a forward pass, then
        invoke ``step()`` which samples targets from the output distribution
        and back-propagates.  For ``fisher_type="empirical"`` the backward
        pass is driven externally (by the loss) and this method is a no-op.
        """
        if self.fisher_type != "true":
            return

        last_name, last_module = self.target_layers[-1]
        out = self._out_buffer.get(last_name)
        if out is None:
            logger.warning("GradientCollector.step: no output buffer; skipping")
            return

        probs = torch.softmax(out.reshape(-1, out.shape[-1]).float(), dim=-1)
        sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
        loss = torch.nn.functional.cross_entropy(
            out.reshape(-1, out.shape[-1]).float(), sampled
        )
        loss.backward()
        self._out_buffer.clear()

    # ------------------------------------------------------------------ #
    #  Accessors                                                          #
    # ------------------------------------------------------------------ #
    def get_cov_a(self) -> Dict[str, torch.Tensor]:
        """Return a dict mapping layer_name -> CovA [in_features, in_features]."""
        return {name: tensor.clone() for name, tensor in self._cov_a.items()}

    def get_cov_g(self) -> Dict[str, torch.Tensor]:
        """Return a dict mapping layer_name -> CovG [out_features, out_features]."""
        return {name: tensor.clone() for name, tensor in self._cov_g.items()}

    def get_fisher(self) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Return a dict mapping layer_name -> (CovA, CovG).

        The full Fisher is CovA (x) CovG; callers can compute the Kronecker
        product on demand to avoid materialising the full matrix.
        """
        return {
            name: (self._cov_a[name].clone(), self._cov_g[name].clone())
            for name in self._cov_a
        }

    def free(self) -> None:
        """Release accumulated tensors, clear buffers, and remove hooks."""
        self.remove_hooks()
        self._cov_a.clear()
        self._cov_g.clear()
        self._inp_buffer.clear()
        self._out_buffer.clear()
        self._n_updates.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.debug("GradientCollector: freed")
