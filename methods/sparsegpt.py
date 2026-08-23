import logging
import math
from typing import Dict, Any, List, Tuple, Optional

import torch
import torch.nn as nn

from config.base_config import SparsityType
from core.base_pruner import BasePruner
from core.registry import registry
from strategies.base_strategy import BaseSparsityStrategy

logger = logging.getLogger(__name__)


@registry.register("sparsegpt")
class SparseGPTPruner(BasePruner):
    """SparseGPT pruning with Hessian-based weight reconstruction.

    Memory-efficient implementation: stores input activations (not Hessians)
    and computes Hessian + pruning one layer at a time.
    """

    def collect(self, calibration_loader) -> None:
        """Collect input activations for each prunable layer via hooks."""
        prunable: List[Tuple[str, nn.Module]] = self._get_prunable_layers()
        # Store input activations per layer (much smaller than Hessians)
        inputs: Dict[str, List[torch.Tensor]] = {name: [] for name, _ in prunable}
        handles: List[Any] = []

        for name, module in prunable:
            def make_hook(layer_name: str):
                def hook(_module: nn.Module, inp: Tuple[torch.Tensor, ...], _out: torch.Tensor):
                    x = inp[0].detach()
                    if len(x.shape) == 2:
                        x = x.unsqueeze(0)
                    if isinstance(_module, nn.Linear):
                        if len(x.shape) == 3:
                            x = x.reshape(-1, x.shape[-1])
                        x = x.t()  # (in_features, n_tokens)
                    # Store on CPU to save GPU memory
                    inputs[layer_name].append(x.cpu().to(dtype=torch.float32))
                return hook

            handles.append(module.register_forward_hook(make_hook(name)))

        try:
            with torch.no_grad():
                for batch in calibration_loader:
                    input_ids = batch["input_ids"].to(self.device)
                    self.model(input_ids)
        finally:
            for h in handles:
                h.remove()

        # Concatenate inputs per layer
        self.state["inputs"] = {
            name: torch.cat(lst, dim=1) for name, lst in inputs.items() if lst
        }
        logger.info(f"SparseGPT collected inputs for {len(self.state['inputs'])} layers.")

    def compute_scores(self) -> Dict[str, torch.Tensor]:
        return {}

    def apply_pruning(
        self,
        scores: Optional[Dict[str, torch.Tensor]],
        strategy: BaseSparsityStrategy,
    ) -> None:
        inputs_dict: Dict[str, torch.Tensor] = self.state["inputs"]
        kwargs = self.config.method_kwargs
        percdamp: float = kwargs.get("percdamp", 0.01)
        blocksize: int = kwargs.get("blocksize", 128)

        sparsity_type = self.config.sparsity.sparsity_type
        is_semi = sparsity_type == SparsityType.SEMI_STRUCTURED
        prune_n = self.config.sparsity.n if is_semi else 0
        prune_m = self.config.sparsity.m if is_semi else 0

        for name, module in self._get_prunable_layers():
            if name not in inputs_dict:
                logger.warning(f"No inputs for layer '{name}'. Skipping.")
                continue
            sparsity = self._layer_sparsity(name)
            self._fasterprune(module, inputs_dict[name], sparsity, prune_n, prune_m, blocksize, percdamp)
            logger.debug(f"  {name}: SparseGPT pruned at sparsity={sparsity:.2%}")
            # Free inputs for this layer
            del inputs_dict[name]

    def _fasterprune(
        self,
        layer: nn.Module,
        X: torch.Tensor,
        sparsity: float,
        prune_n: int,
        prune_m: int,
        blocksize: int,
        percdamp: float,
    ) -> None:
        """SparseGPT reconstruction for a single layer.

        Args:
            layer: The Linear module to prune.
            X: Input activations, shape (in_features, n_tokens), on CPU.
        """
        dev = layer.weight.device
        if dev.type == "meta":
            logger.warning(f"  Skipping meta device layer {layer}")
            return

        # Compute Hessian on CPU: H = 2/n * X @ X^T
        orig_dtype = layer.weight.data.dtype
        W = layer.weight.data.detach().cpu().clone()
        if isinstance(layer, nn.Conv2d):
            W = W.flatten(1)
        W = W.float()

        rows, columns = W.shape
        X = X.float()
        nsamples = X.shape[1]
        H = (2.0 / nsamples) * X.matmul(X.t())  # (columns, columns)

        # Free X
        del X

        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        damp = percdamp * torch.mean(torch.diag(H))
        diag_idx = torch.arange(columns)
        H[diag_idx, diag_idx] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H

        mask = None

        for i1 in range(0, columns, blocksize):
            i2 = min(i1 + blocksize, columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            if prune_n == 0:
                if mask is not None:
                    mask1 = mask[:, i1:i2]
                else:
                    tmp = W1 ** 2 / (torch.diag(Hinv1).reshape(1, -1)) ** 2
                    thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
                    mask1 = tmp <= thresh
            else:
                mask1 = torch.zeros_like(W1) == 1

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if prune_n != 0 and i % prune_m == 0:
                    tmp = W1[:, i:(i + prune_m)] ** 2 / (torch.diag(Hinv1)[i:(i + prune_m)].reshape(1, -1)) ** 2
                    mask1.scatter_(1, i + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)

                q = w.clone()
                q[mask1[:, i]] = 0

                Q1[:, i] = q
                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            W[:, i1:i2] = Q1
            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

        layer.weight.data = W.reshape(layer.weight.shape).to(device=dev, dtype=orig_dtype)
