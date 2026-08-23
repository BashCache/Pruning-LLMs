import logging
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn

from core.base_pruner import BasePruner
from core.registry import registry
from strategies.base_strategy import BaseSparsityStrategy

logger = logging.getLogger(__name__)


@registry.register("wanda")
class WandaPruner(BasePruner):
    """Wanda pruning: prune by |W| * sqrt(input activation norm)."""

    def collect(self, calibration_loader) -> None:
        prunable: List[Tuple[str, nn.Module]] = self._get_prunable_layers()
        act_norms: Dict[str, torch.Tensor] = {}
        nsamples: Dict[str, int] = {}
        handles: List[Any] = []

        for name, module in prunable:
            columns = module.weight.shape[1]
            act_norms[name] = torch.zeros(columns, device=module.weight.device, dtype=torch.float32)
            nsamples[name] = 0

            def make_hook(layer_name: str, module_ref: nn.Module):
                def hook(_module: nn.Module, inp: Tuple[torch.Tensor, ...], _out: torch.Tensor):
                    x = inp[0].detach()
                    if len(x.shape) == 2:
                        x = x.unsqueeze(0)
                    tmp = x.shape[0]
                    if isinstance(module_ref, nn.Linear):
                        if len(x.shape) == 3:
                            x = x.reshape(-1, x.shape[-1])
                        x = x.t()
                    x = x.to(device=module_ref.weight.device, dtype=torch.float32)
                    act_norms[layer_name] *= nsamples[layer_name] / (nsamples[layer_name] + tmp)
                    nsamples[layer_name] += tmp
                    act_norms[layer_name] += torch.norm(x, p=2, dim=1) ** 2 / nsamples[layer_name]
                return hook

            handles.append(module.register_forward_hook(make_hook(name, module)))

        try:
            with torch.no_grad():
                for batch in calibration_loader:
                    input_ids = batch["input_ids"].to(self.device)
                    self.model(input_ids)
        finally:
            for h in handles:
                h.remove()

        self.state["act_norms"] = act_norms
        logger.info(f"Wanda collected activation norms for {len(act_norms)} layers.")

    def compute_scores(self) -> Dict[str, torch.Tensor]:
        act_norms: Dict[str, torch.Tensor] = self.state["act_norms"]
        scores: Dict[str, torch.Tensor] = {}
        for name, module in self._get_prunable_layers():
            if name not in act_norms:
                logger.warning(f"No activation norm for layer '{name}'. Skipping.")
                continue
            # Compute on CPU to avoid GPU OOM with large weight matrices
            W = module.weight.data
            if W.device.type == "meta":
                continue
            W_cpu = W.detach().cpu()
            norm = act_norms[name].detach().cpu().to(dtype=torch.float32)
            score = (torch.abs(W_cpu.float()) * torch.sqrt(norm.reshape(1, -1))).to(W_cpu.dtype)
            scores[name] = score
        return scores

    def apply_pruning(
        self,
        scores: Dict[str, torch.Tensor],
        strategy: BaseSparsityStrategy,
    ) -> None:
        super().apply_pruning(scores, strategy)
