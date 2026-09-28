# collectors/gradient_collector.py

import logging
from typing import Dict

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class GradientCollector:
    """
    Accumulates |grad * weight| importance scores via backward passes.
    Used by: LLM-Pruner.
    """

    def __init__(self, model: nn.Module):
        self.model      = model
        self.importance : Dict[str, torch.Tensor] = {}

    def accumulate(self) -> None:
        """
        Call AFTER loss.backward().
        Accumulates |grad * weight| for every nn.Linear layer.
        """
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                if module.weight.grad is not None:
                    imp = (module.weight.grad * module.weight.data).abs().detach().cpu()
                    if name in self.importance:
                        self.importance[name] += imp
                    else:
                        self.importance[name] = imp.clone()

    def get_importance(self) -> Dict[str, torch.Tensor]:
        return self.importance

    def zero_grads(self) -> None:
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.zero_()