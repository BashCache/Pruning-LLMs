import logging
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.base_pruner import BasePruner
from core.registry import registry
from config.base_config import PruningConfig

logger = logging.getLogger(__name__)


@registry.register("eigen_damage")
class EigenDamagePruner(BasePruner):

    def __init__(self, model: nn.Module, config: PruningConfig):
        super().__init__(model, config)
        self.kwargs = config.method_kwargs
        self.fisher_type: str = self.kwargs.get("fisher_type", "true")
        self.eps: float = self.kwargs.get("eps", 1e-10)
        self.normalize: bool = self.kwargs.get("normalize", True)
        self.prune_ratio_limit: float = self.kwargs.get("prune_ratio_limit", 0.75)
        self._hooks: List[Any] = []
        self._target_layers: List[Tuple[str, nn.Module]] = []
        self._inputs: Dict[str, torch.Tensor] = {}
        self._grad_outputs: Dict[str, torch.Tensor] = {}
        self._num_batches: int = 0

    def prepare(self) -> None:
        self.model.eval()
        self._target_layers = [
            (name, module)
            for name, module in self._get_prunable_layers()
            if isinstance(module, nn.Linear)
        ]
        for name, module in self._target_layers:
            module._eigen_damage_name = name
            pre_hook = module.register_forward_pre_hook(self._save_input)
            bk_hook = module.register_full_backward_hook(self._save_grad_output)
            self._hooks.append(pre_hook)
            self._hooks.append(bk_hook)
        logger.info(
            f"EigenDamage: registered hooks on {len(self._target_layers)} Linear layers"
        )

    def _save_input(self, module: nn.Module, input: Tuple[torch.Tensor, ...]) -> None:
        name = module._eigen_damage_name
        a = input[0].detach().float()
        if a.dim() > 2:
            a = a.reshape(-1, a.size(-1))
        self._inputs[name] = a

    def _save_grad_output(
        self,
        module: nn.Module,
        grad_input: Tuple[torch.Tensor, ...],
        grad_output: Tuple[torch.Tensor, ...],
    ) -> None:
        name = module._eigen_damage_name
        g = grad_output[0].detach().float()
        if g.dim() > 2:
            g = g.reshape(-1, g.size(-1))
        self._grad_outputs[name] = g

    @staticmethod
    def _compute_cov_a(a: torch.Tensor) -> torch.Tensor:
        batch_size = a.size(0)
        return a.t() @ (a / batch_size)

    @staticmethod
    def _compute_cov_g(g: torch.Tensor) -> torch.Tensor:
        batch_size = g.size(0)
        return g.t() @ (g / batch_size)

    def collect(self, calibration_loader) -> None:
        for p in self.model.parameters():
            p.requires_grad_(True)

        self.state["cov_a"] = {}
        self.state["cov_g"] = {}
        self._num_batches = 0

        for batch in calibration_loader:
            input_ids = batch["input_ids"].to(self.device)
            labels = batch.get("labels")
            if labels is not None:
                labels = labels.to(self.device)

            self.model.zero_grad(set_to_none=True)

            outputs = self.model(input_ids)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            if logits.dim() == 3:
                logits = logits.reshape(-1, logits.size(-1))

            if self.fisher_type == "empirical" and labels is not None:
                if labels.dim() == 2:
                    labels = labels.reshape(-1)
                target = labels[: logits.size(0)]
                loss = F.cross_entropy(logits, target)
            else:
                with torch.no_grad():
                    probs = F.softmax(logits.float(), dim=-1)
                    sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
                loss = F.cross_entropy(logits, sampled)

            loss.backward()

            self._num_batches += 1
            for name, module in self._target_layers:
                a = self._inputs.get(name)
                g = self._grad_outputs.get(name)
                if a is None or g is None:
                    continue

                cov_a_batch = self._compute_cov_a(a)
                cov_g_batch = self._compute_cov_g(g)

                if name not in self.state["cov_a"]:
                    self.state["cov_a"][name] = cov_a_batch.cpu()
                    self.state["cov_g"][name] = cov_g_batch.cpu()
                else:
                    self.state["cov_a"][name] += cov_a_batch.cpu()
                    self.state["cov_g"][name] += cov_g_batch.cpu()

            self._inputs.clear()
            self._grad_outputs.clear()
            self.model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

        if self._num_batches > 0:
            for name in self.state["cov_a"]:
                self.state["cov_a"][name] /= self._num_batches
                self.state["cov_g"][name] /= self._num_batches

        for p in self.model.parameters():
            p.requires_grad_(False)

        logger.info(
            f"EigenDamage: collected Fisher info over {self._num_batches} batches"
        )

    def compute_scores(self) -> Dict[str, Any]:
        scores: Dict[str, Any] = {}
        self.state["w_star"] = {}
        self.state["q_a"] = {}
        self.state["q_g"] = {}
        self.state["d_a"] = {}
        self.state["d_g"] = {}

        for name, module in self._target_layers:
            if name not in self.state["cov_a"]:
                continue

            cov_a = self.state["cov_a"][name].to(self.device)
            cov_g = self.state["cov_g"][name].to(self.device)

            d_a, Q_a = torch.linalg.eigh(cov_a)
            d_g, Q_g = torch.linalg.eigh(cov_g)

            d_a = torch.clamp(d_a, min=self.eps)
            d_g = torch.clamp(d_g, min=self.eps)

            w = module.weight.data.float().to(self.device)
            w_star = Q_g.t() @ w @ Q_a

            imp = w_star ** 2 * (d_g.unsqueeze(1) * d_a.unsqueeze(0))

            in_imp = imp.sum(dim=0)
            out_imp = imp.sum(dim=1)

            if self.normalize:
                in_sum = in_imp.sum().clamp(min=self.eps)
                out_sum = out_imp.sum().clamp(min=self.eps)
                in_imp = in_imp / in_sum
                out_imp = out_imp / out_sum

            scores[name] = {"input": in_imp.cpu(), "output": out_imp.cpu()}

            self.state["w_star"][name] = w_star.cpu()
            self.state["q_a"][name] = Q_a.cpu()
            self.state["q_g"][name] = Q_g.cpu()
            self.state["d_a"][name] = d_a.cpu()
            self.state["d_g"][name] = d_g.cpu()

            del cov_a, cov_g, d_a, Q_a, d_g, Q_g, w, w_star, imp
            torch.cuda.empty_cache()

        logger.info(f"EigenDamage: computed KFE unit importances for {len(scores)} layers")
        return scores

    def apply_pruning(self, scores: Dict[str, Any], strategy) -> None:
        target_sparsity = self.config.sparsity.target_sparsity

        all_importances: List[float] = []
        for name, imp_data in scores.items():
            all_importances.extend(imp_data["input"].tolist())
            all_importances.extend(imp_data["output"].tolist())

        if not all_importances:
            logger.warning("EigenDamage: no importances gathered, skipping pruning.")
            return

        all_importances.sort()
        threshold_idx = int(target_sparsity * len(all_importances))
        threshold_idx = min(threshold_idx, len(all_importances) - 1)
        threshold = all_importances[threshold_idx]

        logger.info(
            f"EigenDamage: global threshold={threshold:.6e} "
            f"(sparsity={target_sparsity:.2%}, n_units={len(all_importances)})"
        )

        for name, module in self._target_layers:
            if name not in scores:
                continue

            imp_data = scores[name]
            in_imp = imp_data["input"]
            out_imp = imp_data["output"]
            n_in = in_imp.size(0)
            n_out = out_imp.size(0)

            keep_cols = (in_imp > threshold).nonzero(as_tuple=True)[0]
            keep_rows = (out_imp > threshold).nonzero(as_tuple=True)[0]

            prune_col_frac = 1.0 - keep_cols.numel() / n_in
            prune_row_frac = 1.0 - keep_rows.numel() / n_out

            if prune_col_frac > self.prune_ratio_limit:
                k = max(1, int(n_in * (1.0 - self.prune_ratio_limit)))
                keep_cols = in_imp.topk(k).indices
                logger.debug(f"  {name}: capped col pruning to {self.prune_ratio_limit:.0%}")
            if prune_row_frac > self.prune_ratio_limit:
                k = max(1, int(n_out * (1.0 - self.prune_ratio_limit)))
                keep_rows = out_imp.topk(k).indices
                logger.debug(f"  {name}: capped row pruning to {self.prune_ratio_limit:.0%}")

            with torch.no_grad():
                w = module.weight.data
                row_mask = torch.zeros(n_out, dtype=w.dtype, device=w.device)
                row_mask[keep_rows.to(w.device)] = 1.0
                col_mask = torch.zeros(n_in, dtype=w.dtype, device=w.device)
                col_mask[keep_cols.to(w.device)] = 1.0

                w *= row_mask.unsqueeze(1)
                w *= col_mask.unsqueeze(0)

                if module.bias is not None and keep_rows.numel() < n_out:
                    bias_mask = torch.zeros(
                        n_out, dtype=module.bias.dtype, device=module.bias.device
                    )
                    bias_mask[keep_rows.to(module.bias.device)] = 1.0
                    module.bias.data *= bias_mask

            pruned_rows = n_out - keep_rows.numel()
            pruned_cols = n_in - keep_cols.numel()
            logger.info(
                f"  {name}: pruned {pruned_rows}/{n_out} rows, "
                f"{pruned_cols}/{n_in} cols"
            )

    def post_process(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

        for name, module in self._target_layers:
            if hasattr(module, "_eigen_damage_name"):
                delattr(module, "_eigen_damage_name")

        for key in ["cov_a", "cov_g", "w_star", "q_a", "q_g", "d_a", "d_g"]:
            self.state.pop(key, None)

        self._inputs.clear()
        self._grad_outputs.clear()
        torch.cuda.empty_cache()
        logger.info("EigenDamage: hooks removed, intermediate state cleared.")

    def cleanup(self) -> None:
        self.state.clear()
        self._inputs.clear()
        self._grad_outputs.clear()
        self._hooks.clear()
        self._target_layers = []
        torch.cuda.empty_cache()
        logger.debug("EigenDamage pruner state cleared.")
