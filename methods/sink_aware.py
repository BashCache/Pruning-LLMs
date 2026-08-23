import logging
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from config.base_config import PruningConfig
from core.base_pruner import BasePruner
from core.registry import registry

if False:
    from strategies.base_strategy import BaseSparsityStrategy

logger = logging.getLogger(__name__)


def _forward_diffusion(
    input_ids: torch.Tensor,
    timestep: int,
    total_steps: int,
    mask_id: int,
    eps: float,
) -> torch.Tensor:
    t = float(timestep) / float(total_steps)
    p_mask = (1.0 - eps) * t + eps
    mask = torch.rand_like(input_ids.float()) < p_mask
    return torch.where(
        mask,
        torch.full_like(input_ids, mask_id),
        input_ids,
    )


def _compute_sink_mask(
    mass: torch.Tensor, std_factor: float, alpha: float
) -> torch.Tensor:
    mean = mass.mean(dim=1, keepdim=True)
    std = mass.std(dim=1, keepdim=True, unbiased=False)
    threshold = mean + std_factor * std
    return torch.sigmoid(alpha * (mass - threshold))


def _extract_input_ids(batch: Any) -> torch.Tensor:
    if isinstance(batch, dict):
        if "input_ids" in batch:
            return batch["input_ids"]
        for k in batch:
            if "input" in k.lower():
                return batch[k]
    if isinstance(batch, (list, tuple)) and len(batch) > 0:
        return batch[0]
    if isinstance(batch, torch.Tensor):
        return batch
    raise ValueError(f"Unable to extract input_ids from batch of type {type(batch)}")


def _get_decoder_layers(model: nn.Module) -> Tuple[str, nn.ModuleList]:
    if hasattr(model, "model") and hasattr(model.model, "transformer") and hasattr(
        model.model.transformer, "blocks"
    ):
        return "model.transformer.blocks", model.model.transformer.blocks
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return "model.layers", model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return "transformer.h", model.transformer.h
    if hasattr(model, "layers"):
        return "layers", model.layers
    raise ValueError("Could not locate decoder layers in model.")


def _find_linear_layers(
    module: nn.Module, prefix: str = ""
) -> Dict[str, nn.Linear]:
    res: Dict[str, nn.Linear] = {}
    for name, child in module.named_children():
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear):
            res[full] = child
        else:
            res.update(_find_linear_layers(child, full))
    return res


class _SinkMassHook:
    """Accumulates per-position attention mass across decoder layers.

    For LLaDA models that accept an ``attn_collector`` kwarg, the model itself
    feeds per-position attention magnitude into the collector. For standard
    HuggingFace models we fall back to hooking attention modules and using the
    norm of the attention output (or attention weights when exposed) as a proxy
    for attention mass concentrated at each position.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.mass: Optional[torch.Tensor] = None
        self.handles: List[Any] = []
        self._buffer: List[torch.Tensor] = []

    def reset(self, batch_size: int, seq_len: int) -> None:
        self.mass = torch.zeros(
            (batch_size, seq_len), device=self.device, dtype=torch.float32
        )
        self._buffer = []

    def add(self, layer_mass: torch.Tensor) -> None:
        m = layer_mass.detach().to(device=self.device, dtype=torch.float32)
        if self.mass is None:
            self.mass = m.clone()
        else:
            self.mass = self.mass + m

    def _hook_fn(self) -> Callable[..., None]:
        def fn(_module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: Any):
            if self.mass is None:
                return
            attn = None
            if isinstance(output, tuple) and len(output) > 0:
                attn = output[0]
            elif isinstance(output, torch.Tensor):
                attn = output
            if attn is None:
                return
            if attn.dim() == 3:
                a = attn
            elif attn.dim() == 4:
                a = attn.mean(dim=1) if attn.shape[1] > 1 else attn[:, 0]
            else:
                return
            try:
                mass = torch.norm(a.float(), dim=-1)
            except Exception:
                return
            bsz = mass.shape[0]
            seq = mass.shape[1]
            if self.mass.shape[0] != bsz or self.mass.shape[1] != seq:
                return
            self.mass = self.mass + mass.to(self.device)
        return fn

    def attach(self, model: nn.Module) -> None:
        attn_modules: List[nn.Module] = []
        for _name, mod in model.named_modules():
            cname = type(mod).__name__.lower()
            if "attention" in cname or "attn" in cname:
                attn_modules.append(mod)
        if not attn_modules:
            for _name, mod in model.named_modules():
                if isinstance(mod, nn.ModuleList) and len(mod) > 0:
                    if hasattr(mod[0], "self_attn") and isinstance(
                        mod[0].self_attn, nn.Module
                    ):
                        for blk in mod:
                            attn_modules.append(blk.self_attn)
                    elif hasattr(mod[0], "attn") and isinstance(
                        mod[0].attn, nn.Module
                    ):
                        for blk in mod:
                            attn_modules.append(blk.attn)
                    break
        seen = set()
        for mod in attn_modules:
            if id(mod) in seen:
                continue
            seen.add(id(mod))
            self.handles.append(mod.register_forward_hook(self._hook_fn()))

    def detach(self) -> None:
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles = []


class _SinkActivationStats:
    def __init__(self, in_features: int, device: torch.device) -> None:
        self.accum = torch.zeros(in_features, device=device, dtype=torch.float32)

    def update(
        self, inp: torch.Tensor, sink_mask: Optional[torch.Tensor], weight: float
    ) -> None:
        x = inp
        if x.dim() == 2 and sink_mask is not None:
            bsz, seq_len = sink_mask.shape
            if x.shape[0] == bsz * seq_len:
                x = x.view(bsz, seq_len, -1)
        if sink_mask is not None and x.dim() == 3:
            mask = (1.0 - sink_mask).unsqueeze(-1).to(dtype=x.dtype)
            x = x * mask
        flat = x.reshape(-1, x.shape[-1]).float()
        norm = torch.norm(flat, p=2, dim=0)
        self.accum += float(weight) * norm.to(self.accum.device)


class _SinkActivationCollector:
    def __init__(self, layers: Dict[str, nn.Linear]) -> None:
        self.stats: Dict[str, _SinkActivationStats] = {
            name: _SinkActivationStats(layer.weight.shape[1], layer.weight.device)
            for name, layer in layers.items()
        }
        self._sink_mask: Optional[torch.Tensor] = None
        self._weight: float = 1.0
        self._mask_cache: Dict[torch.device, torch.Tensor] = {}
        self.handles: List[Any] = []

    def set_context(self, sink_mask: torch.Tensor, weight: float) -> None:
        self._sink_mask = sink_mask
        self._weight = float(weight)
        self._mask_cache = {}

    def clear_context(self) -> None:
        self._sink_mask = None
        self._mask_cache = {}

    def _get_mask(self, device: torch.device) -> Optional[torch.Tensor]:
        if self._sink_mask is None:
            return None
        if device not in self._mask_cache:
            self._mask_cache[device] = self._sink_mask.to(device=device)
        return self._mask_cache[device]

    def attach(self, layers: Dict[str, nn.Linear]) -> None:
        for name, layer in layers.items():
            self.handles.append(layer.register_forward_hook(self._hook(name)))

    def detach(self) -> None:
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles = []

    def _hook(self, name: str) -> Callable[..., None]:
        def fn(_module: nn.Module, inputs: Tuple[torch.Tensor, ...], _output: Any):
            if self._sink_mask is None:
                return
            x = inputs[0]
            mask = self._get_mask(x.device)
            self.stats[name].update(x, mask, self._weight)
        return fn


class _SinkSparseGPT:
    """Minimal SparseGPT reconstruction engine using a sink-weighted Hessian."""

    def __init__(self, layer: nn.Linear) -> None:
        self.layer = layer
        self.dev = layer.weight.device
        W = layer.weight.data.clone()
        if isinstance(layer, nn.Conv2d):
            W = W.flatten(1)
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0

    def add_batch(self, inp: torch.Tensor) -> None:
        if inp.dim() == 2:
            inp = inp.unsqueeze(0)
        tmp_n = inp.shape[0]
        if inp.dim() == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t()
        self.H *= self.nsamples / (self.nsamples + tmp_n)
        self.nsamples += tmp_n
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())

    def fasterprune(
        self,
        sparsity: float,
        prune_n: int = 0,
        prune_m: int = 0,
        blocksize: int = 128,
        percdamp: float = 0.01,
    ) -> None:
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        W = W.float()

        H = self.H
        del self.H
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            if prune_n == 0:
                tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
                thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
                mask1 = tmp <= thresh
            else:
                mask1 = torch.zeros_like(W1) == 1

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if prune_n != 0 and i % prune_m == 0:
                    tmp = (
                        W1[:, i : i + prune_m] ** 2
                        / (torch.diag(Hinv1)[i : i + prune_m].reshape((1, -1))) ** 2
                    )
                    mask1.scatter_(
                        1,
                        i + torch.topk(tmp, prune_n, dim=1, largest=False)[1],
                        True,
                    )

                q = w.clone()
                q[mask1[:, i]] = 0

                Q1[:, i] = q
                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            W[:, i1:i2] = Q1
            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(
            self.layer.weight.data.dtype
        )
        torch.cuda.empty_cache()

    def free(self) -> None:
        self.H = None
        torch.cuda.empty_cache()


class _SinkAwareBase(BasePruner):
    """Shared sink-detection + config plumbing for both sink-aware pruners."""

    def __init__(self, model: nn.Module, config: PruningConfig) -> None:
        super().__init__(model, config)
        mk = config.method_kwargs or {}
        self.diffusion_steps: int = int(mk.get("diffusion_steps", 50))
        self.sample_interval: int = int(mk.get("sample_interval", 5))
        self.noise_eps: float = float(mk.get("noise_eps", 1e-3))
        self.sink_std: float = float(mk.get("sink_std", 2.0))
        self.sink_alpha: float = float(mk.get("sink_alpha", 5.0))
        self.mask_id: int = int(mk.get("mask_id", 5))
        self._sampled_steps: List[int] = list(
            range(self.sample_interval, self.diffusion_steps + 1, self.sample_interval)
        )
        if not self._sampled_steps:
            raise ValueError(
                "sample_interval and diffusion_steps must yield at least one step."
            )

    def _resolve_mask_id(self, tokenizer: Optional[Any]) -> int:
        if tokenizer is not None:
            try:
                mid = getattr(tokenizer, "mask_token_id", None)
                if mid is not None:
                    return int(mid)
            except Exception:
                pass
        mid = getattr(self.config, "mask_id", None)
        if mid is not None:
            return int(mid)
        mid = getattr(getattr(self.model, "config", None), "mask_token_id", None)
        if mid is not None:
            return int(mid)
        return self.mask_id

    def _get_layer_map(self) -> Dict[str, nn.Linear]:
        prefix, blocks = _get_decoder_layers(self.model)
        layer_map: Dict[str, nn.Linear] = {}
        for i, block in enumerate(blocks):
            subset = _find_linear_layers(block)
            for name, layer in subset.items():
                full = f"{prefix}.{i}.{name}"
                if self.config.layers_to_skip and any(
                    skip in full for skip in self.config.layers_to_skip
                ):
                    continue
                if self.config.layers_to_prune and not any(
                    tgt in full for tgt in self.config.layers_to_prune
                ):
                    continue
                layer_map[full] = layer
        return layer_map

    def _run_forward(
        self,
        input_ids: torch.Tensor,
        attn_collector: Optional[Callable[[torch.Tensor], None]] = None,
    ) -> None:
        kwargs: Dict[str, Any] = {}
        if attn_collector is not None:
            kwargs["attn_collector"] = attn_collector
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            kwargs["use_cache"] = False
        try:
            self.model(input_ids=input_ids, **kwargs)
        except TypeError:
            kwargs.pop("attn_collector", None)
            kwargs.pop("use_cache", None)
            self.model(input_ids, **kwargs)

    def _detect_sink_masks(
        self,
        calibration_loader,
        tokenizer: Optional[Any],
    ) -> List[Optional[torch.Tensor]]:
        mask_id = self._resolve_mask_id(tokenizer)
        sink_hook = _SinkMassHook(self.device)
        sink_hook.attach(self.model)

        sink_masks: List[Optional[torch.Tensor]] = []
        try:
            for batch in calibration_loader:
                input_ids = _extract_input_ids(batch)
                input_ids = input_ids.to(self.device)
                bsz = input_ids.shape[0]
                seq_len = input_ids.shape[1]
                aggregated = torch.zeros(
                    (bsz, seq_len), device=self.device, dtype=torch.float32
                )
                total_weight = 0.0
                for step in self._sampled_steps:
                    noisy = _forward_diffusion(
                        input_ids, step, self.diffusion_steps, mask_id, self.noise_eps
                    )
                    sink_hook.reset(bsz, seq_len)
                    self._run_forward(noisy, attn_collector=sink_hook.add)
                    if sink_hook.mass is None:
                        continue
                    sink_mask = _compute_sink_mask(
                        sink_hook.mass, self.sink_std, self.sink_alpha
                    )
                    aggregated = aggregated + sink_mask
                    total_weight += 1.0
                    del noisy, sink_mask
                    torch.cuda.empty_cache()
                if total_weight > 0:
                    aggregated = aggregated / total_weight
                for i in range(bsz):
                    sink_masks.append(aggregated[i : i + 1].clone())
                del input_ids, aggregated
                torch.cuda.empty_cache()
        finally:
            sink_hook.detach()
            torch.cuda.empty_cache()
        return sink_masks


@registry.register("sink_aware")
class SinkAwareWandaPruner(_SinkAwareBase):
    """Sink-aware Wanda pruner.

    Activation norms are accumulated weighted by ``(1 - sink_mask)`` so that
    attention-sink positions contribute less to the importance metric.
    """

    def prepare(self) -> None:
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        tokenizer = getattr(self.config, "tokenizer", None)
        self.mask_id = self._resolve_mask_id(tokenizer)
        logger.info(
            f"SinkAwareWandaPruner prepared (mask_id={self.mask_id}, "
            f"diffusion_steps={self.diffusion_steps}, "
            f"sample_interval={self.sample_interval})."
        )

    @torch.no_grad()
    def collect(self, calibration_loader) -> None:
        tokenizer = getattr(self.config, "tokenizer", None)
        layer_map = self._get_layer_map()
        if not layer_map:
            raise ValueError("No prunable Linear layers found in model.")

        sink_masks = self._detect_sink_masks(calibration_loader, tokenizer)

        collector = _SinkActivationCollector(layer_map)
        collector.attach(layer_map)

        sample_idx = 0
        try:
            for batch in calibration_loader:
                input_ids = _extract_input_ids(batch)
                input_ids = input_ids.to(self.device)
                bsz = input_ids.shape[0]
                for i in range(bsz):
                    if sample_idx >= len(sink_masks):
                        break
                    sm = sink_masks[sample_idx]
                    sample_idx += 1
                    if sm is None:
                        continue
                    single_ids = input_ids[i : i + 1]
                    for step in self._sampled_steps:
                        noisy = _forward_diffusion(
                            single_ids,
                            step,
                            self.diffusion_steps,
                            self.mask_id,
                            self.noise_eps,
                        )
                        collector.set_context(sm.to(self.device), 1.0)
                        self._run_forward(noisy)
                        collector.clear_context()
                        del noisy
                        torch.cuda.empty_cache()
                del input_ids
                torch.cuda.empty_cache()
        finally:
            collector.detach()
            torch.cuda.empty_cache()

        self.state["act_norms"] = {
            name: stats.accum for name, stats in collector.stats.items()
        }
        self.state["layer_map"] = layer_map
        logger.info(
            f"SinkAwareWandaPruner collected activations for "
            f"{len(self.state['act_norms'])} layers."
        )

    @torch.no_grad()
    def compute_scores(self) -> Dict[str, torch.Tensor]:
        act_norms: Dict[str, torch.Tensor] = self.state.get("act_norms", {})
        scores: Dict[str, torch.Tensor] = {}
        for name, layer in self._get_prunable_layers():
            if name not in act_norms:
                logger.warning(f"No activation norm for '{name}', using zeros.")
                W = layer.weight.data
                if W.device.type != "meta":
                    scores[name] = torch.zeros_like(W.detach().cpu())
                continue
            # Compute on CPU to avoid GPU OOM
            W = layer.weight.data
            if W.device.type == "meta":
                continue
            W_cpu = W.detach().cpu()
            accum = act_norms[name].detach().cpu().to(dtype=torch.float32)
            scores[name] = (
                torch.abs(W_cpu.float())
                * torch.sqrt(accum).reshape(1, -1)
            ).to(W_cpu.dtype)
        return scores

    def apply_pruning(
        self,
        scores: Dict[str, torch.Tensor],
        strategy: "BaseSparsityStrategy",
    ) -> None:
        super().apply_pruning(scores, strategy)


@registry.register("sink_aware_sgpt")
class SinkAwareSparseGPTPruner(_SinkAwareBase):
    """Sink-aware SparseGPT pruner.

    The Hessian is accumulated with sink-weighted inputs so that
    ``H = (X * (1 - sink_mask))^T @ (X * (1 - sink_mask))`` before running
    the standard SparseGPT reconstruction.
    """

    def prepare(self) -> None:
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        tokenizer = getattr(self.config, "tokenizer", None)
        self.mask_id = self._resolve_mask_id(tokenizer)
        logger.info(
            f"SinkAwareSparseGPTPruner prepared (mask_id={self.mask_id}, "
            f"diffusion_steps={self.diffusion_steps}, "
            f"sample_interval={self.sample_interval})."
        )

    @torch.no_grad()
    def collect(self, calibration_loader) -> None:
        tokenizer = getattr(self.config, "tokenizer", None)
        layer_map = self._get_layer_map()
        if not layer_map:
            raise ValueError("No prunable Linear layers found in model.")

        sink_masks = self._detect_sink_masks(calibration_loader, tokenizer)

        gpts: Dict[str, _SinkSparseGPT] = {
            name: _SinkSparseGPT(layer) for name, layer in layer_map.items()
        }

        sample_idx = 0
        try:
            for batch in calibration_loader:
                input_ids = _extract_input_ids(batch)
                input_ids = input_ids.to(self.device)
                bsz = input_ids.shape[0]
                for i in range(bsz):
                    if sample_idx >= len(sink_masks):
                        break
                    sm = sink_masks[sample_idx]
                    sample_idx += 1
                    single_ids = input_ids[i : i + 1]
                    sink_weight = (
                        (1.0 - sm.to(self.device)) if sm is not None else None
                    )

                    def weighted_hook_factory(
                        base_name: str, sw: Optional[torch.Tensor]
                    ) -> Callable[..., None]:
                        def fn(
                            _module: nn.Module,
                            inputs: Tuple[torch.Tensor, ...],
                            _output: Any,
                        ):
                            x = inputs[0].data
                            if x.dim() == 2:
                                x = x.unsqueeze(0)
                            if sw is not None:
                                w = sw.unsqueeze(-1).to(x.device, x.dtype)
                                if x.dim() == 3:
                                    x = x * w
                            gpts[base_name].add_batch(x)
                        return fn

                    weighted_handles: List[Any] = []
                    for name, layer in layer_map.items():
                        weighted_handles.append(
                            layer.register_forward_hook(
                                weighted_hook_factory(name, sink_weight)
                            )
                        )
                    for step in self._sampled_steps:
                        noisy = _forward_diffusion(
                            single_ids,
                            step,
                            self.diffusion_steps,
                            self.mask_id,
                            self.noise_eps,
                        )
                        self._run_forward(noisy)
                        del noisy
                        torch.cuda.empty_cache()
                    for h in weighted_handles:
                        h.remove()
                del input_ids
                torch.cuda.empty_cache()
        finally:
            torch.cuda.empty_cache()

        self.state["gpts"] = gpts
        self.state["layer_map"] = layer_map
        logger.info(
            f"SinkAwareSparseGPTPruner collected sink-weighted Hessians for "
            f"{len(gpts)} layers."
        )

    @torch.no_grad()
    def compute_scores(self) -> Dict[str, torch.Tensor]:
        return {}

    @torch.no_grad()
    def apply_pruning(
        self,
        scores: Dict[str, torch.Tensor],
        strategy: "BaseSparsityStrategy",
    ) -> None:
        gpts: Dict[str, _SinkSparseGPT] = self.state.get("gpts", {})
        if not gpts:
            logger.warning("No SparseGPT engines found in state; skipping pruning.")
            return

        sparsity_type = self.config.sparsity.sparsity_type
        prune_n = self.config.sparsity.n if sparsity_type.value == "semi_structured" else 0
        prune_m = self.config.sparsity.m if sparsity_type.value == "semi_structured" else 0

        for name, gpt in gpts.items():
            target = self._layer_sparsity(name)
            if target <= 0:
                gpt.free()
                continue
            logger.info(f"Sink-aware SparseGPT pruning {name} (sparsity={target:.2%})")
            gpt.fasterprune(
                target,
                prune_n=prune_n,
                prune_m=prune_m,
                blocksize=128,
                percdamp=0.01,
            )
            gpt.free()
            torch.cuda.empty_cache()

    def cleanup(self) -> None:
        gpts: Dict[str, _SinkSparseGPT] = self.state.get("gpts", {})
        for gpt in gpts.values():
            gpt.free()
        super().cleanup()
