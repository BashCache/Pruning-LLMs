"""
hooks.py — Activation and gradient capture for K-FAC curvature estimation.

Architecture support:
  - Llama / Llama-2 (LlamaForCausalLM)
  - GPT-NeoX / Pythia (GPTNeoXForCausalLM)
  - OPT (OPTForCausalLM)

Gradient source: EMPIRICAL FISHER — we sample pseudo-labels from the model's
own softmax output and backprop cross-entropy of that pseudo-label. This is the
standard K-FAC trick to avoid needing ground-truth labels during curvature
estimation. It is documented here because it differs from a supervised Fisher
and could affect saliency quality (known tradeoff, widely accepted in K-FAC
literature).

Notation follows the EigenDamage paper (Wang et al. ICML 2019):
  - A = input activation covariance  (accumulated via forward hook)
  - S = output gradient covariance   (accumulated via backward hook)

Sequential processing: per the spec (§5.1), we process layers sequentially —
compute A/S for layer l, then feed its actual outputs forward to inform layer
l+1's statistics. This matches SparseGPT's approach and gives more accurate
curvature estimates than a single global pass.

NOTE on SwiGLU hook placement (§4):
  For Llama-style FFN layers with SwiGLU activation:
    - gate_proj and up_proj share the same input x, so they share A.
    - down_proj's input is act_fn(gate_proj(x)) * up_proj(x), NOT x.
      The activation hook for down_proj must be placed AFTER this elementwise
      multiply. In the sequential per-layer approach used here, the hook is
      registered on down_proj itself (not on x), so the captured activation
      is naturally the post-multiply input to down_proj — correct by design.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# Model architecture helpers
# ---------------------------------------------------------------------------

def get_decoder_layers(model: nn.Module) -> list[nn.Module]:
    """
    Return the list of transformer decoder blocks from a supported model.
    Raises NotImplementedError with a descriptive message for unsupported models.
    """
    from transformers import LlamaForCausalLM, OPTForCausalLM

    try:
        from transformers import GPTNeoXForCausalLM
        _has_neox = True
    except ImportError:
        _has_neox = False

    if isinstance(model, LlamaForCausalLM):
        return list(model.model.layers)
    elif isinstance(model, OPTForCausalLM):
        return list(model.model.decoder.layers)
    elif _has_neox and isinstance(model, GPTNeoXForCausalLM):
        return list(model.gpt_neox.layers)
    else:
        raise NotImplementedError(
            f"Unsupported model type: {type(model).__name__}. "
            "Supported: LlamaForCausalLM, OPTForCausalLM, GPTNeoXForCausalLM. "
            "Add a case to get_decoder_layers() in hooks.py."
        )


def get_target_linears(layer: nn.Module) -> list[nn.Linear]:
    """
    Return the list of target nn.Linear modules in a decoder block.

    Target layers (§4 of spec):
      - FFN: gate_proj/up_proj/down_proj (Llama), fc1/fc2 (OPT),
             dense_h_to_4h/dense_4h_to_h (NeoX)
      - Attention: q/k/v/o projections

    NOTE ON GQA/MQA (flagged per §10):
      Llama-2 7B uses standard MHA — this function assumes 1 Q/K/V head per slice.
      Models using grouped-query attention (e.g., Llama-2 70B) break the
      1-head-per-slice assumption in the dependency graph. If a GQA model is
      detected, we raise an error rather than silently mis-grouping.
    """
    from transformers import LlamaForCausalLM, OPTForCausalLM

    try:
        from transformers import GPTNeoXForCausalLM
        from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXLayer
        _has_neox = True
    except ImportError:
        _has_neox = False

    from transformers.models.llama.modeling_llama import LlamaDecoderLayer
    from transformers.models.opt.modeling_opt import OPTDecoderLayer

    modules: list[nn.Linear] = []

    if isinstance(layer, LlamaDecoderLayer):
        attn = layer.self_attn
        # GQA/MQA detection for transformers v5 compatibility:
        # num_heads and num_key_value_heads were removed from LlamaAttention in v5;
        # derive from weight shapes and head_dim instead.
        head_dim = attn.head_dim
        num_q_heads = attn.q_proj.weight.shape[0] // head_dim
        num_kv_heads = attn.k_proj.weight.shape[0] // head_dim
        num_kv_groups = getattr(attn, "num_key_value_groups", 1)
        if num_q_heads != num_kv_heads or num_kv_groups != 1:
            raise NotImplementedError(
                f"Detected GQA/MQA: num_q_heads={num_q_heads}, "
                f"num_kv_heads={num_kv_heads}, num_kv_groups={num_kv_groups}. "
                "The 1-head-per-slice attention grouping in dependency_graph.py "
                "is NOT correct for GQA models. Add GQA support before continuing."
            )
        modules += [attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj]
        modules += [layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj]

    elif isinstance(layer, OPTDecoderLayer):
        attn = layer.self_attn
        modules += [attn.q_proj, attn.k_proj, attn.v_proj, attn.out_proj]
        modules += [layer.fc1, layer.fc2]

    elif _has_neox and isinstance(layer, GPTNeoXLayer):
        attn = layer.attention
        # GPT-NeoX uses a combined QKV projection
        modules += [attn.query_key_value, attn.dense]
        modules += [layer.mlp.dense_h_to_4h, layer.mlp.dense_4h_to_h]

    else:
        raise NotImplementedError(
            f"Unsupported decoder layer type: {type(layer).__name__}. "
            "Add a case to get_target_linears() in hooks.py."
        )

    return modules


def get_embedding_and_head(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Return (embedding, lm_head) — excluded from pruning per standard practice."""
    from transformers import LlamaForCausalLM, OPTForCausalLM

    try:
        from transformers import GPTNeoXForCausalLM
        _has_neox = True
    except ImportError:
        _has_neox = False

    if isinstance(model, LlamaForCausalLM):
        return model.model.embed_tokens, model.lm_head
    elif isinstance(model, OPTForCausalLM):
        return model.model.decoder.embed_tokens, model.lm_head
    elif _has_neox and isinstance(model, GPTNeoXForCausalLM):
        return model.gpt_neox.embed_in, model.embed_out
    else:
        raise NotImplementedError(f"Unsupported model: {type(model).__name__}")


# ---------------------------------------------------------------------------
# Per-layer activation/gradient accumulator
# ---------------------------------------------------------------------------

@dataclass
class LayerStats:
    """Accumulated K-FAC factors for a single linear layer."""
    A: Tensor         # Input activation covariance  [d_in,  d_in]
    S: Tensor         # Output gradient covariance    [d_out, d_out]
    n_samples: int = 0


class ActivationGradientCollector:
    """
    Context manager that registers hooks on `target_modules` to accumulate
    K-FAC factors A and S for each module.

    Usage (sequential layer processing):
        with ActivationGradientCollector(modules) as collector:
            for inp in calib_data:
                # run forward + empirical-Fisher backward for this layer's inputs
                ...
        stats = collector.stats  # dict[nn.Linear, LayerStats]

    Design notes:
      - A is accumulated from forward hooks (input activations).
      - S is accumulated from backward hooks (output-pre-activation gradients).
      - We use EMPIRICAL FISHER: pseudo-labels are sampled from the model's
        own softmax at each forward pass, then cross-entropy is backpropped.
        This avoids needing ground-truth labels. Reference: Martens & Grosse
        (K-FAC, ICML 2015), §3.
      - Gradients are detached before accumulation; A accumulant is kept
        on the same device as the activation (avoids copying).
    """

    def __init__(
        self,
        target_modules: list[nn.Linear],
        dev: str = "cuda",
    ):
        self.target_modules = target_modules
        self.dev = dev
        self.stats: dict[nn.Module, LayerStats] = {}
        self._hooks: list = []

    def __enter__(self):
        for mod in self.target_modules:
            d_in = mod.in_features
            d_out = mod.out_features
            self.stats[mod] = LayerStats(
                A=torch.zeros(d_in, d_in, device=self.dev, dtype=torch.float32),
                S=torch.zeros(d_out, d_out, device=self.dev, dtype=torch.float32),
            )

        self._hooks.extend(self._register_forward_hooks())
        self._hooks.extend(self._register_backward_hooks())
        return self

    def __exit__(self, *args):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _register_forward_hooks(self) -> list:
        hooks = []
        stats = self.stats

        for mod in self.target_modules:
            def make_fwd_hook(m):
                def hook(module, inputs, output):
                    inp = inputs[0].detach()
                    # Flatten batch × seq → [N, d_in]
                    inp = inp.view(-1, inp.shape[-1]).float()
                    N = inp.shape[0]
                    # Accumulate A = Σ a aᵀ (online running sum, normalise at end)
                    stats[module].A.add_(inp.T @ inp)
                    stats[module].n_samples += N
                return hook
            hooks.append(mod.register_forward_hook(make_fwd_hook(mod)))
        return hooks

    def _register_backward_hooks(self) -> list:
        hooks = []
        stats = self.stats

        for mod in self.target_modules:
            def make_bwd_hook(m):
                def hook(module, grad_input, grad_output):
                    # grad_output: gradient w.r.t. layer output pre-activations
                    # shape: [batch, seq, d_out]  or  [N, d_out]
                    g = grad_output[0].detach()
                    g = g.view(-1, g.shape[-1]).float()
                    # Clamp any NaN/Inf gradients (can occur with float16 models)
                    g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
                    # Accumulate S = Σ g gᵀ (scaled by N; normalise at end with n_samples)
                    stats[module].S.add_(g.T @ g)
                return hook
            hooks.append(mod.register_full_backward_hook(make_bwd_hook(mod)))
        return hooks

    def normalise(self) -> None:
        """
        Divide A and S by n_samples to get proper covariance estimates.
        Must be called after all calibration batches have been processed.
        """
        for mod, s in self.stats.items():
            if s.n_samples > 0:
                s.A.div_(s.n_samples)
                s.S.div_(s.n_samples)
