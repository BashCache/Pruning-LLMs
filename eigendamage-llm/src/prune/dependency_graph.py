"""
dependency_graph.py — Shared dependency map for structured pruning.

This module builds and applies an explicit dependency map (group_id → list of
(weight_tensor_accessor, index_slice) tuples) so that removing a group is a
single, correct, atomic operation.

Used by BOTH our eigenbasis-grouped structured pruner AND the LLM-Pruner
baseline, so the only variable between them is the saliency criterion.

Grouping scheme (per spec §4):
  - FFN: one unit = one intermediate neuron
      = column i of gate_proj / up_proj  (shape: [d_out, d_ffn])
      + row    i of down_proj            (shape: [d_ffn, d_out])
  - Attention: one unit = one attention head
      = rows [i*head_dim : (i+1)*head_dim] of q/k/v_proj  (shape: [d_model, d_model])
      + cols [i*head_dim : (i+1)*head_dim] of o_proj       (shape: [d_model, d_model])

  WARNING — GQA/MQA (flagged per spec §10):
    This grouping assumes standard MHA (Llama-2 7B). For models with
    grouped-query attention (num_key_value_heads != num_heads), the K/V
    projections have fewer slices than Q, breaking the 1-head-per-slice
    assumption. We raise a descriptive error rather than silently mis-grouping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class WeightSlice:
    """
    A reference to a slice of a weight tensor in a model.
    Using a callable accessor (lambda) rather than a direct Tensor reference
    so the slice always points to the live weight even after tensor replacement.
    """
    module: nn.Module          # The nn.Linear containing this weight
    axis: int                  # 0 = row slice, 1 = col slice
    indices: list[int]         # The row or column indices for this group


@dataclass
class PruningGroup:
    """A group of weight slices that must be removed together atomically."""
    group_id: str
    group_type: str            # "ffn_neuron" or "attn_head"
    layer_idx: int
    unit_idx: int
    slices: list[WeightSlice] = field(default_factory=list)
    saliency: float = 0.0     # Filled in by the structured pruner


# ---------------------------------------------------------------------------
# Dependency map builder
# ---------------------------------------------------------------------------

def build_dependency_map(model: nn.Module) -> list[PruningGroup]:
    """
    Build an explicit dependency map for all prunable groups in the model.

    Returns a flat list of PruningGroup objects, one per FFN neuron and
    one per attention head, across all decoder layers.

    Args:
        model: LM model. Must be one of LlamaForCausalLM, OPTForCausalLM,
               GPTNeoXForCausalLM.

    Returns:
        List of PruningGroup (each has .slices for atomic removal).
    """
    from src.kfac.hooks import get_decoder_layers

    groups: list[PruningGroup] = []
    decoder_layers = get_decoder_layers(model)

    for layer_idx, layer in enumerate(decoder_layers):
        ffn_groups = _build_ffn_groups(layer, layer_idx)
        attn_groups = _build_attn_groups(layer, layer_idx)
        groups.extend(ffn_groups)
        groups.extend(attn_groups)

    return groups


def _build_ffn_groups(layer: nn.Module, layer_idx: int) -> list[PruningGroup]:
    """
    FFN dependency groups:
      Each neuron i in the intermediate dimension is one group:
        - column i of gate_proj  (if present, i.e., Llama gated MLP)
        - column i of up_proj / fc1
        - row i    of down_proj / fc2
    """
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer
    from transformers.models.opt.modeling_opt import OPTDecoderLayer

    try:
        from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXLayer
        _has_neox = True
    except ImportError:
        _has_neox = False

    groups = []

    if isinstance(layer, LlamaDecoderLayer):
        gate_proj = layer.mlp.gate_proj   # [d_ffn, d_model]
        up_proj   = layer.mlp.up_proj     # [d_ffn, d_model]
        down_proj = layer.mlp.down_proj   # [d_model, d_ffn]
        d_ffn = gate_proj.out_features

        for i in range(d_ffn):
            g = PruningGroup(
                group_id=f"L{layer_idx}_ffn_{i}",
                group_type="ffn_neuron",
                layer_idx=layer_idx,
                unit_idx=i,
            )
            # gate_proj: output neuron i → row i of weight matrix [d_ffn, d_model]
            g.slices.append(WeightSlice(module=gate_proj, axis=0, indices=[i]))
            # up_proj:   output neuron i → row i
            g.slices.append(WeightSlice(module=up_proj,   axis=0, indices=[i]))
            # down_proj: input from neuron i → col i of weight matrix [d_model, d_ffn]
            g.slices.append(WeightSlice(module=down_proj, axis=1, indices=[i]))
            groups.append(g)

    elif isinstance(layer, OPTDecoderLayer):
        fc1 = layer.fc1   # [d_ffn, d_model]
        fc2 = layer.fc2   # [d_model, d_ffn]
        d_ffn = fc1.out_features

        for i in range(d_ffn):
            g = PruningGroup(
                group_id=f"L{layer_idx}_ffn_{i}",
                group_type="ffn_neuron",
                layer_idx=layer_idx,
                unit_idx=i,
            )
            g.slices.append(WeightSlice(module=fc1, axis=0, indices=[i]))
            g.slices.append(WeightSlice(module=fc2, axis=1, indices=[i]))
            groups.append(g)

    elif _has_neox and isinstance(layer, GPTNeoXLayer):
        up_proj   = layer.mlp.dense_h_to_4h   # [d_ffn, d_model]
        down_proj = layer.mlp.dense_4h_to_h   # [d_model, d_ffn]
        d_ffn = up_proj.out_features

        for i in range(d_ffn):
            g = PruningGroup(
                group_id=f"L{layer_idx}_ffn_{i}",
                group_type="ffn_neuron",
                layer_idx=layer_idx,
                unit_idx=i,
            )
            g.slices.append(WeightSlice(module=up_proj,   axis=0, indices=[i]))
            g.slices.append(WeightSlice(module=down_proj, axis=1, indices=[i]))
            groups.append(g)

    return groups


def _build_attn_groups(layer: nn.Module, layer_idx: int) -> list[PruningGroup]:
    """
    Attention head dependency groups:
      Each head i (MHA) is one group:
        - rows [i*head_dim : (i+1)*head_dim] of q_proj / k_proj / v_proj
        - cols [i*head_dim : (i+1)*head_dim] of o_proj

    GQA/MQA check: raises NotImplementedError if num_key_value_heads != num_heads
    (per spec §10 — we flag rather than silently mis-group).
    """
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer
    from transformers.models.opt.modeling_opt import OPTDecoderLayer

    try:
        from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXLayer
        _has_neox = True
    except ImportError:
        _has_neox = False

    groups = []

    if isinstance(layer, LlamaDecoderLayer):
        attn = layer.self_attn
        # Derive head counts from weight shapes (transformers v5 compatibility:
        # num_heads is no longer an attribute of LlamaAttention in v5)
        head_dim = attn.head_dim
        num_heads   = attn.q_proj.weight.shape[0] // head_dim
        num_kv_heads = attn.k_proj.weight.shape[0] // head_dim
        num_kv_groups = getattr(attn, "num_key_value_groups", 1)

        # GQA/MQA check (per spec §10)
        if num_heads != num_kv_heads or num_kv_groups != 1:
            raise NotImplementedError(
                f"Layer {layer_idx}: GQA/MQA detected "
                f"(num_heads={num_heads}, num_key_value_heads={num_kv_heads}). "
                "The 1-head-per-slice attention grouping is not valid for GQA. "
                "Implement GQA-aware grouping before continuing (see spec §10)."
            )

        q_proj = attn.q_proj  # [num_heads*head_dim, d_model]
        k_proj = attn.k_proj
        v_proj = attn.v_proj
        o_proj = attn.o_proj  # [d_model, num_heads*head_dim]

        for i in range(num_heads):
            row_idxs = list(range(i * head_dim, (i + 1) * head_dim))
            g = PruningGroup(
                group_id=f"L{layer_idx}_head_{i}",
                group_type="attn_head",
                layer_idx=layer_idx,
                unit_idx=i,
            )
            g.slices.append(WeightSlice(module=q_proj, axis=0, indices=row_idxs))
            g.slices.append(WeightSlice(module=k_proj, axis=0, indices=row_idxs))
            g.slices.append(WeightSlice(module=v_proj, axis=0, indices=row_idxs))
            g.slices.append(WeightSlice(module=o_proj, axis=1, indices=row_idxs))
            groups.append(g)

    elif isinstance(layer, OPTDecoderLayer):
        attn = layer.self_attn
        # Derive num_heads from weight shape (v5 compatibility)
        q_proj  = attn.q_proj
        k_proj  = attn.k_proj
        v_proj  = attn.v_proj
        out_proj = attn.out_proj
        head_dim = getattr(attn, "head_dim", attn.embed_dim // attn.num_heads
                           if hasattr(attn, "num_heads") else q_proj.weight.shape[0] // 1)
        num_heads = attn.num_heads if hasattr(attn, "num_heads") else q_proj.weight.shape[0] // head_dim

        for i in range(num_heads):
            row_idxs = list(range(i * head_dim, (i + 1) * head_dim))
            g = PruningGroup(
                group_id=f"L{layer_idx}_head_{i}",
                group_type="attn_head",
                layer_idx=layer_idx,
                unit_idx=i,
            )
            g.slices.append(WeightSlice(module=q_proj,   axis=0, indices=row_idxs))
            g.slices.append(WeightSlice(module=k_proj,   axis=0, indices=row_idxs))
            g.slices.append(WeightSlice(module=v_proj,   axis=0, indices=row_idxs))
            g.slices.append(WeightSlice(module=out_proj, axis=1, indices=row_idxs))
            groups.append(g)

    elif _has_neox and isinstance(layer, GPTNeoXLayer):
        # GPT-NeoX uses a fused QKV projection: weight is [3*d_model, d_model]
        # We treat the fused projection's 3 blocks as separate slices per head.
        attn = layer.attention
        num_heads = attn.num_attention_heads
        head_dim  = attn.head_size

        qkv_proj = attn.query_key_value  # [3*d_model, d_model]
        dense     = attn.dense            # [d_model, d_model]

        d_model = dense.out_features

        for i in range(num_heads):
            row_idxs_q = list(range(i * head_dim, (i + 1) * head_dim))
            row_idxs_k = list(range(d_model + i * head_dim, d_model + (i + 1) * head_dim))
            row_idxs_v = list(range(2 * d_model + i * head_dim, 2 * d_model + (i + 1) * head_dim))
            col_idxs_o = list(range(i * head_dim, (i + 1) * head_dim))

            g = PruningGroup(
                group_id=f"L{layer_idx}_head_{i}",
                group_type="attn_head",
                layer_idx=layer_idx,
                unit_idx=i,
            )
            # QKV fused: rows for Q, K, V blocks
            g.slices.append(WeightSlice(module=qkv_proj, axis=0, indices=row_idxs_q))
            g.slices.append(WeightSlice(module=qkv_proj, axis=0, indices=row_idxs_k))
            g.slices.append(WeightSlice(module=qkv_proj, axis=0, indices=row_idxs_v))
            # Output projection: cols
            g.slices.append(WeightSlice(module=dense, axis=1, indices=col_idxs_o))
            groups.append(g)

    return groups


# ---------------------------------------------------------------------------
# Atomic group removal
# ---------------------------------------------------------------------------

def remove_groups(
    model: nn.Module,
    groups_to_remove: list[PruningGroup],
    verbose: bool = True,
) -> None:
    """
    Physically remove all weight slices for the given groups from the model.
    This permanently shrinks tensors (no masking — actual tensor replacement).
    Updates model config attributes (intermediate_size, num_attention_heads) too.

    This is an ATOMIC operation: either all slices for a group are removed,
    or none are. We collect all indices per (module, axis) first, then do
    a single slice operation per module — avoiding partial updates.

    Args:
        model:            The LM model (modified in-place).
        groups_to_remove: Groups to permanently remove.
        verbose:          Log removal summary.
    """
    # Collect which indices to KEEP (=all - removed) for each (module, axis)
    keep_indices: dict[tuple[int, int], set[int]] = {}  # (id(mod), axis) → set of keep idxs

    # First pass: figure out all indices being removed
    remove_idx: dict[tuple, set] = {}
    for group in groups_to_remove:
        for ws in group.slices:
            key = (id(ws.module), ws.axis)
            if key not in remove_idx:
                # Full range of indices for this module/axis
                if ws.axis == 0:
                    total = ws.module.weight.data.shape[0]
                else:
                    total = ws.module.weight.data.shape[1]
                remove_idx[key] = set()
            remove_idx[key].update(ws.indices)

    # Build keep_indices for each affected module/axis
    for (mod_id, axis), ridx in remove_idx.items():
        # Find the module
        mod = _find_module_by_id(model, mod_id)
        if mod is None:
            raise RuntimeError(f"Could not find module with id {mod_id} in model.")
        total = mod.weight.data.shape[axis]
        keep = sorted(set(range(total)) - ridx)
        keep_indices[(mod_id, axis)] = keep

    # Second pass: apply tensor slicing
    affected_modules: dict[int, nn.Module] = {}
    for (mod_id, axis), ridx in remove_idx.items():
        mod = _find_module_by_id(model, mod_id)
        affected_modules[mod_id] = mod

    for mod_id, mod in affected_modules.items():
        W = mod.weight.data
        # Collect keep row-indices and col-indices
        row_key = (mod_id, 0)
        col_key = (mod_id, 1)
        keep_rows = sorted(keep_indices.get(row_key, set(range(W.shape[0]))))
        keep_cols = sorted(keep_indices.get(col_key, set(range(W.shape[1]))))

        new_W = W[keep_rows, :][:, keep_cols]
        mod.weight = nn.Parameter(new_W)

        if mod.bias is not None:
            if row_key in remove_idx:
                mod.bias = nn.Parameter(mod.bias.data[keep_rows])

        # Update in_features / out_features
        mod.out_features = new_W.shape[0]
        mod.in_features  = new_W.shape[1]

        if verbose:
            print(f"  [remove_groups] {type(mod).__name__}: "
                  f"W {W.shape} → {new_W.shape}")

    # Update model config attributes
    _update_model_config(model, groups_to_remove, verbose)


def _update_model_config(
    model: nn.Module,
    groups_removed: list[PruningGroup],
    verbose: bool,
) -> None:
    """
    Update model.config to reflect removed groups.
    Handles num_attention_heads, num_key_value_heads, intermediate_size.
    """
    # Count removed heads per layer
    heads_removed_per_layer: dict[int, int] = {}
    ffn_removed_per_layer: dict[int, int] = {}
    for g in groups_removed:
        if g.group_type == "attn_head":
            heads_removed_per_layer[g.layer_idx] = \
                heads_removed_per_layer.get(g.layer_idx, 0) + 1
        elif g.group_type == "ffn_neuron":
            ffn_removed_per_layer[g.layer_idx] = \
                ffn_removed_per_layer.get(g.layer_idx, 0) + 1

    cfg = model.config

    # For simplicity, we update global config (uniform pruning assumed).
    # For per-layer non-uniform pruning, this needs per-layer config tracking.
    if heads_removed_per_layer:
        total_removed = sum(heads_removed_per_layer.values())
        n_layers = len(heads_removed_per_layer)
        heads_removed_per = total_removed // n_layers
        if hasattr(cfg, "num_attention_heads"):
            old = cfg.num_attention_heads
            cfg.num_attention_heads = max(1, old - heads_removed_per)
            if verbose:
                print(f"  [config] num_attention_heads: {old} → {cfg.num_attention_heads}")
        if hasattr(cfg, "num_key_value_heads"):
            old = cfg.num_key_value_heads
            cfg.num_key_value_heads = max(1, old - heads_removed_per)
            if verbose:
                print(f"  [config] num_key_value_heads: {old} → {cfg.num_key_value_heads}")

    if ffn_removed_per_layer:
        total_removed = sum(ffn_removed_per_layer.values())
        n_layers = len(ffn_removed_per_layer)
        ffn_removed_per = total_removed // n_layers
        if hasattr(cfg, "intermediate_size"):
            old = cfg.intermediate_size
            cfg.intermediate_size = max(1, old - ffn_removed_per)
            if verbose:
                print(f"  [config] intermediate_size: {old} → {cfg.intermediate_size}")


def _find_module_by_id(model: nn.Module, mod_id: int) -> Optional[nn.Module]:
    """Find a module in the model by its Python object id."""
    for mod in model.modules():
        if id(mod) == mod_id:
            return mod
    return None


# ---------------------------------------------------------------------------
# Utility: compute parameter count and stats
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Return total number of parameters (or trainable only if specified)."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def get_model_param_stats(model: nn.Module) -> dict:
    """
    Compute detailed parameter statistics for a model:
      - total_params: Total number of parameters across all tensors
      - nonzero_params: Count of active non-zero parameters
      - zero_params: Count of zeroed parameters
      - sparsity: Fraction of zero parameters (0.0 = fully dense, 0.5 = 50% sparse)
    """
    total_params = 0
    nonzero_params = 0
    for p in model.parameters():
        total_params += p.numel()
        nonzero_params += (p != 0).sum().item()
    zero_params = total_params - nonzero_params
    sparsity = zero_params / max(total_params, 1)
    return {
        "total_params": total_params,
        "nonzero_params": nonzero_params,
        "zero_params": zero_params,
        "sparsity": sparsity,
    }

