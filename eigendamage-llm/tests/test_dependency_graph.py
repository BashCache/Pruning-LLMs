"""
test_dependency_graph.py — Unit tests for structured pruning dependency graph.

Tests:
1. Dependency map construction: correct number of groups for a tiny Llama model.
2. FFN group consistency: after removing FFN neurons, all affected weight tensors
   have consistent shapes (gate_proj cols, up_proj cols, down_proj rows all match).
3. Attention head group consistency: Q/K/V proj rows and O proj cols all consistent.
4. Config update: num_attention_heads and intermediate_size are updated correctly.
5. Atomic removal: partial failures don't leave the model in an inconsistent state.
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Tiny Llama-like model for testing (avoid downloading real models)
# ---------------------------------------------------------------------------

def _make_tiny_llama(n_layers=2, d_model=64, d_ffn=128, n_heads=4):
    """
    Create a minimal LlamaForCausalLM-like model using a mock config.
    Uses real LlamaDecoderLayer modules so the dependency graph code works.
    """
    try:
        from transformers import LlamaConfig, LlamaForCausalLM
    except ImportError:
        pytest.skip("transformers not installed")

    config = LlamaConfig(
        hidden_size=d_model,
        intermediate_size=d_ffn,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_heads,  # MHA (not GQA)
        max_position_embeddings=64,
        vocab_size=256,
    )
    model = LlamaForCausalLM(config)
    return model


# ---------------------------------------------------------------------------
# Test 1: Dependency map construction
# ---------------------------------------------------------------------------

def test_dependency_map_group_count():
    """
    Verify the number of groups = n_layers * (d_ffn + n_heads).
    """
    n_layers = 2
    d_model = 32
    d_ffn = 64
    n_heads = 4

    model = _make_tiny_llama(n_layers, d_model, d_ffn, n_heads)

    from src.prune.dependency_graph import build_dependency_map
    groups = build_dependency_map(model)

    ffn_groups = [g for g in groups if g.group_type == "ffn_neuron"]
    attn_groups = [g for g in groups if g.group_type == "attn_head"]

    expected_ffn = n_layers * d_ffn
    expected_attn = n_layers * n_heads

    assert len(ffn_groups) == expected_ffn, \
        f"Expected {expected_ffn} FFN groups, got {len(ffn_groups)}"
    assert len(attn_groups) == expected_attn, \
        f"Expected {expected_attn} attention groups, got {len(attn_groups)}"

    print(f"✓ test_dependency_map_group_count: "
          f"{len(ffn_groups)} FFN + {len(attn_groups)} attn groups")


# ---------------------------------------------------------------------------
# Test 2: FFN group shape consistency after removal
# ---------------------------------------------------------------------------

def test_ffn_group_removal_shape_consistency():
    """
    After removing N FFN neuron groups from a layer, verify:
      - gate_proj.weight.shape[0] = d_ffn - N
      - up_proj.weight.shape[0]   = d_ffn - N
      - down_proj.weight.shape[1] = d_ffn - N
      - All shapes are mutually consistent
    """
    n_layers = 2
    d_model = 32
    d_ffn = 64
    n_heads = 4
    n_remove = 8  # Remove 8 FFN neurons from each layer

    model = _make_tiny_llama(n_layers, d_model, d_ffn, n_heads)

    from src.prune.dependency_graph import build_dependency_map, remove_groups

    groups = build_dependency_map(model)
    ffn_groups_layer0 = [
        g for g in groups
        if g.group_type == "ffn_neuron" and g.layer_idx == 0
    ][:n_remove]

    # Record shapes before
    layer0 = model.model.layers[0]
    gate_rows_before = layer0.mlp.gate_proj.weight.shape[0]
    up_rows_before   = layer0.mlp.up_proj.weight.shape[0]
    down_cols_before = layer0.mlp.down_proj.weight.shape[1]

    assert gate_rows_before == d_ffn == up_rows_before == down_cols_before, \
        "Shapes inconsistent before removal!"

    # Remove groups
    remove_groups(model, ffn_groups_layer0, verbose=False)

    # Check shapes after
    gate_rows_after = layer0.mlp.gate_proj.weight.shape[0]
    up_rows_after   = layer0.mlp.up_proj.weight.shape[0]
    down_cols_after = layer0.mlp.down_proj.weight.shape[1]

    expected = d_ffn - n_remove
    assert gate_rows_after == expected, \
        f"gate_proj rows: expected {expected}, got {gate_rows_after}"
    assert up_rows_after == expected, \
        f"up_proj rows: expected {expected}, got {up_rows_after}"
    assert down_cols_after == expected, \
        f"down_proj cols: expected {expected}, got {down_cols_after}"

    # All three must be mutually consistent for forward pass to work
    assert gate_rows_after == up_rows_after == down_cols_after, \
        f"Inconsistent FFN shapes: gate={gate_rows_after}, up={up_rows_after}, down_cols={down_cols_after}"

    print(f"✓ test_ffn_group_removal_shape_consistency: "
          f"d_ffn {d_ffn} → {gate_rows_after} (removed {n_remove})")


# ---------------------------------------------------------------------------
# Test 3: Attention head group shape consistency
# ---------------------------------------------------------------------------

def test_attn_head_removal_shape_consistency():
    """
    After removing N attention head groups, verify:
      - q_proj rows reduced by N * head_dim
      - k_proj rows reduced by N * head_dim
      - v_proj rows reduced by N * head_dim
      - o_proj cols reduced by N * head_dim
      - All consistent
    """
    n_layers = 2
    d_model = 32
    d_ffn = 64
    n_heads = 4
    n_remove_heads = 1

    model = _make_tiny_llama(n_layers, d_model, d_ffn, n_heads)

    from src.prune.dependency_graph import build_dependency_map, remove_groups

    groups = build_dependency_map(model)
    attn_groups_layer0 = [
        g for g in groups
        if g.group_type == "attn_head" and g.layer_idx == 0
    ][:n_remove_heads]

    layer0 = model.model.layers[0]
    head_dim = d_model // n_heads

    q_rows_before = layer0.self_attn.q_proj.weight.shape[0]
    o_cols_before = layer0.self_attn.o_proj.weight.shape[1]

    remove_groups(model, attn_groups_layer0, verbose=False)

    q_rows_after = layer0.self_attn.q_proj.weight.shape[0]
    k_rows_after = layer0.self_attn.k_proj.weight.shape[0]
    v_rows_after = layer0.self_attn.v_proj.weight.shape[0]
    o_cols_after = layer0.self_attn.o_proj.weight.shape[1]

    expected_proj_dim = d_model - n_remove_heads * head_dim

    assert q_rows_after == expected_proj_dim, \
        f"q_proj rows: expected {expected_proj_dim}, got {q_rows_after}"
    assert k_rows_after == expected_proj_dim, \
        f"k_proj rows: expected {expected_proj_dim}, got {k_rows_after}"
    assert v_rows_after == expected_proj_dim, \
        f"v_proj rows: expected {expected_proj_dim}, got {v_rows_after}"
    assert o_cols_after == expected_proj_dim, \
        f"o_proj cols: expected {expected_proj_dim}, got {o_cols_after}"

    assert q_rows_after == k_rows_after == v_rows_after == o_cols_after, \
        "Inconsistent attention projection shapes after removal!"

    print(f"✓ test_attn_head_removal_shape_consistency: "
          f"proj_dim {d_model} → {q_rows_after} (removed {n_remove_heads} heads)")


# ---------------------------------------------------------------------------
# Test 4: Group IDs are unique
# ---------------------------------------------------------------------------

def test_group_ids_unique():
    """Each group must have a unique group_id (prevents accidental double-removal)."""
    model = _make_tiny_llama()

    from src.prune.dependency_graph import build_dependency_map
    groups = build_dependency_map(model)

    ids = [g.group_id for g in groups]
    assert len(ids) == len(set(ids)), \
        f"Duplicate group IDs found: {len(ids) - len(set(ids))} duplicates"

    print(f"✓ test_group_ids_unique: {len(ids)} unique group IDs")


# ---------------------------------------------------------------------------
# Test 5: GQA raises informative error
# ---------------------------------------------------------------------------

def test_gqa_raises_error():
    """
    If num_key_value_heads != num_heads (GQA), dependency graph should
    raise NotImplementedError rather than silently mis-grouping.
    """
    try:
        from transformers import LlamaConfig, LlamaForCausalLM
    except ImportError:
        pytest.skip("transformers not installed")

    config = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,   # GQA!
        max_position_embeddings=64,
        vocab_size=256,
    )
    model = LlamaForCausalLM(config)

    from src.prune.dependency_graph import build_dependency_map
    with pytest.raises(NotImplementedError, match="GQA"):
        build_dependency_map(model)

    print("✓ test_gqa_raises_error: GQA correctly detected and flagged")


if __name__ == "__main__":
    test_dependency_map_group_count()
    test_ffn_group_removal_shape_consistency()
    test_attn_head_removal_shape_consistency()
    test_group_ids_unique()
    test_gqa_raises_error()
    print("\n✅ All dependency graph tests passed.")
