"""
structured.py — Backward-compatibility shim.

The original 'structured.py' has been renamed to 'structured_removal.py'
to distinguish it from the new 'bottleneck.py' (Option (a) per CLAUDE_CHANGED.md).

This shim re-exports everything from structured_removal for any existing code
that imports from 'src.prune.structured'.
"""
from src.prune.structured_removal import (
    prune_structured_removal as prune_structured,  # old name alias
    prune_structured_removal,
    _compute_all_group_saliencies,
    _select_groups_to_remove,
    _estimate_param_delta,
)

__all__ = [
    "prune_structured",
    "prune_structured_removal",
]
