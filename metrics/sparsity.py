# metrics/sparsity.py

from typing import Dict, Any, Optional
import torch
import torch.nn as nn

from config.base_config import SparsityType


class SparsityMetrics:
    """
    Comprehensive sparsity / pruning metrics for a (possibly pruned) model.

    Reports:
      - Per-layer sparsity (dict keyed by parameter name)
      - Global sparsity, achieved vs target
      - Per-layer-type aggregation (attention, MLP, other)
      - Layer counts (pruned / total prunable)
      - N:M compliance (semi-structured)
      - Structured pruning stats (rows/cols pruned)
      - Compression ratio
    """

    # Substrings used to classify layers by type
    _ATTN_PATTERNS = ("q_proj", "k_proj", "v_proj", "o_proj",
                      "attention", "attn", "self_attn")
    _MLP_PATTERNS  = ("gate_proj", "down_proj", "up_proj",
                      "mlp", "fc1", "fc2", "c_fc", "c_proj")

    @staticmethod
    def measure(
        model          : nn.Module,
        target_sparsity: float                       = 0.0,
        sparsity_type  : Optional[SparsityType]      = None,
        n              : int                         = 2,
        m              : int                         = 4,
    ) -> Dict[str, Any]:
        """
        Returns per-layer sparsity and aggregated pruning metrics.

        Args:
            model:           The (possibly pruned) model.
            target_sparsity: Target sparsity ratio (for achieved-vs-target).
            sparsity_type:   SparsityType enum (for N:M / structured checks).
            n, m:            N:M parameters for semi-structured compliance.
        """
        result               : Dict[str, Any] = {}
        total_zeros          = 0
        total_params         = 0

        attn_zeros, attn_params     = 0, 0
        mlp_zeros, mlp_params       = 0, 0
        other_zeros, other_params   = 0, 0

        n_pruned_layers     = 0
        n_total_prunable    = 0
        nm_compliant_blocks = 0
        nm_total_blocks     = 0
        rows_pruned         = 0
        cols_pruned         = 0

        for name, param in model.named_parameters():
            if param.ndim < 2:
                # Skip non-prunable params (biases, norms) for structured/N:M
                pass

            # Skip meta device params (disk offloaded)
            if param.device.type == "meta":
                n_total_prunable += 1
                continue

            # Move to CPU for counting to avoid GPU OOM on large tensors
            if param.device.type == "cuda":
                zeros = (param.data.detach().cpu() == 0).sum().item()
            else:
                zeros = (param.data == 0).sum().item()
            total = param.numel()
            result[name] = zeros / total if total > 0 else 0.0
            total_zeros  += zeros
            total_params += total

            if zeros > 0:
                n_pruned_layers += 1
            n_total_prunable += 1

            # Classify by layer type
            cat = SparsityMetrics._classify(name)
            if cat == "attn":
                attn_zeros += zeros; attn_params += total
            elif cat == "mlp":
                mlp_zeros += zeros; mlp_params += total
            else:
                other_zeros += zeros; other_params += total

            # N:M compliance check (semi-structured)
            if sparsity_type == SparsityType.SEMI_STRUCTURED and param.ndim >= 2:
                w = param.data
                # Reshape last dim into groups of m
                in_f = w.shape[-1]
                pad = (m - in_f % m) % m
                if pad:
                    import torch.nn.functional as F
                    w_p = F.pad(w, (0, pad))
                else:
                    w_p = w
                w_m = w_p.reshape(-1, m)
                nonzeros_per_block = (w_m != 0).sum(dim=1)
                nm_compliant_blocks += (nonzeros_per_block == n).sum().item()
                nm_total_blocks     += nonzeros_per_block.numel()

            # Structured pruning: detect fully-zero rows / cols
            if sparsity_type == SparsityType.STRUCTURED and param.ndim >= 2:
                row_zeros = (param.data.abs().sum(dim=1) == 0).sum().item()
                col_zeros = (param.data.abs().sum(dim=0) == 0).sum().item()
                rows_pruned += row_zeros
                cols_pruned += col_zeros

        global_sparsity = total_zeros / total_params if total_params > 0 else 0.0

        result["global"]                    = global_sparsity
        result["target_sparsity"]           = target_sparsity
        result["achieved_vs_target_delta"]  = global_sparsity - target_sparsity
        result["sparsity_attn"]             = attn_zeros / attn_params if attn_params > 0 else 0.0
        result["sparsity_mlp"]              = mlp_zeros / mlp_params if mlp_params > 0 else 0.0
        result["sparsity_other"]            = other_zeros / other_params if other_params > 0 else 0.0
        result["n_pruned_layers"]           = n_pruned_layers
        result["n_total_prunable_layers"]   = n_total_prunable
        result["compression_ratio"]         = total_params / (total_params - total_zeros) if (total_params - total_zeros) > 0 else float("inf")

        if sparsity_type == SparsityType.SEMI_STRUCTURED and nm_total_blocks > 0:
            result["nm_compliant_pct"] = nm_compliant_blocks / nm_total_blocks
        else:
            result["nm_compliant_pct"] = None

        if sparsity_type == SparsityType.STRUCTURED:
            result["rows_pruned"] = rows_pruned
            result["cols_pruned"] = cols_pruned
            effective_remaining = total_params - total_zeros
            result["effective_param_reduction_pct"] = (total_zeros / total_params) if total_params > 0 else 0.0
        else:
            result["rows_pruned"]               = None
            result["cols_pruned"]               = None
            result["effective_param_reduction_pct"] = None

        return result

    @staticmethod
    def _classify(name: str) -> str:
        name_lower = name.lower()
        for p in SparsityMetrics._ATTN_PATTERNS:
            if p in name_lower:
                return "attn"
        for p in SparsityMetrics._MLP_PATTERNS:
            if p in name_lower:
                return "mlp"
        return "other"
