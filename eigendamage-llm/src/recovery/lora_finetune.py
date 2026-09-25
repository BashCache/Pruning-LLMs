"""
lora_finetune.py — LoRA recovery fine-tuning after pruning.

Applied to both ours and baselines for fair comparison (identical setup):
  - LoRA rank: 8 or 16 (configurable)
  - Target modules: same layers that were pruned
  - Data: C4 subset (same across all methods — documented choice)
  - Steps: 500–2000 (configurable per experiment cell)

Also supports the ITERATIVE schedule (§5.6):
  prune → LoRA recovery → prune further → LoRA recovery again
  vs. one-shot pruning to final target.

This uses the PEFT (Parameter-Efficient Fine-Tuning) library for LoRA.
"""

from __future__ import annotations

import time
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset


def run_lora_recovery(
    model: nn.Module,
    calib_data: list[Tensor],
    lora_rank: int = 8,
    lora_alpha: int = 16,
    steps: int = 500,
    lr: float = 3e-4,
    target_modules: Optional[list[str]] = None,
    dev: str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    Apply LoRA fine-tuning to recover accuracy after pruning.

    Args:
        model:          Pruned LM model.
        calib_data:     Fine-tuning data (list of [1, seqlen] LongTensors).
                        We reuse calibration C4 data for recovery, as this is
                        identical across all methods and avoids a separate dataset.
        lora_rank:      LoRA rank (r). Default 8.
        lora_alpha:     LoRA alpha scaling. Default 16.
        steps:          Number of gradient steps.
        lr:             Learning rate.
        target_modules: Module name patterns for LoRA adapters (e.g., ["q_proj",
                        "v_proj"]). If None, defaults to all linear layer types
                        that were target-pruned.
        dev:            Device.
        verbose:        Logging.

    Returns:
        Dict with recovery_time_sec, final_loss, steps_completed.
    """
    try:
        from peft import get_peft_model, LoraConfig, TaskType
    except ImportError:
        raise ImportError(
            "peft is required for LoRA recovery. "
            "Install with: pip install peft"
        )

    start_time = time.time()

    # Default target modules (all linear layers that are typically pruned)
    if target_modules is None:
        target_modules = _detect_target_module_names(model)

    if verbose:
        print(f"[lora_recovery] Applying LoRA (r={lora_rank}, alpha={lora_alpha}) "
              f"to: {target_modules}")
        print(f"[lora_recovery] Steps: {steps}, LR: {lr}")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model = model.to(dev)

    if verbose:
        model.print_trainable_parameters()

    # Build simple dataloader from calibration data
    # Concatenate all calibration sequences
    all_ids = torch.cat([seq.squeeze(0) for seq in calib_data], dim=0)
    # Create overlapping chunks for next-token prediction
    seqlen = calib_data[0].shape[-1]
    n_chunks = len(all_ids) // seqlen
    chunks = all_ids[:n_chunks * seqlen].view(n_chunks, seqlen)
    dataset = TensorDataset(chunks)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    optimizer = AdamW(model.parameters(), lr=lr)
    model.train()

    step = 0
    total_loss = 0.0
    data_iter = iter(loader)

    while step < steps:
        try:
            (batch,) = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            (batch,) = next(data_iter)

        batch = batch.to(dev)
        labels = batch.clone()
        labels[:, :-1] = -100  # Only predict last token per step (lightweight)

        outputs = model(input_ids=batch, labels=batch)
        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        step += 1

        if verbose and step % 100 == 0:
            avg_loss = total_loss / step
            print(f"  [lora_recovery] Step {step}/{steps}, avg_loss={avg_loss:.4f}")

    elapsed = time.time() - start_time
    avg_loss = total_loss / max(step, 1)

    if verbose:
        print(f"[lora_recovery] Done. Steps={step}, Avg loss={avg_loss:.4f}, "
              f"Time={elapsed:.1f}s")

    # Merge LoRA weights back into base model
    if verbose:
        print("[lora_recovery] Merging LoRA adapters into base model...")
    model = model.merge_and_unload()

    return {
        "recovery_time_sec": elapsed,
        "final_avg_loss": avg_loss,
        "steps_completed": step,
    }


def run_iterative_prune_recover(
    model: nn.Module,
    calib_data: list[Tensor],
    pruning_fn,
    final_sparsity: float,
    n_stages: int = 2,
    lora_rank: int = 8,
    recovery_steps: int = 300,
    dev: str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    Iterative pruning + recovery schedule:
      prune → recover → prune further → recover again.

    Compares against one-shot pruning to final target (done separately
    by calling the pruning function once then run_lora_recovery).

    Args:
        model:           LM model.
        calib_data:      Calibration + recovery data.
        pruning_fn:      Callable(model, sparsity) → metrics_dict.
        final_sparsity:  Target sparsity after all stages.
        n_stages:        Number of prune-recover cycles.
        lora_rank:       LoRA rank for each recovery.
        recovery_steps:  Steps per recovery stage.
        dev:             Device.
        verbose:         Logging.

    Returns:
        Combined metrics dict.
    """
    # Compute per-stage sparsity (linear schedule)
    stage_sparsities = [
        final_sparsity * (i + 1) / n_stages
        for i in range(n_stages)
    ]
    # Convert cumulative to per-stage: if model is already at s_prev sparsity,
    # the incremental sparsity needed for remaining weights is:
    #   s_stage = (s_target - s_prev) / (1 - s_prev)
    incremental_sparsities = []
    s_prev = 0.0
    for s_target in stage_sparsities:
        if s_prev < 1.0:
            s_inc = (s_target - s_prev) / (1.0 - s_prev)
        else:
            s_inc = 0.0
        incremental_sparsities.append(s_inc)
        s_prev = s_target

    all_metrics = {"stages": []}

    for stage_idx, s_inc in enumerate(incremental_sparsities):
        if verbose:
            print(f"\n[iterative] Stage {stage_idx+1}/{n_stages}: "
                  f"incremental sparsity={s_inc:.2%}")

        # Prune
        prune_metrics = pruning_fn(model, s_inc)

        # Recover
        recover_metrics = run_lora_recovery(
            model, calib_data,
            lora_rank=lora_rank,
            steps=recovery_steps,
            dev=dev,
            verbose=verbose,
        )

        all_metrics["stages"].append({
            "stage": stage_idx + 1,
            "incremental_sparsity": s_inc,
            "cumulative_sparsity": stage_sparsities[stage_idx],
            **prune_metrics,
            **recover_metrics,
        })

    return all_metrics


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _detect_target_module_names(model: nn.Module) -> list[str]:
    """
    Auto-detect the names of linear projection modules for LoRA targeting.
    Returns a list of name patterns that cover the target pruned layers.
    """
    from transformers import LlamaForCausalLM, OPTForCausalLM

    try:
        from transformers import GPTNeoXForCausalLM
        _has_neox = True
    except ImportError:
        _has_neox = False

    if isinstance(model, LlamaForCausalLM):
        return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    elif isinstance(model, OPTForCausalLM):
        return ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
    elif _has_neox and isinstance(model, GPTNeoXForCausalLM):
        return ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]
    else:
        # Fallback: detect all Linear layers by inspecting named modules
        names = set()
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and "lm_head" not in name and "embed" not in name:
                # Get the last component of the name (e.g., "q_proj" from "model.layers.0.self_attn.q_proj")
                names.add(name.split(".")[-1])
        return list(names)
