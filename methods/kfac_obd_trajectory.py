"""
Trajectory-following K-FAC OBD pruner for discrete diffusion LMs (LLaDA).

Extends KFACOBDDiffusionPruner with a trajectory-following collect() method
that mirrors the actual inference denoising process instead of using
independent noise sampling (teacher forcing).

Key difference from kfac_obd_diffusion
───────────────────────────────────────
Parent (kfac_obd_diffusion):
    For each batch × each timestep, INDEPENDENTLY corrupt clean text at ratio
    r(t) and collect K-FAC stats. The model always sees real data re-corrupted
    from scratch ("teacher forcing").

This class (kfac_obd_trajectory):
    For each batch, walk the DENOISING TRAJECTORY from t=T → t=1:
      1. Start with a fully-masked sequence.
      2. At each timestep t: run forward+backward to collect K-FAC stats,
         with the model's input being the current trajectory state.
      3. Use the model's most-confident predictions to partially unmask the
         sequence, advancing it to the next (less noisy) state.
    The model therefore sees its own progressively-denoised predictions at each
    step, matching the distribution it encounters during actual inference.

Usage
─────
Add --method kfac_obd_trajectory to your run_diffusion.py invocation, e.g.:

    CUDA_VISIBLE_DEVICES=0 python3 run_diffusion.py \\
        --method kfac_obd_trajectory \\
        --model GSAI-ML/LLaDA-8B-Instruct \\
        ... (same args as kfac_obd_diffusion)
"""

from __future__ import annotations

import logging
from typing import List

import torch
import torch.nn.functional as F
from tqdm import tqdm

from core.registry import registry
from data.diffusion_calibration import masking_ratio
from methods.kfac_obd_diffusion import KFACOBDDiffusionPruner

logger = logging.getLogger(__name__)


# ======================================================================== #
#  Trajectory helpers                                                        #
# ======================================================================== #

def _unmask_to_ratio(
    current_ids   : torch.Tensor,   # (B, L)  current (partially masked) sequence
    mask_token_id : int,
    logits        : torch.Tensor,   # (B, L, V)  model's output logits (detached)
    next_ratio    : float,          # target masking ratio after this step
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Advance the denoising trajectory from the current noise level toward
    `next_ratio` masking.

    Among all currently-masked positions, we commit the model's argmax
    predictions at the positions where it is most confident (highest
    max-probability), unmasking enough tokens to reach `next_ratio * L`
    remaining masked positions.

    Parameters
    ----------
    current_ids   : (B, L)  current token sequence – some positions are [MASK]
    mask_token_id : id of the [MASK] special token
    logits        : (B, L, V)  model's raw output logits (must be detached)
    next_ratio    : fraction of tokens that should remain masked after this step

    Returns
    -------
    new_ids  : (B, L)  updated sequence with some positions filled in
    new_mask : (B, L)  bool tensor, True = still masked
    """
    B, L = current_ids.shape
    new_ids = current_ids.clone()
    target_num_masked = max(0, int(round(next_ratio * L)))

    # Probabilities and greedy predictions (no gradient needed here)
    probs       = logits.float().softmax(dim=-1)   # (B, L, V)
    predictions = logits.argmax(dim=-1)             # (B, L)

    for b in range(B):
        masked_pos  = (current_ids[b] == mask_token_id).nonzero(as_tuple=True)[0]
        n_masked    = masked_pos.numel()
        n_to_unmask = max(0, n_masked - target_num_masked)

        if n_to_unmask > 0:
            # Confidence = max probability at each currently-masked position
            confidence = probs[b, masked_pos].max(dim=-1).values   # (n_masked,)
            top_k      = min(n_to_unmask, n_masked)
            _, top_idx = confidence.topk(top_k)
            pos_to_unmask = masked_pos[top_idx]

            # Fill in model's greedy prediction
            new_ids[b, pos_to_unmask] = predictions[b, pos_to_unmask]

    new_mask = (new_ids == mask_token_id)
    return new_ids, new_mask


# ======================================================================== #
#  Trajectory pruner                                                         #
# ======================================================================== #

@registry.register("kfac_obd_trajectory")
class KFACOBDTrajectoryPruner(KFACOBDDiffusionPruner):
    """
    Trajectory-following variant of KFACOBDDiffusionPruner.

    Inherits all scoring, pruning, and cleanup logic from the parent class.
    Only the collect() method is overridden to follow the inference trajectory
    instead of independently re-corrupting clean text at each timestep.

    This means the model INPUT at each step is the model's own partially
    denoised output from the previous step, not fresh noise applied to
    ground-truth text.  The loss target is always the original clean text.
    """

    # ------------------------------------------------------------------ #
    #  Step 2 – Collect  (trajectory-following override)                  #
    # ------------------------------------------------------------------ #
    def collect(self, calibration_loader) -> None:
        """
        Trajectory-following K-FAC collection.

        For each batch:
          1.  Initialise: fully-masked token sequence (t = T, 100% masked).
          2.  Walk timesteps in DESCENDING order (high noise -> low noise).
          3.  At each step t:
                a. Run forward + backward with the current trajectory state
                   as input; loss is cross-entropy against clean ground truth.
                b. K-FAC hooks accumulate activation / gradient statistics.
                c. Use the model's logits to unmask the most-confident
                   tokens, advancing to the masking ratio of the next step.
          4.  After all batches, finalise and store the K-FAC statistics.
        """
        logger.info("  [KFACOBDTraj] Starting trajectory-following K-FAC collection ...")
        assert self._collector is not None, "Call prepare() before collect()."

        self.model.train()

        # Timesteps in descending order to follow the inference direction
        timesteps_desc: List[int] = sorted(self._timestep_list, reverse=True)
        logger.info(
            f"  [KFACOBDTraj] Denoising trajectory "
            f"(T={self.total_timesteps}, n={len(timesteps_desc)}): "
            f"{timesteps_desc}"
        )

        total_batches = 0

        with self._collector.active():
            pbar = tqdm(
                calibration_loader,
                desc="[KFACOBDTraj] Collecting",
                dynamic_ncols=True,
            )

            for batch in pbar:
                # ── Unpack batch ─────────────────────────────────── #
                if isinstance(batch, dict):
                    clean_ids = batch["input_ids"]
                else:
                    clean_ids = batch

                clean_ids = clean_ids.to(self.device)    # (B, L)
                B, L      = clean_ids.shape

                # ── Initialise trajectory: all tokens masked ──────── #
                current_ids  = torch.full_like(clean_ids, self.mask_token_id)
                current_mask = torch.ones(B, L, dtype=torch.bool, device=self.device)

                # ── Walk trajectory: T → 1 ────────────────────────── #
                for step_idx, t_val in enumerate(timesteps_desc):
                    t_val = int(t_val)
                    self._collector.set_timestep(t_val)

                    try:
                        # Forward pass with hooks active
                        out    = self.model(current_ids)
                        logits = out.logits if hasattr(out, "logits") else out   # (B, L, V)

                        V            = logits.shape[-1]
                        logits_flat  = logits.reshape(B * L, V)
                        targets_flat = clean_ids.reshape(B * L)

                        # Compute loss only over currently-masked positions
                        # (mirrors the diffusion training objective)
                        if current_mask.sum() > 0:
                            mask_flat = current_mask.reshape(B * L)
                            loss = F.cross_entropy(
                                logits_flat[mask_flat],
                                targets_flat[mask_flat],
                                reduction="mean",
                            )
                        else:
                            # Nothing left masked – compute full-sequence loss as fallback
                            loss = F.cross_entropy(logits_flat, targets_flat, reduction="mean")

                        # Backward pass – K-FAC hooks accumulate gradient stats
                        loss.backward()
                        self._collector.snapshot(t_val)
                        self.model.zero_grad(set_to_none=True)

                        # ── Advance trajectory: partially unmask ──── #
                        # Determine target masking ratio for the next step
                        if step_idx + 1 < len(timesteps_desc):
                            next_t     = timesteps_desc[step_idx + 1]
                            next_ratio = masking_ratio(
                                next_t,
                                self.total_timesteps,
                                self.mask_schedule,
                            )
                        else:
                            next_ratio = 0.0  # Last step: fully unmasked

                        current_ids, current_mask = _unmask_to_ratio(
                            current_ids   = current_ids,
                            mask_token_id = self.mask_token_id,
                            logits        = logits.detach(),  # no gradient through trajectory update
                            next_ratio    = next_ratio,
                        )

                    except Exception as exc:
                        logger.warning(
                            f"  [KFACOBDTraj] Error at t={t_val}: {exc}. Skipping timestep."
                        )
                        self.model.zero_grad(set_to_none=True)
                        continue

                total_batches += 1
                pbar.set_postfix({"batches": total_batches})

        # ── Finalise K-FAC store ──────────────────────────────────────── #
        self._kfac_store = self._collector.get_all()
        n_layer_ts = sum(len(ts) for ts in self._kfac_store.values())
        logger.info(
            f"  [KFACOBDTraj] Collection complete. "
            f"(layer x timestep) entries: {n_layer_ts}"
        )

        # Size estimate
        total_bytes = 0
        for ts_dict in self._kfac_store.values():
            for mode_dict in ts_dict.values():
                for t in mode_dict.values():
                    if t is not None:
                        total_bytes += t.element_size() * t.nelement()
        logger.info(
            f"  [KFACOBDTraj] _kfac_store memory footprint: "
            f"{total_bytes / (1024**2):.2f} MB"
        )

        # Persist to disk before pruning
        save_path = "kfac_store_trajectory_backup.pt"
        torch.save(self._kfac_store, save_path)
        logger.info(f"  [KFACOBDTraj] Saved _kfac_store to {save_path}")
