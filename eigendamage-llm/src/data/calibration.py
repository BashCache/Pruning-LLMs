"""
calibration.py — C4 calibration data loading, exactly matching the SparseGPT/GPTQ protocol.

Protocol (logged for reproducibility):
  - Dataset:       allenai/c4 (en subset)
  - # sequences:   128
  - Seq length:    2048 tokens
  - Seed:          0  (matches SparseGPT paper's released code)
  - Cache:         calib_data.pt  (shared by ALL methods — critical for fair comparison)
"""

import os
import random

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

# ---------------------------------------------------------------------------
# Seed helper
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Set all RNG seeds for reproducibility."""
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# C4 calibration data loader (SparseGPT protocol)
# ---------------------------------------------------------------------------

def get_calibration_data(
    model_name: str,
    nsamples: int = 128,
    seqlen: int = 2048,
    seed: int = 0,
    cache_path: str = "calib_data.pt",
    cache_dir: str | None = None,
) -> list[torch.Tensor]:
    """
    Load (or cache) 128 calibration sequences from C4, exactly matching the
    SparseGPT protocol so all methods share identical calibration statistics.

    Args:
        model_name:  HuggingFace model identifier (used for tokenizer).
        nsamples:    Number of calibration sequences. Default 128.
        seqlen:      Sequence length in tokens. Default 2048.
        seed:        Random seed. Default 0 (matches SparseGPT paper).
        cache_path:  File path for the cached tokenized tensor.
        cache_dir:   Directory to cache downloaded HuggingFace models/datasets.

    Returns:
        List of `nsamples` LongTensors, each of shape [1, seqlen].
    """
    if os.path.exists(cache_path):
        print(f"[calibration] Loading cached calibration data from {cache_path}")
        data = torch.load(cache_path, weights_only=True)
        print(f"[calibration] Loaded {len(data)} sequences of length {data[0].shape[-1]}")
        return data

    print(f"[calibration] Downloading C4 (seed={seed}, nsamples={nsamples}, seqlen={seqlen})")
    set_seed(seed)

    # Load a single shard of C4 train (consistent with SparseGPT's implementation)
    traindata = load_dataset(
        "allenai/c4",
        data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
        split="train",
        cache_dir=cache_dir,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, cache_dir=cache_dir)

    sequences: list[torch.Tensor] = []
    while len(sequences) < nsamples:
        # Sample a random document; keep retrying until we find one long enough.
        i = random.randint(0, len(traindata) - 1)
        enc = tokenizer(traindata[i]["text"], return_tensors="pt")
        if enc.input_ids.shape[1] < seqlen + 1:
            continue
        # Random start within the document.
        start = random.randint(0, enc.input_ids.shape[1] - seqlen - 1)
        inp = enc.input_ids[:, start : start + seqlen]  # [1, seqlen]
        sequences.append(inp)

    print(f"[calibration] Saving {len(sequences)} sequences to {cache_path}")
    torch.save(sequences, cache_path)
    print(f"[calibration] Done. Seed={seed} logged for reproducibility.")
    return sequences
