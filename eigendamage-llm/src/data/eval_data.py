"""
eval_data.py — Evaluation dataset loaders for perplexity evaluation.

Datasets:
  - WikiText2 (test split)
  - PTB / Penn Treebank (test split)
  - C4 held-out (disjoint from calibration sequences)

NOTE: C4 eval sequences are sampled from the validation shard, which is DISJOINT
from the training shard used in calibration.py — critical for unbiased evaluation.
"""

import random

import torch
from datasets import load_dataset
from transformers import AutoTokenizer


# ---------------------------------------------------------------------------
# WikiText2
# ---------------------------------------------------------------------------

def get_wikitext2_eval(
    model_name: str,
    seqlen: int = 2048,
    cache_dir: str | None = None,
) -> torch.Tensor:
    """
    Load WikiText2 test set, tokenize, and return a flat tensor of all token ids.
    Uses the standard SparseGPT/Wanda sliding-window eval protocol.

    Args:
        model_name: HuggingFace model identifier for tokenizer.
        seqlen:     Sequence length (used for chunk-based PPL in perplexity.py).
        cache_dir:  Directory to cache downloaded HuggingFace models/datasets.

    Returns:
        LongTensor of shape [1, total_tokens].
    """
    testdata = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, cache_dir=cache_dir)

    testenc = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt")
    return testenc.input_ids  # [1, N]


# ---------------------------------------------------------------------------
# Penn Treebank (PTB)
# ---------------------------------------------------------------------------

def get_ptb_eval(
    model_name: str,
    seqlen: int = 2048,
    cache_dir: str | None = None,
) -> torch.Tensor:
    """
    Load PTB test set (standard Penn Treebank test split).

    Args:
        model_name: HuggingFace model identifier for tokenizer.
        seqlen:     Sequence length.
        cache_dir:  Directory to cache downloaded HuggingFace models/datasets.

    Returns:
        LongTensor of shape [1, total_tokens].
    """
    testdata = load_dataset(
        "text",
        data_files={"test": "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt"},
        split="test",
        cache_dir=cache_dir,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, cache_dir=cache_dir)

    testenc = tokenizer(" ".join(testdata["text"]), return_tensors="pt")
    return testenc.input_ids  # [1, N]


# ---------------------------------------------------------------------------
# C4 held-out (disjoint from calibration)
# ---------------------------------------------------------------------------

def get_c4_eval(
    model_name: str,
    nsamples: int = 256,
    seqlen: int = 2048,
    seed: int = 42,
    cache_dir: str | None = None,
) -> torch.Tensor:
    """
    Load a held-out C4 eval split, DISJOINT from the calibration set.

    We use the C4 *validation* shard (en/c4-validation.00000-of-00008.json.gz),
    while calibration uses a *train* shard — there is no overlap.

    Args:
        model_name: HuggingFace model identifier for tokenizer.
        nsamples:   Number of sequences to concatenate for eval.
        seqlen:     Sequence length per chunk.
        seed:       Sampling seed (different from calibration seed=0).
        cache_dir:  Directory to cache downloaded HuggingFace models/datasets.

    Returns:
        LongTensor of shape [1, nsamples * seqlen].
    """
    random.seed(seed)
    valdata = load_dataset(
        "allenai/c4",
        data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
        split="validation",
        cache_dir=cache_dir,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, cache_dir=cache_dir)

    # Concatenate enough validation text to fill nsamples * seqlen tokens.
    val_texts = []
    for i in random.sample(range(len(valdata)), min(nsamples * 4, len(valdata))):
        val_texts.append(valdata[i]["text"])

    valenc = tokenizer(" ".join(val_texts), return_tensors="pt")
    max_tokens = nsamples * seqlen
    return valenc.input_ids[:, :max_tokens]  # [1, nsamples*seqlen]
