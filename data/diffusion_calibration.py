"""
Calibration data utilities for LLaDA and other discrete diffusion
language models.

Discrete diffusion corruption
──────────────────────────────
At each timestep t ∈ {1, …, T}, a fraction r(t) of the input tokens
are replaced with a special [MASK] token.  The model is trained to
predict the original tokens at the masked positions.

Masking ratio schedules
───────────────────────
linear    : r(t) = t / T
cosine    : r(t) = 1 - cos(π/2 · t/T)
sqrt      : r(t) = sqrt(t / T)

The masking ratio is the discrete analogue of the noise level α̅(t)
in continuous diffusion.

Timestep schedules
──────────────────
Same as before: uniform / log / quadratic over {1, …, T}.
"""

import logging
import math
import random
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)

# ======================================================================== #
#  Timestep schedule                                                         #
# ======================================================================== #

def get_timestep_schedule(
    total_timesteps : int = 1000,
    num_timesteps   : int = 32,
    strategy        : str = "uniform",
) -> List[int]:
    """
    Return num_timesteps denoising timesteps to use during calibration.

    Parameters
    ----------
    total_timesteps : T in the diffusion process (e.g. 1000)
    num_timesteps   : how many timesteps to sample for calibration
    strategy        : 'uniform' | 'log' | 'quadratic'

    Returns
    -------
    Sorted list of integer timestep values in [1, T].
    """
    T = total_timesteps
    n = num_timesteps

    if strategy == "uniform":
        step = max(1, T // n)
        ts   = list(range(step, T + 1, step))[:n]

    elif strategy == "log":
        ts = [
            int(round(math.exp(math.log(T) * i / max(n - 1, 1))))
            for i in range(n)
        ]
        ts = sorted(set(max(1, t) for t in ts))[:n]

    elif strategy == "quadratic":
        ts = [
            int(round((i / max(n - 1, 1)) ** 2 * T))
            for i in range(n)
        ]
        ts = sorted(set(max(1, t) for t in ts))[:n]

    else:
        raise ValueError(
            f"Unknown timestep strategy '{strategy}'. "
            "Choose: uniform | log | quadratic"
        )

    logger.info(f"Timestep schedule ({strategy}, T={T}, n={n}): {ts}")
    return ts


# ======================================================================== #
#  Masking ratio schedule                                                    #
# ======================================================================== #

def masking_ratio(
    t               : int,
    total_timesteps : int  = 1000,
    schedule        : str  = "linear",
) -> float:
    """
    Fraction of tokens to mask at timestep t.

    Schedules
    ---------
    linear   : r(t) = t / T                     (default for LLaDA)
    cosine   : r(t) = 1 - cos(π/2 · t/T)
    sqrt     : r(t) = sqrt(t / T)

    At t=0  : r=0   (no masking, clean sequence)
    At t=T  : r=1   (fully masked)
    """
    ratio = t / total_timesteps

    if schedule == "linear":
        return ratio
    elif schedule == "cosine":
        return 1.0 - math.cos(math.pi / 2.0 * ratio)
    elif schedule == "sqrt":
        return math.sqrt(ratio)
    else:
        raise ValueError(
            f"Unknown mask schedule '{schedule}'. "
            "Choose: linear | cosine | sqrt"
        )


# ======================================================================== #
#  Token masking                                                             #
# ======================================================================== #

def mask_tokens(
    input_ids       : torch.Tensor,    # (B, L)
    mask_token_id   : int,
    t               : int,
    total_timesteps : int  = 1000,
    mask_schedule   : str  = "linear",
    seed            : Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Corrupt input_ids by masking a fraction r(t) of tokens.

    Parameters
    ----------
    input_ids       : clean token ids  (B, L)
    mask_token_id   : id of [MASK] token in tokenizer vocabulary
    t               : current diffusion timestep
    total_timesteps : T
    mask_schedule   : masking ratio schedule name
    seed            : optional RNG seed for reproducibility

    Returns
    -------
    masked_ids      : corrupted token ids  (B, L)
    mask            : boolean tensor (B, L), True where token is masked
    """
    if seed is not None:
        generator = torch.Generator(device=input_ids.device)
        generator.manual_seed(seed + t)
    else:
        generator = None

    r    = masking_ratio(t, total_timesteps, mask_schedule)
    # Sample mask: each token is masked independently with probability r
    rand = torch.rand(
        input_ids.shape,
        device   = input_ids.device,
        generator= generator,
    )
    mask       = rand < r                               # (B, L)  bool
    masked_ids = input_ids.clone()
    masked_ids[mask] = mask_token_id

    return masked_ids, mask


# ======================================================================== #
#  Dataset & Wrappers                                                        #
# ======================================================================== #

class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids


class TokenDataset(Dataset):
    """
    Holds a list of token samples (e.g. (inp, tar) tuples or tensor ids).
    Squeezes any extra dimension so DataLoader batches them to [batch_size, seq_len].
    No masking is applied here – masking is done dynamically inside
    the pruner at each timestep.
    """

    def __init__(self, samples: List[Any]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.samples[idx]
        if isinstance(item, (tuple, list)):
            inp, tar = item
            return {
                "input_ids": inp.squeeze(0) if isinstance(inp, torch.Tensor) and inp.dim() > 1 else inp,
                "labels"   : tar.squeeze(0) if isinstance(tar, torch.Tensor) and tar.dim() > 1 else tar,
            }
        ids = item.squeeze(0) if isinstance(item, torch.Tensor) and item.dim() > 1 else item
        return {
            "input_ids": ids,
            "labels"   : ids,
        }


TokenizedDataset = TokenDataset


# ======================================================================== #
#  Text corpus loaders                                                       #
# ======================================================================== #

def _load_wikitext2(num_samples: int, seq_len: int, tokenizer, seed: int):
    # Load train and test datasets
    traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    trainloader = []
    if num_samples > 0:
        buffer = []
        for text in traindata['text']:
            if text.strip():
                buffer.extend(tokenizer.encode(text, add_special_tokens=False))
        train_tensor = torch.tensor(buffer, dtype=torch.long)
        
        rng = random.Random(seed)
        for _ in range(num_samples):
            if len(train_tensor) <= seq_len + 1:
                break
            i = rng.randint(0, len(train_tensor) - seq_len - 1)
            j = i + seq_len
            inp = train_tensor[i:j].unsqueeze(0)
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))

    test_buffer = []
    for text in testdata['text']:
        if text.strip():
            test_buffer.extend(tokenizer.encode(text, add_special_tokens=False))
    testenc = TokenizerWrapper(torch.tensor(test_buffer, dtype=torch.long).unsqueeze(0))

    return trainloader, testenc


def _load_c4(num_samples: int, seq_len: int, tokenizer, seed: int):
    # Stream train and validation datasets to prevent OOM
    rng = random.Random(seed)
    trainloader = []
    
    if num_samples > 0:
        traindata = load_dataset(
            'json', 
            data_files={'train': 'hf://datasets/allenai/c4/en/c4-train.00000-of-01024.json.gz'}, 
            split='train',
            streaming=True,
        )
        buffer = []
        for item in traindata:
            tokens = tokenizer.encode(item['text'], add_special_tokens=False)
            buffer.extend(tokens)
            while len(buffer) >= seq_len + 1:
                chunk = torch.tensor(buffer[:seq_len], dtype=torch.long).unsqueeze(0)
                tar = chunk.clone()
                tar[:, :-1] = -100
                trainloader.append((chunk, tar))
                buffer = buffer[seq_len:]
                if len(trainloader) >= num_samples:
                    break
            if len(trainloader) >= num_samples:
                break
        rng.shuffle(trainloader)
        trainloader = trainloader[:num_samples]

    valdata = load_dataset(
        'json', 
        data_files={'validation': 'hf://datasets/allenai/c4/en/c4-validation.00000-of-00008.json.gz'}, 
        split='validation',
        streaming=True,
    )
    val_tokens = []
    max_val_tokens = 256 * seq_len
    for item in valdata:
        tokens = tokenizer.encode(item['text'], add_special_tokens=False)
        val_tokens.extend(tokens)
        if len(val_tokens) >= max_val_tokens:
            break

    valenc = TokenizerWrapper(torch.tensor(val_tokens[:max_val_tokens], dtype=torch.long).unsqueeze(0))
    return trainloader, valenc


# ======================================================================== #
#  Registry                                                                  #
# ======================================================================== #

_LOADERS = {
    "c4"          : _load_c4,
    "wikitext2"   : _load_wikitext2
}


# ======================================================================== #
#  Public API                                                                #
# ======================================================================== #

def get_diffusion_calibration_loader(
    dataset_name : str       = "c4",
    num_samples  : int       = 128,
    seq_len      : int       = 128,
    batch_size   : int       = 4,
    seed         : int       = 42,
    tokenizer                = None,
) -> DataLoader:
    """
    Returns a DataLoader of clean token tensors (no masking applied yet).
    Masking is applied per-timestep inside the pruner.
    """
    if tokenizer is None:
        raise ValueError("tokenizer must be provided.")

    loader_fn = _LOADERS.get(dataset_name)
    if loader_fn is None:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Available: {list(_LOADERS.keys())}"
        )

    logger.info(
        f"Loading diffusion calibration data | "
        f"dataset={dataset_name} | n={num_samples} | seq_len={seq_len}"
    )
    train_samples, _ = loader_fn(num_samples, seq_len, tokenizer, seed)

    if not train_samples:
        raise RuntimeError(
            f"No calibration samples loaded from '{dataset_name}'."
        )

    logger.info(f"  Calibration samples: {len(train_samples)}")
    return DataLoader(
        TokenDataset(train_samples),
        batch_size = batch_size,
        shuffle    = False,
    )


def get_eval_samples(
    dataset_name : str,
    seq_len      : int,
    tokenizer,
    seed         : int = 42,
    n            : int = 64,
) -> List[torch.Tensor]:
    """Return test-split token tensors for perplexity evaluation."""
    loader_fn = _LOADERS.get(dataset_name)
    if loader_fn is None:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Available: {list(_LOADERS.keys())}"
        )
    _, test = loader_fn(n, seq_len, tokenizer, seed)
    return test


def get_mask_token_id(tokenizer) -> int:
    """
    Resolve the [MASK] token id from any tokenizer.

    LLaDA uses a dedicated mask token.  Falls back to common alternatives.
    """
    # LLaDA / MDM style
    for attr in ["mask_token_id", "mask_token"]:
        val = getattr(tokenizer, attr, None)
        if val is not None:
            if hasattr(val, "id"):          # tokenizer.mask_token is a string
                return val.id
            if isinstance(val, int):
                return val

    # Try vocab lookup
    for candidate in ["[MASK]", "<mask>", "<MASK>"]:
        tid = tokenizer.convert_tokens_to_ids(candidate)
        if tid != tokenizer.unk_token_id:
            return tid

    raise RuntimeError(
        "Could not resolve [MASK] token id from tokenizer. "
        "Set tokenizer.mask_token_id explicitly."
    )