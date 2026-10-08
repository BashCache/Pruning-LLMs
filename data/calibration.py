import logging
import random
from typing import List, Tuple, Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from config.base_config import CalibrationConfig

logger = logging.getLogger(__name__)

# Set seed for reproducibility
def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    random.seed(seed)

class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids

class TokenizedDataset(Dataset):
    def __init__(self, samples: List[Tuple[torch.Tensor, torch.Tensor]]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        inp, tar = self.samples[idx]
        # The tensors inp and tar are currently shaped [1, seq_len]
        # We squeeze the first dimension so DataLoader can batch them to [batch_size, seq_len]
        return {"input_ids": inp.squeeze(0), "labels": tar.squeeze(0)}

def _load_wikitext2(num_samples: int, seq_len: int, tokenizer, seed: int):
    # Load train and test datasets
    traindata = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='train')
    testdata = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')

    # Encode datasets
    trainenc = tokenizer(" ".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    # Generate samples from training set
    random.seed(seed)
    trainloader = []
    for _ in range(num_samples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seq_len - 1)
        j = i + seq_len
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
        
    return trainloader, testenc

def _load_c4(num_samples: int, seq_len: int, tokenizer, seed: int):
    # Load train and validation datasets
    traindata = load_dataset(
        'json', 
        data_files={'train': 'hf://datasets/allenai/c4/en/c4-train.00000-of-01024.json.gz'}, 
        split='train'
    )
    valdata = load_dataset(
        'json', 
        data_files={'validation': 'hf://datasets/allenai/c4/en/c4-validation.00000-of-00008.json.gz'}, 
        split='validation'
    )

    # Generate samples from training set
    random.seed(seed)
    trainloader = []
    for _ in range(num_samples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] > seq_len:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seq_len - 1)
        j = i + seq_len
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    # Prepare validation dataset
    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
    valenc = valenc.input_ids[:, :(256 * seq_len)]
    valenc = TokenizerWrapper(valenc)

    return trainloader, valenc

_LOADERS = {
    "c4"        : _load_c4,
    "wikitext2" : _load_wikitext2,
}

def get_calibration_loader(
    config   : CalibrationConfig,
    tokenizer,
) -> Tuple[DataLoader, Any]:
    logger.info(
        f"Loading calibration data: dataset={config.dataset}, "
        f"n={config.num_samples}, seq_len={config.seq_len}"
    )
    loader_fn = _LOADERS.get(config.dataset)
    if loader_fn is None:
        raise ValueError(
            f"Unknown calibration dataset '{config.dataset}'. "
            f"Available: {list(_LOADERS.keys())}"
        )

    samples, testenc = loader_fn(config.num_samples, config.seq_len, tokenizer, config.seed)
    dataset = TokenizedDataset(samples)
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=False), testenc