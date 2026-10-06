"""
LoRA Fine-tuning script for Pruned / Base LLaDA Diffusion Language Models.

Supports:
- Fine-tuning on a subset of C4, a subset of WikiText-2, or a balanced mixture of both.
- Discrete diffusion training objective (loss evaluated strictly on [MASK] tokens).
- Dynamic timestep sampling (t ~ U(1, T)) and customizable masking schedules (linear, cosine, sqrt).
- PEFT LoRA parameter-efficient fine-tuning with configurable target modules and rank.
- Mixed precision (bfloat16 / fp16), gradient accumulation, cosine LR scheduling with warmup.
- Validation evaluation and saving adapter checkpoints or merged model weights.
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
import math
import time
import json
import random
import logging
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from datasets import load_dataset
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    get_cosine_schedule_with_warmup,
    set_seed,
)
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

from transformers import BitsAndBytesConfig
from safetensors import safe_open
from bitsandbytes.optim import PagedAdamW8bit

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def _llada_compat_patches(model_path: str) -> None:
    """Apply compatibility shims for LLaDA dynamic modeling code."""
    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        def _get_tied_keys(self):
            val = getattr(self, "_all_tied_weights_keys", None)
            if val is None:
                val = getattr(self, "_tied_weights_keys", {})
            return val if isinstance(val, dict) else {}

        def _set_tied_keys(self, value):
            self._all_tied_weights_keys = value

        PreTrainedModel.all_tied_weights_keys = property(_get_tied_keys, _set_tied_keys)
    try:
        cfg = None
        class_ref = "modeling_llada.LLaDAModelLM"
        try:
            cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
            if hasattr(cfg, "auto_map") and "AutoModelForCausalLM" in cfg.auto_map:
                class_ref = cfg.auto_map["AutoModelForCausalLM"]
        except Exception:
            pass

        model_cls = get_class_from_dynamic_module(class_ref, model_path)
        if model_cls is not None:
            if hasattr(model_cls, "tie_weights"):
                orig = model_cls.tie_weights
                def _safe_tie(self, *a, **kw):
                    try:
                        return orig(self, *a, **kw)
                    except TypeError:
                        return orig(self)
                model_cls.tie_weights = _safe_tie

            # Gradient checkpointing shims for LLaDA
            model_cls.supports_gradient_checkpointing = True

            def _gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
                self.gradient_checkpointing = True
                try:
                    strat_cls = get_class_from_dynamic_module("configuration_llada.ActivationCheckpointingStrategy", model_path)
                    strategy = strat_cls.whole_layer if strat_cls is not None else "whole_layer"
                except Exception:
                    strategy = "whole_layer"
                if hasattr(self, "model") and hasattr(self.model, "set_activation_checkpointing"):
                    self.model.set_activation_checkpointing(strategy)

            def _gradient_checkpointing_disable(self):
                self.gradient_checkpointing = False
                if hasattr(self, "model") and hasattr(self.model, "set_activation_checkpointing"):
                    self.model.set_activation_checkpointing(None)

            model_cls.gradient_checkpointing_enable = _gradient_checkpointing_enable
            model_cls.gradient_checkpointing_disable = _gradient_checkpointing_disable

            # ── Support heterogeneous per-layer pruned intermediate sizes ── #
            layer_hidden_sizes = {}
            if cfg is not None and hasattr(cfg, "mlp_hidden_sizes") and cfg.mlp_hidden_sizes:
                if isinstance(cfg.mlp_hidden_sizes, dict):
                    layer_hidden_sizes = {int(k): int(v) for k, v in cfg.mlp_hidden_sizes.items()}
                elif isinstance(cfg.mlp_hidden_sizes, list):
                    layer_hidden_sizes = {i: int(v) for i, v in enumerate(cfg.mlp_hidden_sizes)}

            # Fallback: inspect actual tensor shapes in model.safetensors if available
            if not layer_hidden_sizes and os.path.isdir(model_path):
                st_path = os.path.join(model_path, "model.safetensors")
                if os.path.isfile(st_path) and safe_open is not None:
                    try:
                        with safe_open(st_path, framework="pt") as sf:
                            for k in sf.keys():
                                if ".ff_out.weight" in k:
                                    parts = k.split(".")
                                    if "blocks" in parts:
                                        b_idx = int(parts[parts.index("blocks") + 1])
                                        layer_hidden_sizes[b_idx] = sf.get_tensor(k).shape[1]
                    except Exception as exc:
                        logger.debug(f"Could not inspect safetensors for layer hidden sizes: {exc}")

            if layer_hidden_sizes:
                mod = sys.modules[model_cls.__module__]
                LLaDABlock = getattr(mod, "LLaDABlock", None)
                LLaDALlamaBlock = getattr(mod, "LLaDALlamaBlock", None)

                if LLaDABlock is not None and not getattr(LLaDABlock, "_heterogeneous_patched", False):
                    orig_block_init = LLaDABlock.__init__
                    def _patched_block_init(self, layer_id, c, cache):
                        orig_block_init(self, layer_id, c, cache)
                        if layer_id in layer_hidden_sizes:
                            self.hidden_size = layer_hidden_sizes[layer_id]
                            if hasattr(self, "ff_out") and isinstance(self.ff_out, torch.nn.Linear):
                                self.ff_out = torch.nn.Linear(
                                    int(self.act.output_multiplier * self.hidden_size),
                                    c.d_model,
                                    bias=c.include_bias,
                                    device=c.init_device,
                                )
                    LLaDABlock.__init__ = _patched_block_init
                    LLaDABlock._heterogeneous_patched = True

                if LLaDALlamaBlock is not None and not getattr(LLaDALlamaBlock, "_heterogeneous_patched", False):
                    orig_llama_init = LLaDALlamaBlock.__init__
                    def _patched_llama_init(self, layer_id, c, cache):
                        orig_llama_init(self, layer_id, c, cache)
                        if layer_id in layer_hidden_sizes:
                            h = layer_hidden_sizes[layer_id]
                            self.hidden_size = h
                            self.ff_proj = torch.nn.Linear(c.d_model, h, bias=c.include_bias, device=c.init_device)
                            self.up_proj = torch.nn.Linear(c.d_model, h, bias=c.include_bias, device=c.init_device)
                            self.ff_out = torch.nn.Linear(
                                int(self.act.output_multiplier * h),
                                c.d_model,
                                bias=c.include_bias,
                                device=c.init_device,
                            )
                    LLaDALlamaBlock.__init__ = _patched_llama_init
                    LLaDALlamaBlock._heterogeneous_patched = True
                logger.info(f"Patched LLaDA blocks to support heterogeneous pruned intermediate sizes across {len(layer_hidden_sizes)} layers.")
    except Exception as e:
        logger.warning(f"Error applying LLaDA compat patches: {e}")


# ======================================================================== #
#  Diffusion Masking & Schedules                                           #
# ======================================================================== #

def masking_ratio(t: int, total_timesteps: int = 64, schedule: str = "linear") -> float:
    """Calculates the ratio r(t) of tokens to mask at timestep t in [1, total_timesteps]."""
    ratio = t / total_timesteps
    if schedule == "linear":
        return ratio
    elif schedule == "cosine":
        return 1.0 - math.cos(math.pi / 2.0 * ratio)
    elif schedule == "sqrt":
        return math.sqrt(ratio)
    else:
        raise ValueError(f"Unknown schedule '{schedule}'. Choose: linear | cosine | sqrt")


def mask_tokens(
    input_ids: torch.Tensor,
    mask_token_id: int,
    t: int,
    total_timesteps: int = 64,
    schedule: str = "linear",
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Corrupts clean token sequences by masking a fraction r(t) with mask_token_id.
    
    Returns:
        noisy_ids: corrupted tensor (B, L)
        mask: boolean tensor (B, L) where True indicates masked positions
    """
    r = masking_ratio(t, total_timesteps, schedule)
    rand = torch.rand(input_ids.shape, device=input_ids.device, generator=generator)
    mask = rand < r
    
    # Ensure at least 1 token is masked if r > 0 to avoid zero-loss degenerate batches
    if r > 0 and not mask.any():
        rand_idx = torch.randint(0, input_ids.shape[1], (input_ids.shape[0], 1), device=input_ids.device)
        mask.scatter_(1, rand_idx, True)

    noisy_ids = input_ids.clone()
    noisy_ids[mask] = mask_token_id
    return noisy_ids, mask


def compute_diffusion_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    mask_token_id: int,
    total_timesteps: int = 64,
    schedule: str = "linear",
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Samples diffusion timesteps uniformly t ~ U(1, T), applies masking, 
    and computes Cross-Entropy loss strictly on the masked token positions.
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    # Sample random timestep t for the batch (or per sequence)
    # Sampling per-sequence gives richer gradient signals across timesteps
    t_samples = torch.randint(1, total_timesteps + 1, (batch_size,), device=device, generator=generator)

    noisy_batch = []
    mask_batch = []
    for b in range(batch_size):
        t_val = int(t_samples[b].item())
        seq = input_ids[b:b+1]
        noisy_seq, mask_seq = mask_tokens(
            seq,
            mask_token_id=mask_token_id,
            t=t_val,
            total_timesteps=total_timesteps,
            schedule=schedule,
            generator=generator,
        )
        noisy_batch.append(noisy_seq)
        mask_batch.append(mask_seq)

    noisy_ids = torch.cat(noisy_batch, dim=0)
    mask = torch.cat(mask_batch, dim=0)

    # Forward pass
    outputs = model(noisy_ids)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs

    # Flatten tensors for loss calculation
    logits_flat = logits.view(-1, logits.size(-1))
    targets_flat = input_ids.view(-1)
    mask_flat = mask.view(-1)

    if mask_flat.sum() > 0:
        loss = F.cross_entropy(logits_flat[mask_flat], targets_flat[mask_flat], reduction="mean")
    else:
        loss = F.cross_entropy(logits_flat, targets_flat, reduction="mean")

    metrics = {
        "loss": loss.item(),
        "avg_t": t_samples.float().mean().item(),
        "mask_ratio": mask.float().mean().item(),
    }
    return loss, metrics


# ======================================================================== #
#  Datasets & Data Loaders                                                 #
# ======================================================================== #

class TextSequenceDataset(Dataset):
    def __init__(self, token_chunks: List[torch.Tensor]):
        self.token_chunks = token_chunks

    def __len__(self) -> int:
        return len(self.token_chunks)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {"input_ids": self.token_chunks[idx]}


def load_c4_samples(
    num_samples: int,
    seq_len: int,
    tokenizer: Any,
    split: str = "train",
    seed: int = 42,
) -> List[torch.Tensor]:
    """Streams and chunks a subset of C4 dataset into fixed-length token sequences."""
    logger.info(f"Loading {num_samples} samples from C4 ({split} split)...")
    if split == "train":
        data_file = "hf://datasets/allenai/c4/en/c4-train.00000-of-01024.json.gz"
    else:
        data_file = "hf://datasets/allenai/c4/en/c4-validation.00000-of-00008.json.gz"

    dataset = load_dataset("json", data_files={split: data_file}, split=split, streaming=True)

    chunks = []
    buffer = []
    for item in dataset:
        text = item.get("text", "")
        if not text.strip():
            continue
        tokens = tokenizer.encode(text, add_special_tokens=False)
        buffer.extend(tokens)
        while len(buffer) >= seq_len:
            chunks.append(torch.tensor(buffer[:seq_len], dtype=torch.long))
            buffer = buffer[seq_len:]
            if len(chunks) >= num_samples:
                break
        if len(chunks) >= num_samples:
            break

    rng = random.Random(seed)
    rng.shuffle(chunks)
    logger.info(f"Loaded {len(chunks)} sequences from C4 ({split}).")
    return chunks


def load_wikitext_samples(
    num_samples: int,
    seq_len: int,
    tokenizer: Any,
    split: str = "train",
    seed: int = 42,
) -> List[torch.Tensor]:
    """Loads and chunks a subset of WikiText-2 into fixed-length token sequences."""
    logger.info(f"Loading {num_samples} samples from WikiText-2 ({split} split)...")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)

    buffer = []
    for text in dataset["text"]:
        if text.strip():
            tokens = tokenizer.encode(text, add_special_tokens=False)
            buffer.extend(tokens)

    chunks = []
    total_tokens = len(buffer)
    if total_tokens > seq_len:
        rng = random.Random(seed)
        # Random non-overlapping or sampled windows
        max_start = total_tokens - seq_len
        step = max(1, max_start // max(num_samples, 1))
        starts = list(range(0, max_start, step))[:num_samples]
        for start_idx in starts:
            chunks.append(torch.tensor(buffer[start_idx : start_idx + seq_len], dtype=torch.long))

    rng = random.Random(seed)
    rng.shuffle(chunks)
    logger.info(f"Loaded {len(chunks)} sequences from WikiText-2 ({split}).")
    return chunks


def prepare_data_loaders(
    dataset_name: str,
    num_c4_samples: int,
    num_wiki_samples: int,
    seq_len: int,
    batch_size: int,
    tokenizer: Any,
    seed: int = 42,
    num_eval_samples: int = 128,
) -> Tuple[DataLoader, DataLoader]:
    """Prepares training and validation DataLoaders for C4, WikiText-2, or a balanced mixture."""
    train_chunks = []
    val_chunks = []

    if dataset_name in ["c4", "mixed"]:
        c4_train = load_c4_samples(num_c4_samples, seq_len, tokenizer, split="train", seed=seed)
        train_chunks.extend(c4_train)
        c4_val = load_c4_samples(num_eval_samples // (2 if dataset_name == "mixed" else 1), seq_len, tokenizer, split="validation", seed=seed)
        val_chunks.extend(c4_val)

    if dataset_name in ["wikitext2", "mixed"]:
        wiki_train = load_wikitext_samples(num_wiki_samples, seq_len, tokenizer, split="train", seed=seed)
        train_chunks.extend(wiki_train)
        wiki_val = load_wikitext_samples(num_eval_samples // (2 if dataset_name == "mixed" else 1), seq_len, tokenizer, split="test", seed=seed)
        val_chunks.extend(wiki_val)

    rng = random.Random(seed)
    rng.shuffle(train_chunks)
    rng.shuffle(val_chunks)

    logger.info(f"Total training samples: {len(train_chunks)} | Total validation samples: {len(val_chunks)}")

    train_dataset = TextSequenceDataset(train_chunks)
    val_dataset = TextSequenceDataset(val_chunks)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


# ======================================================================== #
#  Evaluation Routine                                                      #
# ======================================================================== #

@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    mask_token_id: int,
    total_timesteps: int,
    schedule: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, float]:
    """Evaluates diffusion loss and approximate perplexity on validation dataset."""
    model.eval()
    total_loss = 0.0
    total_batches = 0

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=dtype):
            loss, _ = compute_diffusion_loss(
                model=model,
                input_ids=input_ids,
                mask_token_id=mask_token_id,
                total_timesteps=total_timesteps,
                schedule=schedule,
            )
        total_loss += loss.item()
        total_batches += 1

    avg_loss = total_loss / max(total_batches, 1)
    ppl = math.exp(min(avg_loss, 100))  # guard against overflow

    return {"val_loss": avg_loss, "val_perplexity": ppl}


# ======================================================================== #
#  Main Training Routine                                                   #
# ======================================================================== #

def parse_args():
    parser = argparse.ArgumentParser(description="LoRA Fine-tuning for Pruned LLaDA Diffusion Models")
    
    # Model & Tokenizer
    parser.add_argument("--model_name_or_path", type=str, default="./llada_2048_64timesteps_shrunk",
                        help="Path or HuggingFace repo ID of the model to fine-tune")
    parser.add_argument("--tokenizer_name_or_path", type=str, default=None,
                        help="Tokenizer path (defaults to model_name_or_path)")
    
    # Data configuration
    parser.add_argument("--dataset", type=str, default="mixed", choices=["c4", "wikitext2", "mixed"],
                        help="Dataset to train on: c4, wikitext2, or mixed (both)")
    parser.add_argument("--num_c4_samples", type=int, default=1000,
                        help="Number of C4 samples to load for training")
    parser.add_argument("--num_wiki_samples", type=int, default=1000,
                        help="Number of WikiText-2 samples to load for training")
    parser.add_argument("--num_eval_samples", type=int, default=128,
                        help="Number of validation samples to evaluate on")
    parser.add_argument("--seq_len", type=int, default=2048,
                        help="Sequence length for tokenized chunks")
    
    # Diffusion parameters
    parser.add_argument("--total_timesteps", type=int, default=64,
                        help="Total diffusion timesteps T (e.g. 64 or 1000)")
    parser.add_argument("--mask_schedule", type=str, default="linear", choices=["linear", "cosine", "sqrt"],
                        help="Masking ratio schedule")
    
    # LoRA Hyperparameters
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha scaling factor")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--target_modules", type=str, default="q_proj,k_proj,v_proj,attn_out,ff_proj,up_proj,ff_out",
                        help="Comma-separated names of linear modules to apply LoRA to")
    
    # Training Hyperparameters
    parser.add_argument("--batch_size", type=int, default=1
    , help="Per-device batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Peak learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--num_epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--warmup_ratio", type=float, default=0.05, help="Ratio of warmup steps")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm for clipping")
    parser.add_argument("--eval_steps", type=int, default=50, help="Evaluate every N optimizer steps")
    parser.add_argument("--save_steps", type=int, default=100, help="Save checkpoint every N optimizer steps")
    
    # Environment & Output
    parser.add_argument("--output_dir", type=str, default="./finetuned_llada_lora", help="Output directory")
    parser.add_argument("--merge_and_save", action="store_true", help="Merge LoRA weights and save standalone model")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Device to use")
    parser.add_argument("--fp16", action="store_true", help="Use float16 precision")
    parser.add_argument("--bf16", action="store_true", default=True, help="Use bfloat16 precision (recommended)")

    # Memory-saving options
    parser.add_argument("--load_in_8bit", action="store_true",
                        help="Load model weights in 8-bit via bitsandbytes (reduces VRAM ~2x)")
    parser.add_argument("--load_in_4bit", action="store_true",
                        help="Load model weights in 4-bit via bitsandbytes NF4 (reduces VRAM ~4x)")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False,
                        help="Enable gradient checkpointing to trade compute for memory")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    dtype = torch.float32
    if args.bf16 and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif args.fp16:
        dtype = torch.float16

    logger.info(f"Target Device: {device} | Precision: {dtype}")

    # 1. Load Tokenizer
    tokenizer_path = args.tokenizer_name_or_path or args.model_name_or_path
    logger.info(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    
    # Resolve mask_token_id
    mask_token_id = getattr(tokenizer, "mask_token_id", None)
    if mask_token_id is None:
        mask_token_id = 126336  # standard LLaDA mask token ID
    logger.info(f"Using mask_token_id: {mask_token_id}")

    # 2. Load Base Model
    logger.info(f"Loading base model from {args.model_name_or_path}...")
    _llada_compat_patches(args.model_name_or_path)

    # Use 'dtype' for transformers 5+, fallback to 'torch_dtype' for older versions
    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
    }
    try:
        if int(transformers.__version__.split(".")[0]) >= 5:
            load_kwargs["dtype"] = dtype
        else:
            load_kwargs["torch_dtype"] = dtype
    except Exception:
        load_kwargs["torch_dtype"] = dtype

    using_quantization = args.load_in_8bit or args.load_in_4bit
    if args.load_in_4bit:
        if BitsAndBytesConfig is not None:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            )
            load_kwargs["quantization_config"] = bnb_config
            logger.info("Using 4-bit NF4 quantization (bitsandbytes).")
        else:
            logger.warning("bitsandbytes not installed; falling back to standard precision. "
                           "Install with: pip install bitsandbytes")
            using_quantization = False
    elif args.load_in_8bit:
        if BitsAndBytesConfig is not None:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            load_kwargs["quantization_config"] = bnb_config
            logger.info("Using 8-bit quantization (bitsandbytes).")
        else:
            logger.warning("bitsandbytes not installed; falling back to standard precision. "
                           "Install with: pip install bitsandbytes")
            using_quantization = False

    if not using_quantization:
        # device_map lets HF handle placement; needed for quantized models too
        load_kwargs["device_map"] = {"" : device}

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        **load_kwargs,
    )
    base_model.config.use_cache = False

    if not using_quantization:
        # Already placed via device_map above
        pass
    # For quantized models, bitsandbytes handles device placement automatically

    # 3. Setup LoRA
    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    logger.info(f"Applying LoRA to target modules: {target_modules}")

    # Prepare for k-bit training (casts layer norms to float32, sets requires_grad correctly)
    if using_quantization:
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=args.gradient_checkpointing,
        )
        logger.info("Model prepared for k-bit training.")
    elif args.gradient_checkpointing:
        try:
            if hasattr(base_model, "gradient_checkpointing_enable"):
                base_model.gradient_checkpointing_enable()
                logger.info("Gradient checkpointing enabled.")
            elif hasattr(base_model, "model") and hasattr(base_model.model, "set_activation_checkpointing"):
                base_model.model.set_activation_checkpointing("whole_layer")
                logger.info("LLaDA native activation checkpointing enabled.")
        except Exception as exc:
            logger.warning(f"Could not enable gradient checkpointing: {exc}. Proceeding without it.")

        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    # 4. Prepare Datasets & Loaders
    train_loader, val_loader = prepare_data_loaders(
        dataset_name=args.dataset,
        num_c4_samples=args.num_c4_samples,
        num_wiki_samples=args.num_wiki_samples,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        tokenizer=tokenizer,
        seed=args.seed,
        num_eval_samples=args.num_eval_samples,
    )

    # 5. Optimizer and Scheduler
    total_train_steps = (len(train_loader) // args.gradient_accumulation_steps) * args.num_epochs
    warmup_steps = int(total_train_steps * args.warmup_ratio)

    # Use paged 8-bit AdamW when quantized to cut optimizer state memory ~4x
    if using_quantization:
        if PagedAdamW8bit is not None:
            optimizer = PagedAdamW8bit(
                model.parameters(),
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
                betas=(0.9, 0.95),
            )
            logger.info("Using PagedAdamW8bit optimizer (bitsandbytes).")
        else:
            logger.warning("bitsandbytes not available for optimizer; falling back to AdamW.")
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
                betas=(0.9, 0.95),
            )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
        )

    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(total_train_steps, 1),
    )

    logger.info(f"Total training steps: {total_train_steps} (Warmup steps: {warmup_steps})")

    # Initial Evaluation
    logger.info("Running initial zero-shot validation...")
    val_metrics = evaluate(model, val_loader, mask_token_id, args.total_timesteps, args.mask_schedule, device, dtype)
    logger.info(f"Initial Validation -> Loss: {val_metrics['val_loss']:.4f} | Perplexity: {val_metrics['val_perplexity']:.2f}")

    # 6. Training Loop
    global_step = 0
    best_val_loss = float("inf")
    model.train()
    optimizer.zero_grad()

    logger.info("Starting LoRA fine-tuning...")
    start_time = time.time()

    for epoch in range(1, args.num_epochs + 1):
        logger.info(f"--- Epoch {epoch}/{args.num_epochs} ---")
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")

        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)

            with torch.amp.autocast(device_type=device.type, dtype=dtype):
                loss, metrics = compute_diffusion_loss(
                    model=model,
                    input_ids=input_ids,
                    mask_token_id=mask_token_id,
                    total_timesteps=args.total_timesteps,
                    schedule=args.mask_schedule,
                )
                loss = loss / args.gradient_accumulation_steps

            loss.backward()
            epoch_loss += loss.item() * args.gradient_accumulation_steps

            if (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                current_lr = lr_scheduler.get_last_lr()[0]
                pbar.set_postfix({
                    "step": global_step,
                    "loss": f"{loss.item() * args.gradient_accumulation_steps:.4f}",
                    "avg_t": f"{metrics['avg_t']:.1f}",
                    "lr": f"{current_lr:.2e}",
                })

                # Periodic Evaluation
                if global_step % args.eval_steps == 0:
                    val_metrics = evaluate(
                        model=model,
                        val_loader=val_loader,
                        mask_token_id=mask_token_id,
                        total_timesteps=args.total_timesteps,
                        schedule=args.mask_schedule,
                        device=device,
                        dtype=dtype,
                    )
                    logger.info(
                        f"\nStep {global_step} | Val Loss: {val_metrics['val_loss']:.4f} | "
                        f"Val PPL: {val_metrics['val_perplexity']:.2f}"
                    )

                    # Save best checkpoint
                    if val_metrics["val_loss"] < best_val_loss:
                        best_val_loss = val_metrics["val_loss"]
                        best_dir = os.path.join(args.output_dir, "best_checkpoint")
                        logger.info(f"Saving best adapter checkpoint to {best_dir}...")
                        model.save_pretrained(best_dir)
                        tokenizer.save_pretrained(best_dir)

                    model.train()

                # Periodic Saving
                if global_step % args.save_steps == 0:
                    step_dir = os.path.join(args.output_dir, f"checkpoint-step-{global_step}")
                    logger.info(f"Saving step checkpoint to {step_dir}...")
                    model.save_pretrained(step_dir)

        avg_epoch_loss = epoch_loss / len(train_loader)
        logger.info(f"Epoch {epoch} finished | Avg Train Loss: {avg_epoch_loss:.4f}")

    total_time = time.time() - start_time
    logger.info(f"Training completed in {total_time / 60:.2f} minutes.")

    # 7. Final Evaluation & Save
    final_val = evaluate(model, val_loader, mask_token_id, args.total_timesteps, args.mask_schedule, device, dtype)
    logger.info(f"Final Validation -> Loss: {final_val['val_loss']:.4f} | Perplexity: {final_val['val_perplexity']:.2f}")

    final_adapter_dir = os.path.join(args.output_dir, "final_adapter")
    logger.info(f"Saving final LoRA adapter to {final_adapter_dir}...")
    model.save_pretrained(final_adapter_dir)
    tokenizer.save_pretrained(final_adapter_dir)

    # Save training summary
    summary = {
        "model_name_or_path": args.model_name_or_path,
        "dataset": args.dataset,
        "num_c4_samples": args.num_c4_samples,
        "num_wiki_samples": args.num_wiki_samples,
        "seq_len": args.seq_len,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "target_modules": target_modules,
        "total_timesteps": args.total_timesteps,
        "mask_schedule": args.mask_schedule,
        "final_val_loss": final_val["val_loss"],
        "final_val_perplexity": final_val["val_perplexity"],
        "best_val_loss": best_val_loss,
        "training_time_minutes": total_time / 60.0,
    }
    with open(os.path.join(args.output_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Merge weights if requested
    if args.merge_and_save:
        merged_dir = os.path.join(args.output_dir, "merged_model")
        logger.info(f"Merging LoRA weights into base model and saving to {merged_dir}...")
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)

        # Sanitize auto_map in saved config.json to prevent dynamic module namespace mismatch
        cfg_path = os.path.join(merged_dir, "config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r") as f:
                    cfg_dict = json.load(f)
                auto_map = cfg_dict.get("auto_map", {})
                if isinstance(auto_map, dict):
                    auto_cfg = auto_map.get("AutoConfig", "")
                    auto_model = auto_map.get("AutoModelForCausalLM") or auto_map.get("AutoModel", "")
                    if "--" in auto_model and "--" not in auto_cfg:
                        repo_prefix = auto_model.split("--")[0]
                        cfg_dict["auto_map"]["AutoConfig"] = f"{repo_prefix}--{auto_cfg}"
                        with open(cfg_path, "w") as f:
                            json.dump(cfg_dict, f, indent=2)
            except Exception as exc:
                logger.warning(f"Could not sanitize auto_map in {cfg_path}: {exc}")

        logger.info("Merged model saved successfully!")

    logger.info(f"All done! Results saved in {args.output_dir}")


if __name__ == "__main__":
    main()
