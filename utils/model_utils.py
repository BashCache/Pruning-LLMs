# utils/model_utils.py

import logging
import os
import sys
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _is_illada(model_name_or_path: str) -> bool:
    return "illada" in model_name_or_path.lower()

def _is_old_llada(model_name_or_path: str) -> bool:
    name = model_name_or_path.lower()
    return "llada" in name and "illada" not in name


def _ensure_model_dir_on_path():
    project_root = os.path.dirname(os.path.dirname(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)


def load_model_and_tokenizer(config):
    from transformers import AutoTokenizer

    logger.info(f"Loading model: {config.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path,
        use_fast=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = getattr(torch, config.dtype, torch.float16)

    load_kwargs = dict(
        torch_dtype=dtype,
        trust_remote_code=True,
    )

    if _is_old_llada(config.model_name_or_path):
        _ensure_model_dir_on_path()
        from model import LLaDAModelLM
        load_kwargs["low_cpu_mem_usage"] = True
        use_8bit = config.method_kwargs.get("load_8bit", False)
        if use_8bit:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True,
                llm_int8_threshold=6.0,
            )
        load_kwargs["device_map"] = "auto"
        try:
            model = LLaDAModelLM.from_pretrained(
                config.model_name_or_path, **load_kwargs
            )
        except Exception as e:
            logger.warning(f"8-bit load failed ({e}), falling back to bf16 on CPU")
            load_kwargs.pop("quantization_config", None)
            load_kwargs["device_map"] = "cpu"
            model = LLaDAModelLM.from_pretrained(
                config.model_name_or_path, **load_kwargs
            )
        model.seqlen = model.config.max_sequence_length
    else:
        from transformers import AutoModelForCausalLM

        use_8bit = config.method_kwargs.get("load_8bit", False)
        if use_8bit:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True,
            )
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["low_cpu_mem_usage"] = True
            load_kwargs["device_map"] = "auto"
            gpu_mem = config.method_kwargs.get("max_gpu_mem", "2GB")
            cpu_mem = config.method_kwargs.get("max_cpu_mem", "15GB")
            load_kwargs["max_memory"] = {0: gpu_mem, "cpu": cpu_mem}

        model = AutoModelForCausalLM.from_pretrained(
            config.model_name_or_path, **load_kwargs
        )
        if _is_illada(config.model_name_or_path):
            model.seqlen = model.config.max_position_embeddings

    model.eval()
    logger.info(
        f"Model loaded. Parameters: "
        f"{sum(p.numel() for p in model.parameters()) / 1e9:.2f}B"
    )
    return model, tokenizer


def save_model(model: nn.Module, tokenizer, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Model saved to {output_dir}")
