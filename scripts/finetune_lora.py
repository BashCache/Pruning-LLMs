#!/usr/bin/env python
"""LoRA finetuning on calibration data for post-pruning recovery.

Uses 8-bit base model + LoRA adapters to stay within 6GB VRAM.
"""
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader

from config.base_config import PruningConfig, CalibrationConfig
from data.calibration import get_calibration_loader, TokenizedDataset
from utils.model_utils import load_model_and_tokenizer

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="LoRA finetuning for pruned model recovery")
    p.add_argument("--model", required=True, help="Model name or path")
    p.add_argument("--pruned_checkpoint", default=None, help="Path to pruned model checkpoint")
    p.add_argument("--output_dir", default="./lora_output")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--cal_dataset", default="c4")
    p.add_argument("--cal_samples", type=int, default=128)
    p.add_argument("--cal_seq_len", type=int, default=256)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--load_8bit", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    config = PruningConfig(
        model_name_or_path=args.model,
        device=args.device,
        dtype=args.dtype,
        method_kwargs={"load_8bit": args.load_8bit},
        calibration=CalibrationConfig(
            dataset=args.cal_dataset,
            num_samples=args.cal_samples,
            seq_len=args.cal_seq_len,
            batch_size=args.batch_size,
            seed=args.seed,
        ),
    )

    logger.info("Loading model...")
    model, tokenizer = load_model_and_tokenizer(config)

    if args.pruned_checkpoint and os.path.exists(args.pruned_checkpoint):
        logger.info(f"Loading pruned weights from {args.pruned_checkpoint}")
        state_dict = torch.load(
            os.path.join(args.pruned_checkpoint, "pytorch_model.bin"),
            map_location="cpu",
        )
        model.load_state_dict(state_dict, strict=False)

    logger.info("Setting up LoRA...")
    from peft import LoraConfig, get_peft_model, TaskType

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["wq", "wk", "wv", "wo", "mlp_up", "mlp_down"],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    logger.info("Loading calibration data...")
    cal_loader, _ = get_calibration_loader(config.calibration, tokenizer)

    is_llada = "llada" in args.model.lower()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
    )

    logger.info(f"Finetuning for {args.epochs} epochs...")
    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        n_batches = 0
        for batch in cal_loader:
            input_ids = batch["input_ids"].to(args.device)
            labels = batch["labels"].to(args.device)

            optimizer.zero_grad()
            if is_llada:
                logits = model(input_ids).logits
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                loss = torch.nn.functional.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                )
            else:
                out = model(input_ids=input_ids, labels=labels)
                loss = out.loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
            del loss, input_ids, labels
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        avg_loss = total_loss / max(n_batches, 1)
        logger.info(f"  Epoch {epoch+1}/{args.epochs}: avg_loss={avg_loss:.4f}")

    logger.info(f"Saving LoRA adapter to {args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info("Done.")


if __name__ == "__main__":
    main()
