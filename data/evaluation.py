# data/evaluation.py

import logging
import torch
import math
from typing import Dict, Any

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Runs perplexity and (optionally) downstream task evaluation.
    """

    def __init__(self, model, tokenizer, config):
        self.model     = model
        self.tokenizer = tokenizer
        self.config    = config
        self.device    = config.device

    # ------------------------------------------------------------------ #
    def evaluate_all(self) -> Dict[str, Any]:
        results = {}

        for dataset_name in self.config.eval.datasets:
            ppl = self._perplexity(dataset_name)
            results[f"perplexity_{dataset_name}"] = ppl
            logger.info(f"  Perplexity on {dataset_name}: {ppl:.3f}")

        if self.config.eval.tasks:
            acc = self._lm_eval()
            results.update(acc)

        return results

    def _perplexity(self, dataset_name: str) -> float:
        from data.calibration import _load_wikitext2, _load_c4

        loader_map = {
            "wikitext2": _load_wikitext2,
            "c4"       : _load_c4,
        }
        loader_fn = loader_map.get(dataset_name)
        if loader_fn is None:
            logger.warning(f"No perplexity loader for '{dataset_name}'. Skipping.")
            return float("nan")

        seq_len = self.config.eval.seq_len
        max_pos = getattr(self.model.config, "max_position_embeddings", None)
        if max_pos is None:
            max_pos = getattr(self.model.config, "n_positions", None)
        if max_pos is not None and max_pos < seq_len:
            seq_len = max_pos

        _, testenc = loader_fn(
            num_samples=64,
            seq_len=seq_len,
            tokenizer=self.tokenizer,
            seed=self.config.seed,
        )

        test_ids = testenc.input_ids if hasattr(testenc, "input_ids") else testenc
        if isinstance(test_ids, dict) and "input_ids" in test_ids:
            test_ids = test_ids["input_ids"]

        nsamples = test_ids.numel() // seq_len
        if nsamples == 0:
            logger.warning(f"Not enough tokens in {dataset_name} for sequence length {seq_len}.")
            return float("nan")

        # Limit number of eval samples for memory-constrained setups
        max_eval_samples = self.config.eval.batch_size if self.config.eval.batch_size > 0 else nsamples
        if nsamples > max_eval_samples:
            nsamples = max_eval_samples
        logger.info(f"  Evaluating {nsamples} samples (seq_len={seq_len})")

        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        is_llada = "llada" in type(self.model).__name__.lower() or \
                    "llada" in getattr(getattr(self.model, "config", None), "model_type", "").lower()
        is_illada = "illada" in type(self.model).__name__.lower() or \
                    "illada" in getattr(getattr(self.model, "config", None), "model_type", "").lower()

        with torch.no_grad():
            for i in range(nsamples):
                ids = test_ids[:, (i * seq_len):((i + 1) * seq_len)].to(self.device)
                # Don't pass labels — compute loss on CPU to avoid GPU OOM
                # from the huge logits tensor (seq_len × vocab_size)
                logits = self.model(ids).logits
                # Move logits and labels to CPU for loss computation
                logits = logits.float().cpu()
                labels = ids.cpu()
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss_fct = torch.nn.CrossEntropyLoss()
                loss = loss_fct(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                )
                tokens_in_sample = ids.shape[1] - 1
                total_loss += loss.item() * tokens_in_sample
                total_tokens += tokens_in_sample
                del logits, shift_logits, shift_labels, loss
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if total_tokens == 0:
            return float("nan")

        return math.exp(total_loss / total_tokens)

    def _lm_eval(self) -> Dict[str, float]:
        """
        Run downstream tasks via lm-evaluation-harness (if installed).
        Returns accuracy per task.
        """
        try:
            import lm_eval
        except ImportError:
            logger.warning("lm_eval not installed – skipping task evaluation.")
            return {}

        results = {}
        try:
            from lm_eval.models.huggingface import HFLM
            lm = HFLM(pretrained=self.model, tokenizer=self.tokenizer)

            task_results = lm_eval.simple_evaluate(
                model=lm,
                tasks=self.config.eval.tasks,
                num_fewshot=0,
            )
            for task, metrics in task_results["results"].items():
                acc = metrics.get("acc,none", metrics.get("acc", float("nan")))
                results[f"acc_{task}"] = acc
                logger.info(f"  Accuracy on {task}: {acc:.3f}")
        except Exception as e:
            logger.error(f"lm_eval error: {e}")

        return results