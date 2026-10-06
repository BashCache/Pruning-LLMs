# data/evaluation.py

import logging
import torch
import math
from typing import Dict, Any
from data.calibration import _load_wikitext2, _load_c4

logger = logging.getLogger(__name__)


def _datasets_list_feature_compat() -> None:
    """
    Hub dataset metadata written by datasets>=4 uses the 'List' feature type,
    which datasets<4 (the newest available on Python 3.8) resolves to
    typing.List and crashes on.  'List' replaced 'Sequence', so map it back.
    """
    try:
        from datasets.features import features as _f
    except ImportError:
        return
    if "List" not in _f._FEATURE_TYPES:
        _f._FEATURE_TYPES["List"] = _f.Sequence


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

    def _is_diffusion_model(self) -> bool:
        """Check if the model is a discrete diffusion LM (LLaDA) or a standard AR model."""
        if hasattr(self.config, "is_diffusion") and self.config.is_diffusion is not None:
            return bool(self.config.is_diffusion)

        method = str(getattr(self.config, "method", "")).lower()
        if "diffusion" in method or "trajectory" in method:
            return True

        model_name = type(self.model).__name__.lower()
        module_name = type(self.model).__module__.lower()
        if any(kw in model_name or kw in module_name for kw in ["llada", "diffusion", "mdm"]):
            return True

        model_config = getattr(self.model, "config", None)
        if model_config is not None:
            model_type = str(getattr(model_config, "model_type", "")).lower()
            if any(kw in model_type for kw in ["llada", "diffusion", "mdm"]):
                return True
            if getattr(model_config, "mask_token_id", None) is not None:
                return True

        return False

    def _perplexity(self, dataset_name: str) -> float:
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

        is_diffusion = self._is_diffusion_model()

        if is_diffusion:
            # ── Discrete Diffusion Monte Carlo Perplexity ────────────────────── #
            mask_id = (
                getattr(self.model.config, "mask_token_id", None)
                or getattr(self.tokenizer, "mask_token_id", None)
                or 126336
            )

            mc_num = getattr(self.config.eval, "mc_num", 16) if hasattr(self.config, "eval") else 16
            mc_batch_size = getattr(self.config.eval, "mc_batch_size", 4) if hasattr(self.config, "eval") else 4

            self.model.eval()
            total_nll = 0.0
            total_samples = 0

            with torch.no_grad():
                for i in range(nsamples):
                    ids = test_ids[:, (i * seq_len):((i + 1) * seq_len)].to(self.device)   # (1, seq_len)
                    L = ids.shape[1]

                    mc_nll_sum = 0.0
                    num_batches = max(1, mc_num // mc_batch_size)

                    for _ in range(num_batches):
                        batch_seq = ids.expand(mc_batch_size, -1).clone()  # (B, L)
                        k = torch.randint(1, L + 1, (mc_batch_size,), device=self.device)  # (B,)

                        rand_matrix = torch.rand(mc_batch_size, L, device=self.device)
                        sorted_rand, _ = torch.sort(rand_matrix, dim=-1)
                        cutoff = sorted_rand.gather(-1, (k - 1).unsqueeze(-1))  # (B, 1)
                        is_mask = rand_matrix <= cutoff  # (B, L) bool

                        noisy = torch.where(is_mask, mask_id, batch_seq)
                        out = self.model(noisy)
                        logits = out.logits if hasattr(out, "logits") else out

                        ce_loss = torch.nn.functional.cross_entropy(
                            logits[is_mask], batch_seq[is_mask], reduction="none"
                        ).float()

                        loss_mask = torch.zeros(mc_batch_size, L, device=self.device, dtype=torch.float32)
                        loss_mask[is_mask] = ce_loss
                        sample_nll = loss_mask.sum(dim=-1) / k.float()  # (B,)

                        mc_nll_sum += sample_nll.sum().item()

                    avg_sample_nll = mc_nll_sum / (num_batches * mc_batch_size)
                    total_nll += avg_sample_nll
                    total_samples += 1

            mean_nll = total_nll / total_samples if total_samples > 0 else float("nan")
            return math.exp(mean_nll) if not math.isnan(mean_nll) else float("nan")

        else:
            # ── Autoregressive Causal LM Next-Token Perplexity ───────────────── #
            self.model.eval()
            total_loss = 0.0
            total_tokens = 0

            with torch.no_grad():
                for i in range(nsamples):
                    ids = test_ids[:, (i * seq_len):((i + 1) * seq_len)].to(self.device)
                    out = self.model(ids)
                    if hasattr(out, "loss") and out.loss is not None:
                        loss_val = out.loss.item()
                    else:
                        logits = out.logits if hasattr(out, "logits") else out
                        shift_logits = logits[..., :-1, :].contiguous()
                        shift_labels = ids[..., 1:].contiguous()
                        loss_val = torch.nn.functional.cross_entropy(
                            shift_logits.view(-1, shift_logits.shape[-1]),
                            shift_labels.view(-1),
                            reduction="mean",
                        ).item()
                    tokens_in_sample = ids.shape[1] - 1
                    total_loss += loss_val * tokens_in_sample
                    total_tokens += tokens_in_sample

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

        _datasets_list_feature_compat()

        results = {}
        try:
            if self._is_diffusion_model():
                # Wrap the in-memory (pruned) model; loading from
                # model_name_or_path would evaluate the original checkpoint.
                from diffusion_eval_and_vis.eval_diffusion import LLaDiffusionLM
                mc_num = getattr(self.config.eval, "task_mc_num", 128)
                lm = LLaDiffusionLM(
                    model      = self.model,
                    tokenizer  = self.tokenizer,
                    mc_num     = mc_num,
                    batch_size = math.gcd(mc_num, getattr(self.config.eval, "task_mc_batch_size", 8)),
                )
                task_results = lm_eval.simple_evaluate(
                    model=lm,
                    tasks=self.config.eval.tasks,
                    num_fewshot=0,
                    limit=self.config.eval.limit,
                )
            else:
                from lm_eval.models.huggingface import HFLM
                lm = HFLM(pretrained=self.model, tokenizer=self.tokenizer)

                task_results = lm_eval.simple_evaluate(
                    model=lm,
                    tasks=self.config.eval.tasks,
                    num_fewshot=0,
                )
            for task, metrics in task_results.get("results", {}).items():
                acc = metrics.get("acc,none", metrics.get("acc", float("nan")))
                results[f"acc_{task}"] = acc
                logger.info(f"  Accuracy on {task}: {acc:.3f}")
        except Exception as e:
            logger.error(f"lm_eval error: {e}")

        return results