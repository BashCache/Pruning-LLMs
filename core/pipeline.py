# core/pipeline.py

import logging
import random
from typing import Dict, Any, Tuple

import numpy as np
import torch
import torch.nn as nn

from config.base_config import PruningConfig
from core.registry      import registry
from data.calibration   import get_calibration_loader
from data.evaluation    import Evaluator
from metrics.efficiency import EfficiencyMetrics
from metrics.sparsity   import SparsityMetrics
from strategies         import get_strategy
from utils.model_utils  import load_model_and_tokenizer, save_model
from export.serializer  import Serializer

# Trigger method registration
import methods  # noqa: F401

logger = logging.getLogger(__name__)


class PruningPipeline:
    """
    Orchestrates the full pruning lifecycle.

    Fixed stages (never change):
        1.  Load model + tokenizer
        2.  Baseline evaluation
        3.  Load calibration data
        4.  Instantiate pruner  <-- ONLY this changes per method
        5.  prepare()
        6.  collect()
        7.  compute_scores()
        8.  apply_pruning()
        9.  post_process()
        10. cleanup()
        11. Evaluate pruned model
        12. Report delta
        13. Save

    To add a new pruning method:
        1. Create methods/my_method.py
        2. Decorate the class with @registry.register("my_method")
        3. Override only what differs from BasePruner
        4. Import in methods/__init__.py
        5. Set config.method = "my_method"
    """

    def __init__(self, config: PruningConfig):
        self.config  = config
        self.results : Dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    def run(self) -> Tuple[nn.Module, Dict[str, Any]]:
        self._set_seed()

        # ── 1. Load ──────────────────────────────────────────────────── #
        logger.info("=" * 60)
        logger.info(f"Method : {self.config.method}")
        logger.info(f"Model  : {self.config.model_name_or_path}")
        logger.info(f"Target : {self.config.sparsity.target_sparsity:.0%} sparsity")
        logger.info("=" * 60)

        model, tokenizer = load_model_and_tokenizer(self.config)

        # ── 2. Baseline eval ──────────────────────────────────────────── #
        logger.info("[1/7] Baseline evaluation ...")
        evaluator = Evaluator(model, tokenizer, self.config)
        self.results["baseline"] = evaluator.evaluate_all()
        self.results["baseline"]["efficiency"] = EfficiencyMetrics.measure(
            model, device=self.config.device
        )
        self._log_results("BASELINE", self.results["baseline"])

        # ── 3. Calibration data ───────────────────────────────────────── #
        logger.info("[2/7] Loading calibration data ...")
        cal_loader, _ = get_calibration_loader(self.config.calibration, tokenizer)

        # ── 4. Instantiate pruner ─────────────────────────────────────── #
        pruner_cls = registry.get(self.config.method)
        pruner     = pruner_cls(model, self.config)
        logger.info(f"[3/7] Pruner: {pruner_cls.__name__}")

        # ── 5. Prepare ────────────────────────────────────────────────── #
        logger.info("[4/7] Preparing model ...")
        pruner.prepare()

        # ── 6. Collect ────────────────────────────────────────────────── #
        logger.info("[5/7] Collecting calibration statistics ...")
        pruner.collect(cal_loader)

        # ── 7. Score + Prune ──────────────────────────────────────────── #
        logger.info("[6/7] Computing scores and pruning ...")
        scores   = pruner.compute_scores()
        strategy = get_strategy(self.config)
        pruner.apply_pruning(scores, strategy)
        pruner.post_process()
        pruner.cleanup()

        # ── 8. Post-prune eval ────────────────────────────────────────── #
        logger.info("[7/7] Evaluating pruned model ...")
        self.results["pruned"] = evaluator.evaluate_all()
        self.results["pruned"]["efficiency"] = EfficiencyMetrics.measure(
            model, device=self.config.device
        )
        self.results["pruned"]["sparsity"] = SparsityMetrics.measure(model)
        self._log_results("PRUNED", self.results["pruned"])

        # ── 9. Delta report ───────────────────────────────────────────── #
        self._report_delta()

        # ── 10. Save ──────────────────────────────────────────────────── #
        if self.config.save_model:
            save_model(model, tokenizer, self.config.output_dir)
        if self.config.save_sparse:
            logger.info("Saving sparse representation (weights + masks) ...")
            Serializer.save_sparse_weights(model, self.config.output_dir)

            # ── 11. Evaluate sparse-reloaded model ─────────────────── #
            logger.info("[+] Evaluating sparse-reloaded model ...")
            try:
                sparse_model = Serializer.load_sparse_weights(
                    model       = model,          # reuse same arch; weights will be overwritten
                    output_dir  = self.config.output_dir,
                    device      = self.config.device,
                )
                sparse_evaluator = Evaluator(sparse_model, tokenizer, self.config)
                self.results["sparse_eval"] = sparse_evaluator.evaluate_all()
                self._log_results("SPARSE (reloaded)", self.results["sparse_eval"])
                # free the copy so GPU memory isn't held by both models
                del sparse_model
                torch.cuda.empty_cache()
            except Exception as exc:
                logger.warning(f"Sparse model evaluation skipped: {exc}")

        Serializer.save_results(self.results, self.config.output_dir)

        return model, self.results

    # ------------------------------------------------------------------ #
    def _report_delta(self) -> None:
        baseline    = self.results.get("baseline",    {})
        pruned      = self.results.get("pruned",      {})
        sparse_eval = self.results.get("sparse_eval", {})

        logger.info("")
        logger.info("=" * 80)
        logger.info("DELTA REPORT")
        hdr = f"  {'Metric':<40s}  {'Baseline':>10}  {'Pruned':>10}"
        if sparse_eval:
            hdr += f"  {'Sparse':>10}"
        logger.info(hdr)
        logger.info("-" * (len(hdr)))

        for key in baseline:
            b = baseline[key]
            if not isinstance(b, (int, float)):
                continue
            if key not in pruned:
                continue
            p = pruned[key]
            d = p - b
            row = f"  {key:<40s}  {b:>10.4f}  {p:>10.4f}"
            if sparse_eval and key in sparse_eval:
                s = sparse_eval[key]
                diff_sp = s - p   # sparse vs pruned-dense (should be ~0)
                row += f"  {s:>10.4f}  (Δ sparse-dense: {diff_sp:+.4f})"
            logger.info(row)

        global_sp = pruned.get("sparsity", {}).get("global", float("nan"))
        logger.info(f"  {'Global sparsity achieved':<40s}: {global_sp:.2%}")
        logger.info("=" * 80)

    @staticmethod
    def _log_results(tag: str, results: Dict[str, Any]) -> None:
        logger.info(f"  [{tag}]")
        for k, v in results.items():
            if isinstance(v, (int, float)):
                logger.info(f"    {k}: {v:.4f}")
            elif isinstance(v, dict):
                pass   # nested dicts (efficiency sub-metrics) – skip verbose
            else:
                logger.info(f"    {k}: {v}")

    def _set_seed(self) -> None:
        seed = self.config.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)