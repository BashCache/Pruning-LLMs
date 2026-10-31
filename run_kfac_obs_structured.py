import argparse
import json
import logging
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import lm_eval
from lm_eval.api.model import LM

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data.diffusion_calibration import (
    _LOADERS,
    get_diffusion_calibration_loader,
    get_mask_token_id,
    get_timestep_schedule,
    masking_ratio,
)
from kfac_obs_structured import (
    PruneGroup,
    allocate_global,
    allocate_uniform,
    apply_group,
    attn_geometry,
    block_linears,
    capture_block_inputs,
    collect_factors,
    compute_group_path,
    find_blocks,
    group_requests,
    make_mask,
    run_block_cached,
    masked_diffusion_logits,
)
from timestep_strategies import STRATEGY_NAMES, get_strategy, strategy_weights
from kfac_obs_structured import PD_REPAIRS
from evaluation.eval_diffusion import LLaDiffusionLM
from evaluation.lm_eval_utils import evaluate_tasks, extract_task_metrics, headline
from utils.logging_utils import setup_logging
from utils.model_utils import load_llada_model_and_tokenizer
from compare_pruning_strategies import save_model

logger = logging.getLogger(__name__)


# ======================================================================== #
#  CLI                                                                       #
# ======================================================================== #

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Structured K-FAC OBS pruning for discrete diffusion LMs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_argument_group("Model")
    g.add_argument("--model", required=True)
    g.add_argument("--output_dir", default="./kfac_obs_structured")
    g.add_argument("--device", default="cuda")
    g.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    g.add_argument("--logit_shift", default="auto", choices=["auto", "on", "off"],
                   help="Dream predicts token i+1 at position i; 'auto' enables it for Dream.")

    g = p.add_argument_group("Pruning")
    g.add_argument("--sparsity", type=float, default=0.3,
                   help="Fraction of parameters removed from the targeted structures.")
    g.add_argument("--prune", nargs="+", default=["mlp", "attn"], choices=["mlp", "attn"])
    g.add_argument("--allocation", default="global", choices=["global", "uniform"],
                   help="'global' allocates units across groups by predicted ΔL per parameter.")
    g.add_argument("--max_group_sparsity", type=float, default=0.8,
                   help="Cap on the fraction of units removed from any single group.")
    g.add_argument("--metric", default="kfac", choices=["kfac", "identity"],
                   help="'identity' sets G = I: structured SparseGPT / layer-wise OBS baseline.")
    g.add_argument("--mlp_side", default="col", choices=["col", "row", "auto"],
                   help="col: compensate down_proj columns (A⁻¹); row: up_proj rows (G⁻¹); "
                        "auto: whichever has lower predicted ΔL per group.")
    g.add_argument("--attn_side", default="col", choices=["col", "row", "auto"],
                   help="col: compensate o_proj columns (A⁻¹); row: v_proj rows (G⁻¹).")
    g.add_argument("--damp_A", type=float, default=0.01, help="Relative damping of A.")
    g.add_argument("--damp_G", type=float, default=0.01, help="Relative damping of G.")
    g.add_argument("--mlp_step", type=int, default=128, help="Neurons removed per greedy OBS step.")
    g.add_argument("--attn_step", type=int, default=1, help="Heads removed per greedy OBS step.")
    g.add_argument("--skip_blocks", type=int, nargs="*", default=[],
                   help="Block indices never pruned.")
    g.add_argument("--sequential", action="store_true",
                   help="Re-collect factors per chunk on the partially pruned model.")
    g.add_argument("--blocks_per_pass", type=int, default=8,
                   help="Blocks whose factors are collected in one calibration pass.")
    g.add_argument("--cache_timesteps_per_sample", type=int, default=16,
                   help="Sequential + --metric identity: cache block inputs (SparseGPT-style, each block "
                        "run once) using this many of the timesteps per sample, stratified so every "
                        "timestep is used equally often.  RAM = N x seq_len x d_model x 2 bytes.  0 = no cache.")
    g.add_argument("--cache_micro_bs", type=int, default=8, help="Sequences per block forward in the cached path.")
    g.add_argument("--g_from_cache", default=None, metavar="PATH",
                   help="HYBRID sequential K-FAC: SparseGPT-style block-by-block pass (A re-collected on the "
                        "partially pruned model from cached block inputs, forward-only) with the loss-gradient "
                        "factor G taken from this DENSE-model factor cache (the file written by an earlier "
                        "--factor_cache run).  Needs --sequential --metric kfac --allocation uniform, col sides, "
                        "a weighted --t_weighting.")
    g.add_argument("--factor_cache", default=None,
                   help="One-shot only: load factors from / save factors to this .pt file.")

    g = p.add_argument_group("Calibration / diffusion")
    g.add_argument("--cal_dataset", default="c4", choices=["c4", "wikitext2"])
    g.add_argument("--cal_samples", type=int, default=128)
    g.add_argument("--cal_batch_size", type=int, default=1)
    g.add_argument("--seq_len", type=int, default=2048)
    g.add_argument("--num_timesteps", type=int, default=64)
    g.add_argument("--timestep_strategy", default="uniform", choices=["uniform", "log", "quadratic"])
    g.add_argument("--total_timesteps", type=int, default=1000)
    g.add_argument("--mask_token_id", type=int, default=None)
    g.add_argument("--t_weighting", default="uniform", metavar="STRATEGY",
                   help="How timesteps are combined in the K-FAC factors (names as in "
                        "compare_pruning_strategies.py; see timestep_strategies.py). Weighted sums "
                        "(exact, one pass): " + ", ".join(n for n in STRATEGY_NAMES if "std" not in n
                        and "volatility" not in n and n != "max_pooling") +
                        ".  Factor-level max / mean+-std (timestep-major, 2-3x factor memory): "
                        "max_pooling, " + ", ".join(n for n in STRATEGY_NAMES if "std" in n or "volatility" in n) + ".")
    g.add_argument("--alpha_min", type=float, default=None, help="log_decay: weight at t = T (default 0).")
    g.add_argument("--alpha_max", type=float, default=None, help="log_decay: weight at t = 1 (default 1).")
    g.add_argument("--fold_on_cpu", action="store_true",
                   help="max / mean+-std strategies: keep the folded state in CPU RAM instead of on the GPU.")
    g.add_argument("--weight_factors", default="both", choices=["both", "A", "G"],
                   help="Which factor(s) a WEIGHTED strategy applies to (max / mean+-std always use both).")
    g.add_argument("--clean_calibration", action="store_true",
                   help="Calibrate on unmasked sequences (single 'timestep' r = 0).  Only with "
                        "--metric identity: clean inputs have no masked tokens, hence no loss/gradients for G.")

    g = p.add_argument_group("Evaluation")
    g.add_argument("--eval_nll_datasets", nargs="*", default=["wikitext2", "c4"])
    g.add_argument("--eval_nll_seqs", type=int, default=256)
    g.add_argument("--eval_seq_len", type=int, default=128)
    g.add_argument("--eval_mask_ratios", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.9])
    g.add_argument("--eval_dense", action="store_true", help="Also evaluate the dense model first.")
    g.add_argument("--lm_eval_tasks", nargs="*",
                   default=["arc_easy", "winogrande", "piqa", "arc_challenge", "hellaswag", "boolq", "gsm8k"])
    g.add_argument("--lm_eval_limit", type=lambda x: None if x.lower() == "none" else int(x), default=None,
                   help="Examples per task (100 matches the earlier runs); 'none' = full sets.")
    g.add_argument("--lm_eval_batch_size", type=int, default=32)
    g.add_argument("--cfg", type=float, default=0.5,
                   help="Classifier-free guidance for lm-eval scoring/generation: uncond + (cfg + 1) x (cond - uncond); 0 = off. "
                        "Doubles the forward cost; keep it identical across runs you compare.")
    g.add_argument("--mc_num", type=int, default=128,
                   help="Monte Carlo masks per candidate answer.  Standard setting: mc_num 128, --lm_eval_batch_size 32; "
                        "results are only comparable between runs with the same pair.")
    g.add_argument("--lm_eval_steps", type=int, default=256,
                   help="Denoising steps for generation tasks (gsm8k); ignored by log-likelihood tasks")
    g.add_argument("--gen_length", type=int, default=512, help="New tokens per question for generation tasks")
    g.add_argument("--block_length", type=int, default=512,
                   help="Block length for generation tasks (gen_length must be a multiple; 32 is a common choice)")

    g = p.add_argument_group("Misc")
    g.add_argument("--save_model", action="store_true", help="Save the physically shrunk model.")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--log_level", default="INFO")
    g.add_argument("--log_file", default=None)
    return p.parse_args(argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ======================================================================== #
#  Evaluation                                                                #
# ======================================================================== #

@torch.no_grad()
def eval_masked_nll(model, test_ids: torch.Tensor, seq_len: int, n_seqs: int,
                    ratios: List[float], mask_token_id: int, logit_shift: bool,
                    device, seed: int = 1234) -> Dict[str, float]:
    """
    Held-out masked-diffusion cross-entropy per masked token at fixed mask
    ratios.  The mask RNG is seeded, so every model sees identical masks and
    differences between methods are paired (low variance).
    """
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    ce = {r: 0.0 for r in ratios}
    cnt = {r: 0 for r in ratios}
    n_seqs = min(n_seqs, test_ids.shape[1] // seq_len)
    for i in range(n_seqs):
        ids = test_ids[:, i * seq_len:(i + 1) * seq_len].to(device)
        for r in ratios:
            noisy, mask = make_mask(ids, r, mask_token_id, gen)
            logits = masked_diffusion_logits(model, noisy, logit_shift)
            ce[r] += F.cross_entropy(logits[mask].float(), ids[mask], reduction="sum").item()
            cnt[r] += int(mask.sum())
    per_ratio = {r: ce[r] / max(cnt[r], 1) for r in ratios}
    out = {f"nll_r{r:g}": v for r, v in per_ratio.items()}
    out["nll_avg"] = float(np.mean(list(per_ratio.values())))
    return out


def evaluate(model, tokenizer, args, mask_token_id: int, logit_shift: bool) -> Dict[str, float]:
    res: Dict[str, float] = {}
    for ds in args.eval_nll_datasets:
        _, testenc = _LOADERS[ds](0, args.eval_seq_len, tokenizer, args.seed)
        ids = testenc.input_ids if hasattr(testenc, "input_ids") else testenc
        r = eval_masked_nll(model, ids, args.eval_seq_len, args.eval_nll_seqs,
                            args.eval_mask_ratios, mask_token_id, logit_shift, args.device)
        res.update({f"{ds}_{k}": v for k, v in r.items()})
        logger.info(f"  {ds}: masked NLL avg = {r['nll_avg']:.4f}  "
                    + "  ".join(f"r={k[5:]}:{v:.3f}" for k, v in r.items() if k != "nll_avg"))
    if args.lm_eval_tasks:
        res.update(run_lm_eval(model, tokenizer, args, mask_token_id))
    return res


def run_lm_eval(model, tokenizer, args, mask_token_id: int) -> Dict[str, float]:
    """lm-eval on the in-memory model (same wrapper as run_baselines_diffusion)."""
    lm = object.__new__(LLaDiffusionLM)
    LM.__init__(lm)
    lm.model, lm.tokenizer, lm.mask_id = model, tokenizer, mask_token_id
    lm._device = torch.device(args.device)
    lm.batch_size_per_gpu = int(args.lm_eval_batch_size)
    lm.mc_num = int(args.mc_num)
    assert lm.mc_num % lm.batch_size_per_gpu == 0, "mc_num must be divisible by lm_eval_batch_size"
    lm.is_check_greedy, lm.cfg, lm.steps = False, float(args.cfg), int(args.lm_eval_steps)
    lm.gen_length, lm.block_length, lm.remasking = int(args.gen_length), int(args.block_length), "low_confidence"

    out = evaluate_tasks(lm, args.lm_eval_tasks, limit=args.lm_eval_limit)   # gsm8k: built-in 5 shots, rest zero-shot
    res = extract_task_metrics(out)
    for task in (out or {}).get("results", {}):
        res.setdefault(f"acc_{task}", headline(res, task))      # strict-match for GSM8K, acc otherwise
        stderr = res.get(f"acc_stderr_{task}", res.get(f"exact_match_stderr_strict_match_{task}", float("nan")))
        logger.info(f"  {task}: acc/em={res[f'acc_{task}']:.4f} ± {stderr:.4f}")
    return res


# ======================================================================== #
#  Pruning driver                                                            #
# ======================================================================== #

class StructuredKFACOBS:
    def __init__(self, model, args, mask_token_id: int, logit_shift: bool):
        self.model = model
        self.args = args
        self.mask_token_id = mask_token_id
        self.logit_shift = logit_shift
        self.device = torch.device(args.device)
        self.blocks = find_blocks(model)
        self.lins = [block_linears(b) for b in self.blocks]
        self.n_heads, self.n_kv, self.head_dim = attn_geometry(model, self.lins[0])
        self.use_metric = args.metric == "kfac"

        if not self.use_metric and (args.mlp_side != "col" or args.attn_side != "col"):
            raise ValueError("--metric identity only supports column compensation (G = I has no row coupling).")
        if args.attn_side != "col" and self.n_kv != self.n_heads:
            raise ValueError("Row-side attention compensation needs n_kv_heads == n_heads.")

        self.sides = {
            "mlp" : ["col", "row"] if args.mlp_side == "auto" else [args.mlp_side],
            "attn": ["col", "row"] if args.attn_side == "auto" else [args.attn_side],
        }
        self.groups: List[PruneGroup] = []
        for b, lin in enumerate(self.lins):
            if b in args.skip_blocks:
                continue
            d_model = lin["q"].in_features
            if "mlp" in args.prune:
                n = lin["down"].in_features
                self.groups.append(PruneGroup(
                    f"{b}.mlp", "mlp", b, n,
                    lin["gate"].in_features + lin["up"].in_features + lin["down"].out_features,
                    int(args.max_group_sparsity * n)))
            if "attn" in args.prune:
                kv_frac = self.n_kv / self.n_heads
                ppu = self.head_dim * (d_model + lin["o"].out_features + 2 * kv_frac * d_model)
                self.groups.append(PruneGroup(
                    f"{b}.attn", "attn", b, self.n_heads, int(ppu),
                    int(args.max_group_sparsity * self.n_heads)))
        if args.clean_calibration:
            if self.use_metric:
                raise ValueError("--clean_calibration needs --metric identity (no masked tokens -> no G).")
            self.timesteps = [0]
        else:
            self.timesteps = get_timestep_schedule(args.total_timesteps, args.num_timesteps,
                                                   args.timestep_strategy)
        if args.clean_calibration and args.t_weighting != "uniform":
            logger.info("--clean_calibration has a single timestep: ignoring --t_weighting")
        self.strategy = get_strategy("uniform" if args.clean_calibration else args.t_weighting,
                                     args.alpha_min, args.alpha_max)
        if self.strategy.kind != "weighted" and args.weight_factors != "both":
            raise ValueError(f"--weight_factors {args.weight_factors} is only for weighted strategies")
        if self.strategy.kind == "meanvar" and self.strategy.weight_tag is None and len(self.timesteps) < 2:
            raise ValueError(f"{self.strategy.name} needs at least 2 timesteps")
        self.t_weights = strategy_weights(self.strategy, self.timesteps, args.total_timesteps)
        if args.g_from_cache:
            need = []
            if not args.sequential: need.append("--sequential")
            if not self.use_metric: need.append("--metric kfac")
            if args.allocation != "uniform": need.append("--allocation uniform")
            if args.mlp_side != "col" or args.attn_side != "col": need.append("--mlp_side col --attn_side col")
            if self.strategy.kind != "weighted": need.append("a weighted --t_weighting")
            if args.cache_timesteps_per_sample <= 0: need.append("--cache_timesteps_per_sample > 0")
            if need:
                raise ValueError("--g_from_cache requires " + ", ".join(need))
        logger.info(f"timestep strategy: {self.strategy.name} ({self.strategy.kind}); weights "
                    f"{ {t: round(w, 4) for t, w in list(self.t_weights.items())[:4]} } ...")

    # ── helpers ──────────────────────────────────────────────────────── #
    def _ratio(self, t: int) -> float:
        return masking_ratio(t, self.args.total_timesteps)

    def _weights(self, t: int):
        w = self.t_weights[int(t)]
        wf = self.args.weight_factors
        return (w if wf in ("both", "A") else 1.0, w if wf in ("both", "G") else 1.0)

    def _group_size(self, kind: str) -> int:
        return 1 if kind == "mlp" else self.head_dim

    def _step(self, kind: str) -> int:
        return self.args.mlp_step if kind == "mlp" else self.args.attn_step

    def _chunks(self) -> List[List[int]]:
        bs = sorted({g.block_idx for g in self.groups})
        k = max(1, self.args.blocks_per_pass)
        return [bs[i:i + k] for i in range(0, len(bs), k)]

    def _collect(self, block_ids: List[int], sides_for, loader) -> Dict[str, torch.Tensor]:
        reqs = []
        for g in self.groups:
            if g.block_idx in block_ids:
                reqs += group_requests(g.block_idx, self.lins[g.block_idx], g.kind,
                                       sides_for(g), self.use_metric)
        seen, uniq = set(), []
        for r in reqs:
            if r.key not in seen:
                seen.add(r.key)
                uniq.append(r)
        t0 = time.time()
        facs = collect_factors(
            self.model, self.blocks, uniq, loader, self.timesteps, self._ratio, self._weights,
            self.mask_token_id, self.device, min(block_ids), max(block_ids),
            logit_shift=self.logit_shift, seed=self.args.seed + min(block_ids),
            strategy=self.strategy, fold_weights=self.t_weights,
            fold_device=torch.device("cpu") if self.args.fold_on_cpu else None,
        )
        logger.info(f"  collected {len(facs)} factors for blocks {block_ids} in {time.time() - t0:.0f}s")
        return facs

    def _paths(self, block_ids: List[int], facs: Dict[str, torch.Tensor]) -> None:
        for g in self.groups:
            if g.block_idx not in block_ids:
                continue
            for side in self.sides[g.kind]:
                g.paths[side] = compute_group_path(
                    g, side, self.lins[g.block_idx], self._to_dev(facs, g.block_idx),
                    self.use_metric, self._group_size(g.kind), self._step(g.kind),
                    self.args.damp_A, self.args.damp_G)
            logger.info(f"    {g.key}: predicted ΔL at max = "
                        + ", ".join(f"{s}={p.cum_cost[-1]:.4e}" for s, p in g.paths.items()))

    def _to_dev(self, facs: Dict[str, torch.Tensor], block_idx: int) -> Dict[str, torch.Tensor]:
        p = f"{block_idx}."
        return {k: v.to(self.device) for k, v in facs.items() if k.startswith(p)}

    def _apply(self, block_ids: List[int], facs, alloc, side_of) -> None:
        for g in self.groups:
            if g.block_idx not in block_ids:
                continue
            side = side_of[g.key]
            info = apply_group(
                g, side, alloc[g.key], self.lins[g.block_idx], self._to_dev(facs, g.block_idx),
                self.use_metric, self._group_size(g.kind), self._step(g.kind),
                self.args.damp_A, self.args.damp_G, self.n_heads, self.n_kv, self.head_dim)
            self.report[g.key] = {"units_removed": info["removed"], "n_units": g.n_units,
                                  "side": side, "pred_dL": info["pred_dL"]}
            logger.info(f"    {g.key}: removed {info['removed']}/{g.n_units} ({side}), "
                        f"pred ΔL={info['pred_dL']:.4e}")
            torch.cuda.empty_cache()

    def _run_cached_sequential(self, loader) -> Dict:
        """
        SparseGPT schedule: cache every calibration sequence's input to the current
        block; per block, accumulate A, prune, then push the cache through the pruned
        block.  Each block runs twice per sequence instead of re-running the prefix.
        """
        a = self.args
        alloc = allocate_uniform(self.groups, a.sparsity)
        side_of = {g.key: self.sides[g.kind][0] for g in self.groups}
        per_sample = 1 if a.clean_calibration else a.cache_timesteps_per_sample
        cache = capture_block_inputs(
            self.model, self.blocks, loader, self.timesteps, per_sample, self._ratio,
            self.mask_token_id, self.device, a.cache_micro_bs, a.seed)
        g_store = self._load_dense_g() if self.use_metric else {}
        desc = "K-FAC blocks (sequential A, dense G)" if self.use_metric else "SparseGPT-structured blocks"
        for b in tqdm(range(len(self.blocks)), desc=desc, unit="block"):
            reqs, g_keys = [], []
            for g in self.groups:
                if g.block_idx == b:
                    rs = group_requests(b, self.lins[b], g.kind, [side_of[g.key]], self.use_metric)
                    reqs += [r for r in rs if r.kind == "A"]       # A needs only forward passes
                    g_keys += [r.key for r in rs if r.kind == "G"]  # G comes from the dense-model cache
            if reqs:
                facs = run_block_cached(self.blocks[b], cache, self.device, reqs, self._weights)
                for k in g_keys:
                    facs[k] = g_store[k]
                self._apply([b], facs, alloc, side_of)
                del facs
            run_block_cached(self.blocks[b], cache, self.device, propagate=True)
            torch.cuda.empty_cache()
        self.cache = cache          # kept for tests; freed by the caller
        return {"groups": self.report, "curves": {},
                "cache": {"sequences": int(cache.states.shape[0]), "timesteps_per_sample": per_sample},
                "g_from_cache": self.args.g_from_cache if self.use_metric else None}

    def _load_dense_g(self) -> Dict[str, torch.Tensor]:
        """G factors (dense-model, whole-calibration) for the hybrid path; reads only the G tensors."""
        path = self.args.g_from_cache
        if not path:
            raise ValueError("--metric kfac with the cached sequential path needs --g_from_cache")
        self._check_cache_meta(path)
        store = torch.load(path, map_location="cpu", mmap=True)
        g_store = {k: v.clone() for k, v in store.items() if k.endswith(".G")}
        del store
        blocks = {gr.block_idx for gr in self.groups}
        missing = sorted({f"{b}.{r}.G" for b in blocks for r in ("down", "o")} - set(g_store))
        if missing:
            raise KeyError(f"{path} lacks G factors {missing[:4]}... (was it collected with --metric kfac, col sides?)")
        logger.info(f"loaded {len(g_store)} dense-model G factors "
                    f"({sum(v.numel() * 4 for v in g_store.values()) / 2**30:.1f} GiB) from {path}")
        return g_store

    # ── factor-cache safety ──────────────────────────────────────────── #
    def _cache_meta(self) -> Dict:
        a = self.args
        s = self.strategy
        return {
            "t_strategy": s.name,
            "alpha": [s.alpha_min, s.alpha_max] if s.weight_tag == "log_decay" else None,
            "weight_factors": a.weight_factors if s.kind == "weighted" else "both",
            "timesteps": list(self.timesteps), "total_timesteps": a.total_timesteps,
            "cal_dataset": a.cal_dataset,
            "cal_samples": a.cal_samples, "seq_len": a.seq_len, "metric": a.metric,
            "sides": {k: list(v) for k, v in self.sides.items()},
        }

    def _check_cache_meta(self, path: str) -> None:
        """Refuse to reuse statistics built with different settings (the .pt itself carries none)."""
        mp = path + ".meta.json"
        if not os.path.isfile(mp):
            logger.warning(f"{path} has no .meta.json: cannot verify it matches this run's "
                           f"strategy/calibration settings (uniform, C4 128x2048, 64 timesteps assumed)")
            return
        saved = json.load(open(mp))
        diffs = []
        for k, v in self._cache_meta().items():
            if k == "sides":
                if not all(set(vs) <= set(saved.get("sides", {}).get(kind, [])) for kind, vs in v.items()):
                    diffs.append(f"sides: cache {saved.get('sides')} lacks {v}")
            elif saved.get(k) != v:
                diffs.append(f"{k}: cache={saved.get(k)!r} this run={v!r}")
        if diffs:
            raise ValueError(f"--factor_cache {path} was built with different settings:\n  "
                             + "\n  ".join(diffs) + "\nUse another --factor_cache path.")

    # ── main ─────────────────────────────────────────────────────────── #
    def run(self, loader) -> Dict:
        a = self.args
        self.report: Dict[str, Dict] = {}
        need_paths = a.allocation == "global" or a.mlp_side == "auto" or a.attn_side == "auto"
        if (a.sequential and (not self.use_metric or a.g_from_cache) and not need_paths
                and a.cache_timesteps_per_sample > 0):
            if self.strategy.kind == "weighted":
                return self._run_cached_sequential(loader)
            logger.info(f"{self.strategy.name} needs per-timestep factors: using the uncached sequential path")
        all_sides = lambda g: self.sides[g.kind]
        store: Dict[str, torch.Tensor] = {}

        if a.factor_cache and os.path.isfile(a.factor_cache) and not a.sequential:
            self._check_cache_meta(a.factor_cache)
            logger.info(f"Loading factors from {a.factor_cache}")
            store = torch.load(a.factor_cache, map_location="cpu")

        # ── Phase 1: factors on the dense model (+ OBS cost curves) ─────── #
        if not a.sequential or need_paths:
            for chunk in self._chunks():
                facs = ({k: v for k, v in store.items() if int(k.split(".")[0]) in chunk}
                        if store else None) or self._collect(chunk, all_sides, loader)
                if need_paths:
                    self._paths(chunk, facs)
                if not a.sequential:
                    store.update({k: v.cpu() for k, v in facs.items()})
                del facs
                torch.cuda.empty_cache()
            if a.factor_cache and not a.sequential and not os.path.isfile(a.factor_cache):
                torch.save(store, a.factor_cache)
                with open(a.factor_cache + ".meta.json", "w") as f:
                    json.dump(self._cache_meta(), f, indent=2)
                logger.info(f"Saved factors to {a.factor_cache} (+ .meta.json)")

        # ── Allocation and side choice ──────────────────────────────────── #
        alloc = (allocate_global(self.groups, a.sparsity) if a.allocation == "global"
                 else allocate_uniform(self.groups, a.sparsity))
        side_of = {}
        for g in self.groups:
            side_of[g.key] = (g.best_side_at(alloc[g.key])[0] if len(self.sides[g.kind]) > 1
                              else self.sides[g.kind][0])
        if need_paths:
            pred = sum(g.paths[side_of[g.key]].cost_at(alloc[g.key]) for g in self.groups)
            logger.info(f"Allocation ({a.allocation}): total predicted ΔL = {pred:.4e}")

        # ── Phase 2: remove units with compensation ─────────────────────── #
        for chunk in self._chunks():
            if a.sequential:
                facs = self._collect(chunk, lambda g: [side_of[g.key]], loader)
            else:
                facs = {k: v for k, v in store.items() if int(k.split(".")[0]) in chunk}
            self._apply(chunk, facs, alloc, side_of)
            del facs
        store.clear()

        curves = {g.key: {s: {"n_removed": p.n_removed, "cum_cost": p.cum_cost}
                          for s, p in g.paths.items()} for g in self.groups}
        return {"groups": self.report, "curves": curves}


def measure_sparsity(model) -> Dict[str, float]:
    """
    Zero-weight fractions under the three conventions in use:
      block_linear_sparsity : attention + MLP linears (what --sparsity budgets)
      all_linear_sparsity   : every nn.Linear incl. lm_head (what run_baselines_diffusion reports)
      model_sparsity        : fraction of ALL parameters (embeddings, norms, lm_head included)
      model_sparsity_excl_embeddings / _and_head : the same with the embedding table (and output head) left out
    """
    blocks = find_blocks(model)
    zero = total = 0
    for b in blocks:
        for mod in block_linears(b).values():
            w = mod.weight.data
            zero += int((w == 0).sum())
            total += w.numel()
    all_zero, all_total = 0, 0
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            all_zero += int((m.weight.data == 0).sum())
            all_total += m.weight.numel()
    n_params = sum(p.numel() for p in model.parameters())
    emb_params = sum(p.numel() for m in model.modules() if isinstance(m, torch.nn.Embedding)
                     for p in m.parameters(recurse=False))
    head_lin = [m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
                and not any(t in f".{n}." for t in (".blocks.", ".layers.", ".h."))]
    head_params = sum(m.weight.numel() for m in head_lin)
    head_zero = sum(int((m.weight.data == 0).sum()) for m in head_lin)
    return {
        "block_linear_sparsity": zero / max(total, 1),
        "all_linear_sparsity": all_zero / max(all_total, 1),
        "model_sparsity": all_zero / max(n_params, 1),   # non-linear params are never zeroed
        "model_sparsity_excl_embeddings": all_zero / max(n_params - emb_params, 1),
        "model_sparsity_excl_embeddings_and_head": (all_zero - head_zero) / max(n_params - emb_params - head_params, 1),
        "block_linear_params_removed": zero,
    }


# ======================================================================== #
#  Entry point                                                               #
# ======================================================================== #

def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.log_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_file)), exist_ok=True)
    setup_logging(level=args.log_level, log_file=args.log_file)
    set_seed(args.seed)
    logger.info("Arguments: " + json.dumps(vars(args), default=str))

    model, tokenizer = load_llada_model_and_tokenizer(
        model_path_or_config=args.model, dtype=args.dtype, device=args.device,
        trust_remote_code=True,
    )
    model.tokenizer = tokenizer
    model.eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)

    mask_token_id = (args.mask_token_id or getattr(model.config, "mask_token_id", None)
                     or get_mask_token_id(tokenizer))
    model_type = str(getattr(model.config, "model_type", "")).lower()
    logit_shift = args.logit_shift == "on" or (args.logit_shift == "auto" and "dream" in model_type)
    logger.info(f"mask_token_id={mask_token_id}  logit_shift={logit_shift}")

    results: Dict = {"args": vars(args)}
    if args.eval_dense:
        logger.info("Evaluating dense model ...")
        results["dense"] = evaluate(model, tokenizer, args, mask_token_id, logit_shift)

    loader = get_diffusion_calibration_loader(
        dataset_name=args.cal_dataset, num_samples=args.cal_samples, seq_len=args.seq_len,
        batch_size=args.cal_batch_size, seed=args.seed, tokenizer=tokenizer,
    )
    t0 = time.time()
    pruner = StructuredKFACOBS(model, args, mask_token_id, logit_shift)
    results.update(pruner.run(loader))
    results["t_strategy"] = {"name": pruner.strategy.name, "kind": pruner.strategy.kind}
    results["pd_repairs"] = list(PD_REPAIRS)     # factors that were indefinite and needed extra jitter
    pruner.cache = None                     # release the cached block inputs before eval
    results["prune_time_s"] = time.time() - t0
    results["sparsity"] = measure_sparsity(model)
    logger.info(f"Pruning done in {results['prune_time_s']:.0f}s; {results['sparsity']}")

    logger.info("Evaluating pruned model ...")
    results["pruned"] = evaluate(model, tokenizer, args, mask_token_id, logit_shift)

    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results written to {args.output_dir}/results.json")

    if args.save_model:
        save_model(model, os.path.join(args.output_dir, "model"), tokenizer=tokenizer, save=True)


if __name__ == "__main__":
    main()
