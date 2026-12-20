"""
compare_new_strategies.py
=========================
Runs compare_pruning_strategies.py (LLaDA) or compare_pruning_strategies_dream.py (Dream) UNCHANGED, with three additions
that live only in this file:

  * two extra timestep strategies
        uniform                 equal weight on every timestep (PruningScoreStore 'mean')
        reciprocal_linear_ramp  w(t) = T_max / t   (the reciprocal of linear_ramp; t is clamped to >= 1)
  * --skip_eval                 prune (and --save_model) without evaluating perplexity

Everything else (all other flags, defaults, pruning logic, saving) is the original script's. Two extra flags come first:

    python compare_new_strategies.py --family {llada,dream} [--skip_eval] <the original script's flags...>

e.g.
    python compare_new_strategies.py --family llada --skip_eval \\
        --model GSAI-ML/LLaDA-8B-Base --kfac_store <store.pt> --global_sparsity 0.2 --total_timesteps 1000 \\
        --coupling_mode sum --attn_coupling_mode channel --strategies uniform --save_model --output_dir out

Note: the original scripts default --coupling_mode to geometric; pass --coupling_mode sum explicitly where you want it.
Weights follow each family's own convention (LLaDA: unnormalised, T_max = max calibration timestep; Dream: normalised,
T_max = max(total_timesteps, max timestep), floored at 1e-8), so reciprocal_linear_ramp matches how that script builds
linear_ramp / inv_linear.
"""

import argparse
import importlib
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

NEW_STRATEGIES = [
    {"name": "uniform", "method": "mean", "kwargs": {}},
    {"name": "reciprocal_linear_ramp", "method": "sum", "kwargs": {}, "_custom": "reciprocal_linear_ramp"},
]
FAMILY_MODULE = {"llada": "compare_pruning_strategies", "dream": "compare_pruning_strategies_dream"}


def _reciprocal_weights(family, timesteps, total_timesteps):
    if family == "llada":      # same convention as the LLaDA script's linear_ramp / inv_linear
        T_max = float(max(timesteps)) if timesteps else float(total_timesteps)
        return {t: T_max / max(float(t), 1.0) for t in timesteps}
    T_max = max(total_timesteps, max(timesteps))      # Dream: normalised weights
    raw = {t: max(1e-8, T_max / max(float(t), 1.0)) for t in timesteps}
    total = sum(raw.values())
    return {t: v / total for t, v in raw.items()}


def main() -> None:
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--family", choices=sorted(FAMILY_MODULE), required=True)
    own.add_argument("--skip_eval", action="store_true")
    own_args, rest = own.parse_known_args()
    if "-h" in rest or "--help" in rest:
        print(__doc__)
    sys.argv = [sys.argv[0]] + rest            # the original parse_args() must not see our flags

    mod = importlib.import_module(FAMILY_MODULE[own_args.family])

    orig_make_strategies = mod.make_strategies
    orig_build_weights = mod._build_custom_weights
    orig_parse_args = mod.parse_args

    def make_strategies(*a, **kw):
        have = {s["name"] for s in orig_make_strategies(*a, **kw)}
        return list(orig_make_strategies(*a, **kw)) + [s for s in NEW_STRATEGIES if s["name"] not in have]

    def build_weights(tag, timesteps, total_timesteps=1000):
        if tag == "reciprocal_linear_ramp":
            return _reciprocal_weights(own_args.family, list(timesteps), total_timesteps)
        return orig_build_weights(tag, timesteps, total_timesteps)

    def parse_args():
        args = orig_parse_args()
        if own_args.skip_eval:
            args.eval_datasets = []                # no perplexity evaluation at all
        return args

    mod.make_strategies = make_strategies
    mod._build_custom_weights = build_weights
    mod.parse_args = parse_args
    mod.main()


if __name__ == "__main__":
    main()
