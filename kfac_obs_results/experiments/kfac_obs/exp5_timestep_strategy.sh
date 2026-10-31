#!/usr/bin/env bash
# Experiment 5: K-FAC OBS with a timestep strategy (names as in compare_pruning_strategies.py).
# Column-side compensation, same calibration as experiments 2/3 (C4, 128x2048, 64 uniform timesteps).
#
#   STRATEGY=snr_weighted ALLOC=global SPARSITY=0.33 bash experiments/kfac_obs/exp5_timestep_strategy.sh
#
# Weighted strategies (snr, snr_weighted, sqrt_snr, inv_linear, exp_decay, log_decay_*, ...):
#   one calibration pass, any BLOCKS_PER_PASS.
# Factor-level strategies (max_pooling, mean_plus_*std, *_relative_volatility):
#   timestep-major pass, ~2x (max) / ~3x (mean+-std) factor memory: use a small BLOCKS_PER_PASS
#   (L40S 46 GB: 2; RTX PRO 6000 96 GB: 8-16) or add --fold_on_cpu.
# The factor cache is keyed by strategy; a .meta.json beside it makes a mismatched reuse fail loudly,
# so the SAME cache serves both ALLOC=uniform and ALLOC=global afterwards.
set -euo pipefail
cd "$(dirname "$0")/../.."

STRATEGY=${STRATEGY:?set STRATEGY, e.g. snr_weighted}
ALLOC=${ALLOC:-global}
SPARSITY=${SPARSITY:-0.33}
TAG=$(python3 -c "print(int(round(float('$SPARSITY')*100)))")
BASE=kfac_obs_struct_results/llada-instruct
CACHE=$BASE/factors_c4_2048_64t_${STRATEGY}_col_kfac.pt
OUT=$BASE/sparsity_30/exp5_${STRATEGY}_${ALLOC}_s${TAG}
mkdir -p "$OUT"

${PYTHON:-.venv/bin/python} -u run_kfac_obs_structured.py \
    --model GSAI-ML/LLaDA-8B-Instruct \
    --output_dir "$OUT" \
    --sparsity "$SPARSITY" \
    --metric kfac \
    --allocation "$ALLOC" \
    --mlp_side col --attn_side col \
    --t_weighting "$STRATEGY" \
    --blocks_per_pass "${BLOCKS_PER_PASS:-8}" \
    --factor_cache "$CACHE" \
    --lm_eval_limit None \
    --log_file "$OUT/run.log" \
    "$@"
