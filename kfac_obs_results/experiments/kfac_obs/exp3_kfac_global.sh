#!/usr/bin/env bash
# Experiment 3: K-FAC score + column-side OBS compensation, GLOBAL allocation.
# Same statistics as experiment 2 (loaded from its cache, no calibration pass): units are
# removed where the predicted loss increase per parameter is lowest, anywhere in the model,
# until SPARSITY of the MLP + attention parameters are gone (cap: 80% of any one layer).
# SPARSITY=0.33 (default) removes 33% of block parameters = 30.7% of all nn.Linear weights
# incl. lm_head, the convention of the older runs (target 0.33 -> reported 0.307).
# For reference: 0.30 -> 27.9%, 0.322 -> 30.0% on that measure; 0.3038 = experiments 1/2.
# Per-layer counts are written to results.json ("groups").  Full lm-eval sets.
#
# The cache is NOT validated against the flags: it must come from the same calibration
# settings (C4, 128x2048, 64 uniform timesteps, --t_weighting uniform, col-side K-FAC).
#
# Usage: CUDA_VISIBLE_DEVICES=0 bash experiments/kfac_obs/exp3_kfac_global.sh
#        or wait for a free GPU: MIN_FREE_MIB=30000 nohup setsid bash \
#            experiments/kfac_obs/launch_when_gpu_free.sh experiments/kfac_obs/exp3_kfac_global.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."

SPARSITY=${SPARSITY:-0.33}
TAG=$(python3 -c "print(int(round(float('$SPARSITY')*100)))")
OUT=kfac_obs_struct_results/llada-instruct/sparsity_30/exp3_kfac_global_s${TAG}
CACHE=kfac_obs_struct_results/llada-instruct/factors_c4_2048_64t_uniform_col_kfac.pt
[[ -f "$CACHE" ]] || { echo "missing statistics cache: $CACHE (run experiment 2 first)"; exit 1; }
mkdir -p "$OUT"

${PYTHON:-.venv/bin/python} -u run_kfac_obs_structured.py \
    --model GSAI-ML/LLaDA-8B-Instruct \
    --output_dir "$OUT" \
    --sparsity "$SPARSITY" \
    --metric kfac \
    --allocation global \
    --max_group_sparsity 0.8 \
    --mlp_side col --attn_side col \
    --t_weighting uniform \
    --blocks_per_pass 8 \
    --factor_cache "$CACHE" \
    --lm_eval_limit None \
    --log_file "$OUT/run.log" \
    "$@"
