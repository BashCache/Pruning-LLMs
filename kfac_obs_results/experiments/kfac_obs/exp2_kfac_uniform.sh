#!/usr/bin/env bash
# Experiment 2: K-FAC score (w_cᵀ G w_c / [A⁻¹]_cc), column-side OBS compensation
# (down_proj / attn_out via A⁻¹), uniform 30% per layer (3686/12288 neurons, 10/32 heads),
# one-shot factors from the dense model, uniform timestep weighting.
#
# Calibration matches the earlier LLaDA runs: C4, 128 x 2048 tokens, 64 uniform
# timesteps over T=1000, linear masking.  Eval: masked NLL (wikitext2, c4) and
# lm-eval arc_easy/winogrande/piqa/arc_challenge with limit 100, mc_num 32.
#
# The factor cache (~26 GB) is reused by experiment 3 (global allocation).
#
# Usage: CUDA_VISIBLE_DEVICES=0 bash experiments/kfac_obs/exp2_kfac_uniform.sh
#        On a 96 GB GPU (RTX PRO 6000): BLOCKS_PER_PASS=32 (one calibration pass instead of four).
#        Extra flags are passed through, e.g. ... exp2_kfac_uniform.sh --lm_eval_limit None
set -euo pipefail
cd "$(dirname "$0")/../.."

OUT=kfac_obs_struct_results/llada-instruct/sparsity_30/exp2_kfac_uniform
CACHE=kfac_obs_struct_results/llada-instruct/factors_c4_2048_64t_uniform_col_kfac.pt
mkdir -p "$OUT"

${PYTHON:-.venv/bin/python} -u run_kfac_obs_structured.py \
    --model GSAI-ML/LLaDA-8B-Instruct \
    --output_dir "$OUT" \
    --sparsity 0.3 \
    --metric kfac \
    --allocation uniform \
    --mlp_side col --attn_side col \
    --t_weighting uniform \
    --blocks_per_pass "${BLOCKS_PER_PASS:-8}" \
    --factor_cache "$CACHE" \
    --log_file "$OUT/run.log" \
    "$@"
