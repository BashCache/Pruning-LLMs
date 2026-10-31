#!/usr/bin/env bash
# Experiment 1: structured SparseGPT baseline = layer-wise OBS (G = I).
#   score  ‖w_c‖² / [A⁻¹]_cc,  compensation via A⁻¹ on down_proj / attn_out columns,
#   uniform 30% per layer (3686/12288 neurons, 10/32 heads).
# Exact SparseGPT schedule: block inputs of every calibration sequence are cached
# (CPU RAM); per block: accumulate A -> prune -> push the cache through the pruned
# block.  Every block is calibrated on the model with all earlier blocks pruned.
#
# Calibration: C4, 128 x 2048 tokens.  Masked (default): 64-step uniform grid over
# T=1000, linear masking, 16 timesteps per sample (stratified; each timestep used by
# 32 samples) -> 2048 cached sequences, ~34 GB RAM.  CLEAN=1: unmasked sequences
# (128 cached, ~2 GB), like the original SparseGPT / the old 'plain' baseline.
# Eval identical to exp2: masked NLL (wikitext2, c4) + lm-eval (4 tasks, limit 100).
#
# Usage: CUDA_VISIBLE_DEVICES=0 bash experiments/kfac_obs/exp1_sparsegpt_struct.sh
#        CUDA_VISIBLE_DEVICES=1 CLEAN=1 bash experiments/kfac_obs/exp1_sparsegpt_struct.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

if [[ "${CLEAN:-0}" == "1" ]]; then
    TAG=clean; EXTRA=(--clean_calibration)
else
    TAG=masked; EXTRA=(--cache_timesteps_per_sample "${TIMESTEPS_PER_SAMPLE:-16}")
fi
OUT=kfac_obs_struct_results/llada-instruct/sparsity_30/exp1_sparsegpt_struct_${TAG}
mkdir -p "$OUT"

${PYTHON:-.venv/bin/python} -u run_kfac_obs_structured.py \
    --model GSAI-ML/LLaDA-8B-Instruct \
    --output_dir "$OUT" \
    --sparsity 0.3 \
    --metric identity \
    --allocation uniform \
    --mlp_side col --attn_side col \
    --sequential \
    --t_weighting uniform \
    "${EXTRA[@]}" \
    --log_file "$OUT/run.log"
