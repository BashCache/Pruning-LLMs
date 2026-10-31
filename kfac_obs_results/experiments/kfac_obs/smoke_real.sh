#!/usr/bin/env bash
# ON THE VM: ~15 min end-to-end check on the real LLaDA-8B (also downloads the model, ~16 GB).
# Tiny calibration (2 x 512 tokens, 2 timesteps), global allocation (exercises the OBS
# cost curves), short NLL eval and 10 arc_easy examples.  Results are meaningless; it only
# proves hooks, memory, lm-eval and the JSON output work before the multi-hour run.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-.venv/bin/python}
mkdir -p kfac_obs_struct_results/smoke
$PYTHON -u run_kfac_obs_structured.py \
    --model GSAI-ML/LLaDA-8B-Instruct \
    --output_dir kfac_obs_struct_results/smoke \
    --sparsity 0.3 --allocation global \
    --cal_samples 2 --seq_len 512 --num_timesteps 2 --blocks_per_pass 32 \
    --eval_nll_seqs 8 --lm_eval_tasks arc_easy --lm_eval_limit 10 \
    --log_file kfac_obs_struct_results/smoke/run.log
echo "SMOKE OK -> kfac_obs_struct_results/smoke/results.json"
