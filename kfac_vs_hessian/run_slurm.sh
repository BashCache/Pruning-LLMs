#!/bin/bash
#SBATCH --job-name=tri_kfac_hessian         # ← Must include your alias
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --gres=gpu:1                          # ← Number of GPUs
#SBATCH --cpus-per-task=16                    # ← MINIMUM 4 required
#SBATCH --mem=300G
#SBATCH --time=12:00:00                       # ← Max 12:00:00 for GPU jobs
#SBATCH --output=/scratch/hrishikesh/users/tri/logs/kfac_hessian-%j.log
#SBATCH --error=/scratch/hrishikesh/users/tri/logs/kfac_hessian-%j.err

set -euo pipefail

# ── Identity & paths (hardcoded per user, never inherited from environment) ──
export USER_ALIAS=tri
export ENV_PATH=/scratch/hrishikesh/users/$USER_ALIAS/conda_envs/prune_llm
PYTHON_BIN="$ENV_PATH/bin/python"

# Export HYDRA error for full stack trace
export HYDRA_FULL_ERROR=1

# ── Shared model cache (read-only / shared HF cache) ──
export HF_HOME=/scratch/hrishikesh/users/$USER_ALIAS/hf_models

# ── Per-user caches ──
export PIP_CACHE_DIR=/scratch/hrishikesh/users/$USER_ALIAS/pip_cache
export TMPDIR=/scratch/hrishikesh/users/$USER_ALIAS/tmp

mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "/scratch/hrishikesh/users/$USER_ALIAS/logs"

module load cuda-12.1.0-gcc-11.2.0-s5o57xp       # CUDA 12.1 — use for all GPU/LLM work
module load anaconda3-2022.05-gcc-11.2.0-od5lltp  # Anaconda — use for conda/pip envs

# ── Repo & runtime setup ──
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    if [[ -d "$SLURM_SUBMIT_DIR/kfac_vs_hessian" ]]; then
        REPO_DIR="$SLURM_SUBMIT_DIR"
    elif [[ "$(basename "$SLURM_SUBMIT_DIR")" == "kfac_vs_hessian" && -d "$(dirname "$SLURM_SUBMIT_DIR")/kfac_vs_hessian" ]]; then
        REPO_DIR="$(dirname "$SLURM_SUBMIT_DIR")"
    else
        echo "ERROR: Submit from Pruning-LLMs/ or Pruning-LLMs/kfac_vs_hessian/; got SLURM_SUBMIT_DIR=$SLURM_SUBMIT_DIR" >&2
        exit 1
    fi
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$REPO_DIR"
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

CONFIG_PATH="${1:-kfac_vs_hessian/configs/default_diffusion.yaml}"
OUT_DIR="${2:-kfac_vs_hessian/results/slurm_${SLURM_JOB_ID:-local}}"
LOG_FILE="/scratch/hrishikesh/users/$USER_ALIAS/logs/kfac_hessian_${SLURM_JOB_ID:-local}.log"
mkdir -p "$OUT_DIR"

echo "Job ID: ${SLURM_JOB_ID:-local} | Node: $(hostname) | Config: $CONFIG_PATH | Out: $OUT_DIR" | tee -a "$LOG_FILE"
nvidia-smi | tee -a "$LOG_FILE"

# ── 1. Required float64 unit tests before any real run ──
"$PYTHON_BIN" -m pytest -v kfac_vs_hessian/tests/ 2>&1 | tee -a "$LOG_FILE"

# ── 2. Experiments in priority order (1-3 first, then 4-7) ──
EXPERIMENTS=(
    "exp1_curvature_fidelity"
    "exp2_importance_estimation"
    "exp3_pruning_performance"
    "exp4_timestep_analysis"
    "exp5_timestep_ablation"
    "exp6_computational_cost"
    "exp7_recovery"
)

for exp in "${EXPERIMENTS[@]}"; do
    echo "=== Running $exp ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ===" | tee -a "$LOG_FILE"
    "$PYTHON_BIN" -m "kfac_vs_hessian.experiments.$exp" \
        --config "$CONFIG_PATH" \
        --output "$OUT_DIR/${exp}.json" 2>&1 | tee -a "$LOG_FILE"
done

# ── Optional: run only a subset by commenting out experiments above, e.g. Exp 1-3 first ──
# "$PYTHON_BIN" -m kfac_vs_hessian.experiments.exp1_curvature_fidelity \
#     --config "$CONFIG_PATH" \
#     --output "$OUT_DIR/exp1_curvature_fidelity.json" 2>&1 | tee -a "$LOG_FILE"

echo "=== Completed all experiments ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ===" | tee -a "$LOG_FILE"
