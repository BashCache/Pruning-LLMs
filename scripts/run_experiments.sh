#!/bin/bash
# Run all pruning experiments on iLLaDA-8B-Instruct
# Memory-constrained: 6GB VRAM, ~12GB RAM
# Uses device_map=auto with max_memory to split across CPU/GPU

set -e

MODEL="./models/iLLaDA-8B-Instruct"
OUTPUT_BASE="./results/illada8b"
DEVICE="cuda"
DTYPE="bfloat16"
CAL_SAMPLES=4
CAL_SEQ_LEN=128
EFF_SEQ_LEN=64
EFF_BATCH=1
EFF_REPEATS=2
EFF_WARMUP=1
SPARSITY=0.5

COMMON_ARGS="--model $MODEL --device $DEVICE --dtype $DTYPE \
  --cal_samples $CAL_SAMPLES --cal_seq_len $CAL_SEQ_LEN \
  --eff_seq_len $EFF_SEQ_LEN --eff_batch_size $EFF_BATCH \
  --eff_warmup $EFF_WARMUP --eff_repeats $EFF_REPEATS \
  --sparsity $SPARSITY --sparsity_type unstructured \
  --eval_datasets wikitext2 --eval_tasks \
  --no_generate --no_save \
  --method_kwargs max_gpu_mem=3GB"

mkdir -p ${OUTPUT_BASE}

echo "========================================"
echo "Experiment 1: Wanda baseline"
echo "========================================"
python run.py $COMMON_ARGS \
  --method wanda \
  --output_dir ${OUTPUT_BASE}/wanda_50 \
  2>&1 | tee ${OUTPUT_BASE}/wanda_50.log

echo "========================================"
echo "Experiment 2: SparseGPT baseline"
echo "========================================"
python run.py $COMMON_ARGS \
  --method sparsegpt \
  --output_dir ${OUTPUT_BASE}/sparsegpt_50 \
  2>&1 | tee ${OUTPUT_BASE}/sparsegpt_50.log

echo "========================================"
echo "Experiment 3: Sink-Aware Wanda"
echo "========================================"
python run.py $COMMON_ARGS \
  --method sink_aware \
  --method_kwargs max_gpu_mem=3GB diffusion_steps=20 sample_interval=5 mask_id=5 sink_std=2.0 sink_alpha=5.0 \
  --output_dir ${OUTPUT_BASE}/sink_aware_50 \
  2>&1 | tee ${OUTPUT_BASE}/sink_aware_50.log

echo "========================================"
echo "Experiment 4: Sink-Aware SparseGPT"
echo "========================================"
python run.py $COMMON_ARGS \
  --method sink_aware_sgpt \
  --method_kwargs max_gpu_mem=3GB diffusion_steps=20 sample_interval=5 mask_id=5 sink_std=2.0 sink_alpha=5.0 \
  --output_dir ${OUTPUT_BASE}/sink_aware_sgpt_50 \
  2>&1 | tee ${OUTPUT_BASE}/sink_aware_sgpt_50.log

echo "========================================"
echo "Experiment 5: EigenDamage (OBD)"
echo "========================================"
python run.py $COMMON_ARGS \
  --method eigen_damage \
  --method_kwargs max_gpu_mem=3GB fisher_type=true eps=1e-10 normalize=true prune_ratio_limit=0.75 \
  --output_dir ${OUTPUT_BASE}/eigen_damage_50 \
  2>&1 | tee ${OUTPUT_BASE}/eigen_damage_50.log

echo "========================================"
echo "All experiments complete!"
echo "========================================"
