#!/usr/bin/env bash
# Full PixArt-Sigma-512 K-FAC-OBD pruning pipeline:
#   1 collect   calibration stats (512 COCO + 512 CC3M, 20 DPM steps, CFG 4.5)
#   2 prune     snr_clip (min-SNR-5 timestep weighting) x 20/25/30 %
#   3 eval0     eval dense + pruned (20 steps, CFG 4.0, COCO-5k + Flickr-1k)
#   4 finetune  recovery fine-tuning of every pruned model + dense control (5000 steps)
#   5 eval1     eval the fine-tuned checkpoints (step 5000)
#
# Usage:
#   bash run_pixart_pipeline.sh <gpu> [stages]
#   bash run_pixart_pipeline.sh 1                      # default: finetune,eval1, on GPU 1
#   bash run_pixart_pipeline.sh 1 collect,prune        # calibration + pruning (done 2026-12-12)
#   bash run_pixart_pipeline.sh 1 eval0                # dense + pruned eval (done 2026-12-12)
#   bash run_pixart_pipeline.sh 1 collect,prune,eval0,finetune,eval1   # everything
#   nohup bash run_pixart_pipeline.sh 1 > /scratch/tris/pixart_prune/logs/pipeline.log 2>&1 &
#
# Env overrides: RUNS="snr_clip_layer_sum_s0.2 ..." (pruned runs to eval / fine-tune),
#                FT_DATASETS="coco,sharegpt4v" (or "sharegpt4v"), FT_STEPS=5000,
#                FT_DENSE=1 (set 0 to skip the dense fine-tuning control),
#                FT_TASK=1.0 (0 = pure output KD), FT_KD=1.0 (eps KD weight, 0 = off),
#                FT_LR=2e-5, FT_WARMUP=200, FT_NOVB=0 (1 = drop VLB term).
# Every stage is safe to re-run: caches are reused, fine-tuning uses --resume.
set -euo pipefail

GPU=${1:?usage: bash run_pixart_pipeline.sh <gpu> [stages]}
STAGES=${2:-finetune,eval1}        # default: fine-tune + eval fine-tuned (collect/prune/eval0 done)

cd "$(dirname "$(readlink -f "$0")")"
export HF_HOME=/scratch/tris/hf_cache
export TORCH_HOME=/scratch/tris/torch_cache   # torch-fidelity Inception weights (eval)
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # GPUs are shared; reduce fragmentation OOMs
PY=/home/trisanu2/Pruning/.venv-dit/bin/python
R=/scratch/tris/pixart_prune
MODE=real_cfg4.5_steps20
P=$R/pruned/$MODE
FT=$R/finetuned/$MODE
FT_DATASETS=${FT_DATASETS:-coco,sharegpt4v}
FT_STEPS=${FT_STEPS:-5000}
FT_DENSE=${FT_DENSE:-1}
FT_TASK=${FT_TASK:-1.0}             # L_task weight (set 0 for pure output KD)
FT_KD=${FT_KD:-1.0}                 # KD weight: L = FT_TASK * L_task + FT_KD * MSE(student_eps, teacher_eps); 0 = off
FT_LR=${FT_LR:-2e-5}
FT_WARMUP=${FT_WARMUP:-200}
FT_NOVB=${FT_NOVB:-0}
if [[ $(printf '%g' "$FT_KD") == 0 ]]; then KDTAG=task; else KDTAG=kd$(printf '%g' "$FT_KD"); fi
TWTAG=$([[ $(printf '%g' "$FT_TASK") == 1 ]] && echo "" || echo "_tw$(printf '%g' "$FT_TASK")")
VBTAG=$([[ $FT_NOVB == 1 ]] && echo "_novb" || echo "")
TAG=ft_${KDTAG}${TWTAG}${VBTAG}_n10000_bs64_lr$(printf '%g' "$FT_LR")_seed0   # must match finetune_pixart.ft_tag()
RUNS=${RUNS:-"snr_clip_layer_sum_s0.2 snr_clip_layer_sum_s0.25 snr_clip_layer_sum_s0.3"}
LOG=$R/logs
mkdir -p "$LOG"

has() { [[ ",$STAGES," == *",$1,"* ]]; }
say() { echo "[$(date '+%F %T')] $*"; }
join() { local IFS=,; echo "$*"; }

say "GPU=$GPU stages=$STAGES runs=[$RUNS]"

if has collect; then
  say "stage 1: calibration -> $LOG/collect.log"
  $PY collect_calibration_pixart.py --output_dir $R/kfac --data_dir $R/data \
    --seed 42 --calib_per_dataset 512 --num_steps 20 --cfg_scale 4.5 --batch_size 4 \
    > "$LOG/collect.log" 2>&1
fi

if has prune; then
  say "stage 2: prune -> $LOG/prune.log"
  $PY prune_pixart.py --kfac_store $R/kfac/$MODE/kfac_store_diag.pt \
    --output_dir $R/pruned --strategy snr_clip --sparsity 0.2,0.25,0.3 \
    > "$LOG/prune.log" 2>&1
fi

if has eval0; then
  say "stage 3: eval dense -> $LOG/eval_dense.log"
  $PY eval_pixart.py --dense --data_dir $R/data --eval_dir $R/eval > "$LOG/eval_dense.log" 2>&1
  dirs=(); for r in $RUNS; do dirs+=("$P/$r"); done
  say "stage 3: eval pruned -> $LOG/eval_pruned.log"
  $PY eval_pixart.py --run_dir "$(join "${dirs[@]}")" --data_dir $R/data --eval_dir $R/eval \
    > "$LOG/eval_pruned.log" 2>&1
fi

if has finetune; then
  FT_EXTRA=(--datasets "$FT_DATASETS" --task_weight "$FT_TASK" --kd_alpha "$FT_KD" --lr "$FT_LR" --warmup_steps "$FT_WARMUP")
  [[ $FT_NOVB == 1 ]] && FT_EXTRA+=(--no_vb)
  for r in $RUNS; do
    say "stage 4: fine-tune $r -> $LOG/ft_$r.log"
    $PY finetune_pixart.py --run_dir $P/$r --steps $FT_STEPS --save_steps 1000,2500,$FT_STEPS \
      --grad_checkpointing --resume --encode_batch 8 "${FT_EXTRA[@]}" > "$LOG/ft_$r.log" 2>&1
  done
  if [[ $FT_DENSE == 1 ]]; then
    say "stage 4: fine-tune dense control -> $LOG/ft_dense.log"
    $PY finetune_pixart.py --dense --steps $FT_STEPS --save_steps 1000,2500,$FT_STEPS \
      --grad_checkpointing --resume --encode_batch 8 "${FT_EXTRA[@]}" > "$LOG/ft_dense.log" 2>&1
  fi
fi

if has eval1; then
  dirs=(); for r in $RUNS; do dirs+=("$FT/${r}__${TAG}_step$FT_STEPS"); done
  [[ $FT_DENSE == 1 ]] && dirs+=("$R/finetuned/dense/dense__${TAG}_step$FT_STEPS")
  say "stage 5: eval fine-tuned -> $LOG/eval_finetuned.log"
  $PY eval_pixart.py --run_dir "$(join "${dirs[@]}")" --data_dir $R/data --eval_dir $R/eval \
    > "$LOG/eval_finetuned.log" 2>&1
fi

say "done. results: $R/eval/results/"
