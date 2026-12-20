#!/usr/bin/env bash
# prune -> LoRA fine-tune (2 epochs) -> perplexity eval (WikiText-2, C4) -> upload to Hugging Face
# for LLaDA-Base and Dream-Base at 20/30/40% global structured sparsity, with 5 timestep-weighting strategies:
#   inv_linear | linear_ramp | max_pooling | uniform (mean) | reciprocal_linear_ramp (T_max / t)
#
# Usage:
#   bash run_new_strategies_pipeline.sh                    # everything: 2 families x 3 sparsities x 5 strategies = 30 runs
#   VERIFY=1 bash run_new_strategies_pipeline.sh           # FIRST: re-prune snr_weighted @20% and diff layer widths vs the released repos
#   FAMILIES="llada" SPARSITIES="20" STRATEGIES="uniform" bash run_new_strategies_pipeline.sh   # a subset
#
# Env overrides (defaults in brackets):
#   FAMILIES [llada dream]  SPARSITIES [20 30 40]  STRATEGIES [all five]  PARALLEL [1]
#   WORK [./new_strategy_runs]  KEEP_WEIGHTS [0]  UPLOAD [1]  HF_ORG [BashCache]  PRIVATE [0]
#   DATASET [mixed]  NUM_C4 [1000]  NUM_WIKI [1000]  EPOCHS [2]  SEQ_LEN [2048]  COUPLING [sum]
#
# DISK: each run writes one pruned checkpoint (~14 GB) before it is uploaded and deleted (KEEP_WEIGHTS=0).
# /home was 99% full (22 GB free) when this was written, so point WORK at a bigger volume and keep PARALLEL=1
# unless you have ~15 GB free per parallel run. The script aborts if WORK has < MIN_FREE_GB (30) free.
#
# Resumable: finished runs leave $WORK/done/<tag>; rerun the same command to continue.
set -u
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && source .venv/bin/activate

FAMILIES=${FAMILIES:-"llada dream"}
SPARSITIES=${SPARSITIES:-"20 30 40"}
STRATEGIES=${STRATEGIES:-"inv_linear linear_ramp max_pooling uniform reciprocal_linear_ramp"}
PARALLEL=${PARALLEL:-1}
WORK=${WORK:-./new_strategy_runs}
KEEP_WEIGHTS=${KEEP_WEIGHTS:-0}
UPLOAD=${UPLOAD:-1}
HF_ORG=${HF_ORG:-BashCache}
PRIVATE=${PRIVATE:-0}            # existing BashCache/temp-* repos are public
VERIFY=${VERIFY:-0}
MIN_FREE_GB=${MIN_FREE_GB:-30}

# --- fine-tune config: README recipe (r16/alpha32/dropout .05, lr 2e-4, bs1 x ga4, seq 2048, mixed C4+WikiText-2) with 2 epochs.
#     Attention is adapted through --mask_pruned_attention, which reproduces the released adapters' target modules.
DATASET=${DATASET:-mixed}; NUM_C4=${NUM_C4:-1000}; NUM_WIKI=${NUM_WIKI:-1000}
EPOCHS=${EPOCHS:-2}; SEQ_LEN=${SEQ_LEN:-2048}
# --- prune config
COUPLING=${COUPLING:-sum}      # also the default of both compare scripts
TOTAL_T=${TOTAL_T:-1000}
# --- eval config (perplexity only; seq len per family as used earlier: LLaDA 1024, Dream 512), mc_num 128
MC_NUM=${MC_NUM:-128}; EVAL_BS=${EVAL_BS:-32}

export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$WORK"/{done,logs,results,adapters}
free_gb=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9')
if [ "${free_gb:-0}" -lt "$MIN_FREE_GB" ]; then
  echo "ERROR: only ${free_gb}G free on $WORK (need >= ${MIN_FREE_GB}G). Set WORK to a bigger volume." >&2; exit 1
fi
# fail early (not after hours of fine-tuning) if uploads are on but there is no usable HF login
if [ "$UPLOAD" = 1 ] && [ "$VERIFY" != 1 ]; then
  python3 -c "from huggingface_hub import HfApi; print('HF user:', HfApi().whoami()['name'])" \
    || { echo "ERROR: not logged in to Hugging Face (run: hf auth login) or set UPLOAD=0." >&2; exit 1; }
fi

fam_cfg() {   # sets: BASE_MODEL KFAC SCRIPT_PRUNE (unused: compare_new_strategies.py wraps it) SCRIPT_FT SCRIPT_EVAL PRUNE_EXTRA EVAL_SEQ RELEASED
  case $1 in
    llada)
      BASE_MODEL=GSAI-ML/LLaDA-8B-Base
      KFAC=activations_gradients_pt_files/kfac_store_activations_gradients_backup_2048_ctxlength_64timesteps_llada_base.pt
      SCRIPT_PRUNE=compare_pruning_strategies.py; SCRIPT_FT=utils/finetune_llada_lora.py; SCRIPT_EVAL=evaluation/eval_diffusion.py
      PRUNE_EXTRA=(--attn_coupling_mode channel)               # released LLaDA-Base: q/k/v rows + attn_out cols zeroed in matching channels
      EVAL_SEQ=1024; RELEASED=${HF_ORG}/temp-llada-base-20-snr-weighted ;;
    dream)
      BASE_MODEL=Dream-org/Dream-v0-Base-7B
      KFAC=activations_gradients_pt_files/kfac_store_activations_gradients_backup_2048_ctxlength_64timesteps_dream_base.pt
      SCRIPT_PRUNE=compare_pruning_strategies_dream.py; SCRIPT_FT=utils/finetune_dream_lora.py; SCRIPT_EVAL=evaluation/eval_dream.py
      PRUNE_EXTRA=(--attn_coupling_mode head --skip_baseline_eval)  # attention is pruned (GQA: head-wise; lm_head stays dense)
      EVAL_SEQ=512; RELEASED=${HF_ORG}/temp-dream-base-20-snr-weighted-v2 ;;
    *) echo "unknown family $1" >&2; return 1 ;;
  esac
}

prune_stage() {   # $1=family $2=sparsity% $3=strategy $4=outdir
  fam_cfg "$1" || return 1
  python compare_new_strategies.py --family "$1" --skip_eval --model "$BASE_MODEL" --kfac_store "$KFAC" \
      --global_sparsity "$(python3 -c "print($2/100)")" --total_timesteps "$TOTAL_T" \
      --coupling_mode "$COUPLING" "${PRUNE_EXTRA[@]}" \
      --strategies "$3" --save_model --skip_eval --output_dir "$4"
}

if [ "$VERIFY" = 1 ]; then
  # Re-prune snr_weighted @20% for each family and compare per-layer MLP widths with the released repo.
  for fam in $FAMILIES; do
    fam_cfg "$fam" || exit 1
    out=$WORK/verify_$fam
    prune_stage "$fam" 20 snr_weighted "$out" > "$WORK/logs/verify_$fam.log" 2>&1 || { echo "[$fam] prune failed, see $WORK/logs/verify_$fam.log"; continue; }
    python3 - "$out/model_snr_weighted/config.json" "$RELEASED" "$fam" <<'PY'
import json, sys
from huggingface_hub import hf_hub_download
mine = json.load(open(sys.argv[1])); ref = json.load(open(hf_hub_download(sys.argv[2], "config.json")))
key = "mlp_hidden_sizes" if "mlp_hidden_sizes" in ref else "intermediate_sizes"
a = list(mine[key].values()) if isinstance(mine[key], dict) else mine[key]
b = list(ref[key].values()) if isinstance(ref[key], dict) else ref[key]
diff = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
print(f"[{sys.argv[3]}] widths identical: {not diff}  (layers differing: {len(diff)}/{len(b)}; "
      f"total kept: mine {sum(a)} vs released {sum(b)})")
for i, x, y in diff[:8]: print(f"    layer {i}: mine {x} vs released {y}")
PY
    [ "$KEEP_WEIGHTS" = 1 ] || rm -rf "$out"
  done
  exit 0
fi

run_one() {   # $1=family $2=sparsity% $3=strategy
  fam=$1; sp=$2; strat=$3
  fam_cfg "$fam" || return 1
  slug=${strat//_/-}
  tag=${fam}_base_${sp}_${slug}
  [ -f "$WORK/done/$tag" ] && { echo "[skip]  $tag (done)"; return 0; }
  log=$WORK/logs/$tag.log
  prune_dir=$WORK/prune/$tag; ft_dir=$WORK/ft/$tag
  weights=$prune_dir/model_$strat
  echo "[start] $tag"

  { echo "== PRUNE"; prune_stage "$fam" "$sp" "$strat" "$prune_dir"; } >> "$log" 2>&1 \
    && [ -d "$weights" ] || { echo "[FAIL]  $tag: prune (see $log)"; return 1; }

  rm -rf "$ft_dir"   # never pick up a stale best_checkpoint from an earlier failed attempt
  extra_ft=()
  [ "$fam" = llada ] && extra_ft=(--tokenizer_name_or_path "$BASE_MODEL")
  { echo "== FINETUNE"; python "$SCRIPT_FT" --model_name_or_path "$weights" "${extra_ft[@]}" \
      --dataset "$DATASET" --num_c4_samples "$NUM_C4" --num_wiki_samples "$NUM_WIKI" \
      --seq_len "$SEQ_LEN" --batch_size 1 --gradient_accumulation_steps 4 --learning_rate 2e-4 \
      --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 --mask_pruned_attention \
      --num_epochs "$EPOCHS" --bf16 --output_dir "$ft_dir"; } >> "$log" 2>&1 \
    || { echo "[FAIL]  $tag: finetune (see $log)"; return 1; }

  adapter=$ft_dir/best_checkpoint
  [ -f "$adapter/adapter_model.safetensors" ] || adapter=$ft_dir/final_adapter
  [ -f "$adapter/adapter_model.safetensors" ] || { echo "[FAIL]  $tag: no adapter found in $ft_dir"; return 1; }

  { echo "== EVAL ($adapter)"; python "$SCRIPT_EVAL" --model "$weights" --peft_model "$adapter" \
      --tasks none --ppl_datasets wikitext2 c4 --ppl_seq_len "$EVAL_SEQ" \
      --batch_size "$EVAL_BS" --mc_num "$MC_NUM" --results_json "$WORK/results/$tag.json"; } >> "$log" 2>&1 \
    || { echo "[FAIL]  $tag: eval (see $log)"; return 1; }

  mkdir -p "$WORK/adapters/$tag"; cp -r "$adapter"/. "$WORK/adapters/$tag"/

  if [ "$UPLOAD" = 1 ]; then
    w_repo=$HF_ORG/${fam}-base-${sp}-${slug}-weighted
    a_repo=${w_repo}-adapters
    python3 - "$w_repo" "$weights" "$a_repo" "$adapter" "$PRIVATE" >> "$log" 2>&1 <<'PY'
import sys
from huggingface_hub import HfApi
w_repo, w_dir, a_repo, a_dir, private = sys.argv[1:6]
api = HfApi()
for repo, d in ((w_repo, w_dir), (a_repo, a_dir)):
    api.create_repo(repo, repo_type="model", private=(private == "1"), exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="model", folder_path=d,
                      ignore_patterns=["optimizer*", "*.pt", "rng_state*", "training_args*", "__pycache__/*"])
    print("uploaded", repo)
PY
    [ $? -eq 0 ] || { echo "[FAIL]  $tag: upload (local files kept in $WORK; see $log)"; return 1; }
  fi

  [ "$KEEP_WEIGHTS" = 1 ] || rm -rf "$prune_dir" "$ft_dir"
  touch "$WORK/done/$tag"
  echo "[done]  $tag"
}
export -f run_one prune_stage fam_cfg
export WORK UPLOAD HF_ORG PRIVATE KEEP_WEIGHTS DATASET NUM_C4 NUM_WIKI EPOCHS SEQ_LEN COUPLING TOTAL_T MC_NUM EVAL_BS

for fam in $FAMILIES; do for sp in $SPARSITIES; do for st in $STRATEGIES; do echo "$fam $sp $st"; done; done; done \
  | xargs -P "$PARALLEL" -L 1 bash -c 'run_one "$0" "$1" "$2"'

# --- summary table
python3 - "$WORK/results" <<'PY'
import glob, json, os, sys
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
    r = json.load(open(f)); rows.append((os.path.basename(f)[:-5], r.get("perplexity_wikitext2"), r.get("perplexity_c4")))
if rows:
    print(f"\n{'run':<48}{'wikitext2':>12}{'c4':>12}")
    for n, w, c in rows: print(f"{n:<48}{w if w is None else round(w,3)!s:>12}{c if c is None else round(c,3)!s:>12}")
PY
echo "Logs: $WORK/logs   Results: $WORK/results   Adapters: $WORK/adapters"
