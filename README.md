# Structured Pruning of Diffusion LMs with Kronecker-Factored OBD

Structured pruning of discrete (masked) diffusion language models using **Kronecker-factored Optimal Brain
Damage (K-FAC OBD)**. Calibration activations and gradients are collected across diffusion timesteps, turned into
per-unit saliency scores, aggregated over time with a timestep-weighting strategy, and used to remove whole MLP
neurons and attention heads/channels.

| | |
|---|---|
| **Models** | LLaDA-8B-Instruct, LLaDA-8B-Base (`GSAI-ML/...`), Dream-v0-Base-7B (`Dream-org/...`) |
| **Pruning unit** | MLP intermediate neurons (gate/up rows + down columns) and attention heads or channels (Q/K/V rows + O columns) |
| **Sparsity allocation** | layer-wise uniform (every layer pruned by the same ratio) or global (one threshold across the whole model) |
| **Calibration** | C4 or WikiText-2, 128 sequences x 2048 tokens, 64 timesteps spaced over T = 1000, linear masking ratio r(t) = t / T |
| **Evaluation** | perplexity (WikiText-2, C4) and lm-eval tasks via Monte Carlo ELBO scoring |

---

## Method in one minute

For a linear layer `W` (d_out x d_in), K-FAC approximates the Hessian as `A ⊗ G`, where `A` is the input-activation
covariance and `G` the output-gradient covariance. Using only the diagonals, the OBD saliency of a unit is

```
row i    : s_i = 0.5 * G_ii * (W A W^T)_ii        (output neuron / head, for up/gate/q/k/v)
column j : s_j = 0.5 * A_jj * (W^T G W)_jj        (input channel, for down/o)
```

Scores are computed **per layer and per timestep**, then aggregated across timesteps with a strategy such as
`sum`, `log_decay`, `snr_weighted` or `max_pooling` (all listed below). Units that belong together are scored
jointly so that removing one never leaves a dangling weight:

- **MLP**: neuron `k` = row `k` of `gate_proj`/`up_proj` and column `k` of `down_proj`.
- **Attention**: a head (or channel) = the matching rows of `q/k/v_proj` and columns of `o_proj`.

Pruning zeroes the weights in place (shapes are unchanged); `--save_model` physically shrinks the checkpoint.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## Pipeline for LLaDA

The workflow has four stages: (1) collect K-FAC statistics and score, (2) compare strategies / apply pruning /
evaluate, (3) optionally recover with LoRA finetuning, (4) evaluate.

### 1. Collect activations and gradients, compute and store scores

`run_diffusion.py` runs the calibration pass over the 64 timesteps, stores the per-timestep K-FAC statistics,
computes OBD scores, aggregates them, prunes, evaluates and saves the model.

```bash
python run_diffusion.py \
    --model GSAI-ML/LLaDA-8B-Instruct \
    --output_dir ./llada_pruned_log_decay \
    --device cuda \
    --dtype bfloat16 \
    --sparsity 0.3 \
    --sparsity_type structured \
    --sparsity_scope global \
    --cal_dataset c4 \
    --cal_samples 128 \
    --cal_batch_size 2 \
    --seq_len 2048 \
    --num_timesteps 64 \
    --timestep_strategy uniform \
    --total_timesteps 1000 \
    --agg_method log_decay \
    --alpha_min 0.0 \
    --alpha_max 1.0 \
    --damp 1e-3 \
    --score_dir ./llada_scores_eigen_kfac_obd \
    --eval_datasets c4 \
    --eval_tasks arc_easy arc_challenge winogrande piqa \
    --eval_seq_len 1024 \
    --eval_batch_size 2 \
    --seed 42
```

What gets written:

| Artifact | Location |
|---|---|
| Per-timestep K-FAC statistics (`.pt`, input to stage 2) | `<output_dir>/kfac_store_diag.pt` (override with `--kfac_save_path`) |
| Raw per-timestep scores (`.pkl`) | `<score_dir>/pruning_scores_INVERSE.pkl` (default `<output_dir>/scores`) |
| Pruned model + tokenizer | `<output_dir>` (skip with `--no_save`) |

Key options:

| Flag | Meaning |
|---|---|
| `--method` | `kfac_obd_diffusion` (default), `kfac_obd_trajectory`, `kfac_obs_diffusion`, `kfac_obd_iterative` |
| `--sparsity_scope` | `global`, `local` or `layerwise_custom` |
| `--num_timesteps`, `--timestep_strategy` | how many calibration timesteps, spaced `uniform` / `log` / `quadratic` over `[1, total_timesteps]` |
| `--agg_method` | timestep aggregation: `sum`, `mean`, `log_decay`, `inv_linear`, `inv_quadratic`, `exp_decay`, `cosine_decay`, `snr`, ... |
| `--alpha_min` / `--alpha_max` | weight at t = T / t = 1 for `log_decay` |
| `--damp` | Hessian damping |
| `--layers_to_prune` / `--layers_to_skip` | substring filters on layer names (e.g. `--layers_to_skip attn_out`) |

### 2. Compare strategies, prune and evaluate from stored statistics

`compare_pruning_strategies.py` re-uses the stored K-FAC statistics, so trying a new timestep strategy or sparsity
does **not** repeat the expensive calibration pass. For every strategy it restores the dense weights, prunes,
evaluates, and writes `strategy_comparison.json` and a plot to `--output_dir`.

**Global allocation** (one score threshold across the whole model):

```bash
python compare_pruning_strategies.py \
    --model GSAI-ML/LLaDA-8B-Instruct \
    --kfac_store ./llada_pruned_log_decay/kfac_store_diag.pt \
    --global_sparsity 0.3 \
    --total_timesteps 1000 \
    --strategies max_pooling snr_weighted \
    --coupling_mode sum \
    --attn_coupling_mode channel \
    --lm_eval_steps 256 \
    --lm_eval_limit 100 \
    --output_dir ./strategy_comparison_results_global_30
```

**Layer-wise uniform allocation** (every layer loses the same fraction): drop `--global_sparsity` and use
`--sparsity` instead:

```bash
python compare_pruning_strategies.py \
    --model GSAI-ML/LLaDA-8B-Instruct \
    --kfac_store ./llada_pruned_log_decay/kfac_store_diag.pt \
    --sparsity 0.3 \
    --strategies snr_weighted \
    --coupling_mode sum \
    --attn_coupling_mode channel \
    --output_dir ./strategy_comparison_results_uniform_30
```

Useful flags:

| Flag | Meaning |
|---|---|
| `--sparsity R` | per-layer ratio, layer-wise uniform |
| `--global_sparsity R` | remove the lowest-scoring `R` of all structured units model-wide (overrides `--sparsity`) |
| `--strategies ...` | subset of strategies; omit to run all (see list below) |
| `--coupling_mode` | how up/gate and down scores of an MLP neuron are combined: `sum` (canonical OBD damage), `arithmetic`, `geometric`, `harmonic` |
| `--attn_coupling_mode` | `head` (whole heads), `channel` (coupled channels across Q/K/V/O) or `none` (independent rows) |
| `--scores_pkl` | optional pre-computed raw scores (skips score computation) |
| `--lm_eval_tasks`, `--lm_eval_limit` | downstream tasks and samples per task (`--lm_eval_limit None` for the full sets) |
| `--mc_num`, `--lm_eval_batch_size` | Monte Carlo ELBO settings; default 128 / 32 (`mc_num` must be divisible by the batch size) |
| `--cfg` | classifier-free guidance for scoring/generation (default 0.5; 0 disables) |
| `--save_model` | physically shrink and save each pruned model |
| `--layers_to_skip` | e.g. `attn q_proj k_proj v_proj attn_out` to leave attention untouched |

**Timestep strategies:** `sum`, `mean`, `log_decay_a0_1`, `log_decay_a1_0`, `log_decay_reversed`, `sqrt_decay`,
`linear_ramp`, `inv_linear`, `inv_quadratic`, `exp_decay`, `cosine_decay`, `gaussian_bandpass`,
`triangular_window`, `mask_entropy`, `snr_weighted`, `max_pooling`, `softmax_weighted`, `topk_mean_25`,
`mean_plus_1p0std`, `mean_minus_0p5std`.

### 3. Recover with LoRA finetuning (optional)

```bash
CUDA_VISIBLE_DEVICES=1 python utils/finetune_llada_lora.py \
    --model_name_or_path ./llada_base_50_snr_weighted \
    --tokenizer_name_or_path "GSAI-ML/LLaDA-8B-Base" \
    --dataset mixed \
    --num_c4_samples 1000 \
    --num_wiki_samples 1000 \
    --seq_len 2048 \
    --batch_size 1 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-4 \
    --num_epochs 3 \
    --output_dir ./finetuned_models/finetuned_pruned_llada_base_50 \
    --merge_and_save \
    --bf16
```

- `--dataset`: `c4`, `wikitext2`, `alpaca`, `mixed` (C4 + WikiText-2) or `mixed_alpaca` (adds Alpaca).
- Training uses the masked-diffusion loss on `[MASK]` positions with `t ~ U(1, T)`; the base model stays frozen in
  bf16 and only the LoRA adapters train (no quantization).
- Output: `best_checkpoint/`, `final_adapter/`, `checkpoint-step-*/`, and `merged_model/` with `--merge_and_save`.
- Merging adds the LoRA update into the base weights, so the pruned zero rows/columns become non-zero in the merged
  model. Evaluate the pruned model plus the adapter (`--peft_model`) if you need the sparsity preserved.

### 4. Evaluate

```bash
CUDA_VISIBLE_DEVICES=0 python diffusion_eval_and_vis/eval_diffusion.py \
    --model ./strategy_comparison_results_global_30/model_snr_weighted \
    --peft_model ./finetuned_models/finetuned_pruned_llada_base_30/best_checkpoint \
    --tasks winogrande arc_easy arc_challenge piqa \
    --batch_size 32 \
    --mc_num 32 \
    --ppl_datasets c4 \
    --output_path ./strategy_llada_base_30_finetuned_snr
```

Drop `--peft_model` to evaluate a pruned model without an adapter. Pass `--tasks none` or `--ppl_datasets none`
to skip either part.

---

## Pipeline for Dream

The same four stages, with Dream-specific scripts:

| Stage | Script |
|---|---|
| 1. collect + score + prune | `run_diffusion_dream.py` |
| 2. compare strategies | `compare_pruning_strategies_dream.py` |
| 3. LoRA finetune | `utils/finetune_dream_lora.py` |
| 4. evaluate | `diffusion_eval_and_vis/eval_dream.py` |

```bash
python run_diffusion_dream.py \
    --model Dream-org/Dream-v0-Base-7B \
    --output_dir ./dream_pruned \
    --sparsity 0.3 \
    --cal_dataset c4 --cal_samples 128 --seq_len 2048 \
    --num_timesteps 64 --total_timesteps 1000 \
    --agg_method log_decay
```

Dream predicts token `i` at position `i-1`, so its loss and scoring shift the logits by one position, and the first
and last tokens are never masked. These differences are handled inside the Dream scripts. Run `--help` on any
script for its full set of options.

---

## Evaluation protocol

- **Log-likelihood tasks** (ARC-Easy, ARC-Challenge, Winogrande, PIQA, HellaSwag, BoolQ, OpenBookQA): Monte Carlo
  estimate of the diffusion ELBO. Standard setting is `mc_num 128` with batch size 32 and `cfg 0.5`.
- **GSM8K** (generation): uses lm-eval's built-in 5-shot prompt; every other task is zero-shot.
- **Perplexity**: WikiText-2 and C4, evaluated with the same Monte Carlo ELBO.
- **Sparsity reporting**: `--sparsity` and `--global_sparsity` set the fraction of *structured units* pruned inside
  the transformer blocks. Embeddings and the output head are untouched, so the whole-model parameter reduction is
  smaller. The compare scripts report the zero-weight fraction over the block linears, over all linears, and over
  the whole model (with and without embeddings).

---

## Other methods in this repository

| Script | What it does |
|---|---|
| `run_kfac_obs_structured.py` | K-FAC **OBS** structured pruning with weight updates (SparseGPT-style compensation); experiment launchers in `experiments/kfac_obs/` |
| `run_baselines_diffusion.py` | WANDA / SparseGPT-style baselines on LLaDA |
| `collect_sink_kfac.py` | K-FAC statistics collection with attention-sink handling |

---

## Repository layout

```
run_diffusion.py / run_diffusion_dream.py          stage 1: calibrate, score, prune (LLaDA / Dream)
compare_pruning_strategies[_dream].py              stage 2: compare timestep strategies from stored statistics
run_kfac_obs_structured.py, kfac_obs_structured.py K-FAC OBS with weight updates
run_baselines_diffusion.py                         baselines
collectors/        K-FAC statistics collectors (activations A, gradients G, per timestep)
methods/           pruners registered by name (kfac_obd_diffusion, kfac_obs_diffusion, wanda, sparsegpt)
metrics/           per-timestep score store and aggregation
data/              calibration data, diffusion masking and the shared diffusion loss
diffusion_eval_and_vis/  LLaDA / Dream evaluation, generation and lm-eval helpers
utils/             finetuning scripts, model loading, sparsity and pruning helpers
config/, core/     configuration dataclasses, pruner base class and registry
experiments/       experiment launch scripts
```
