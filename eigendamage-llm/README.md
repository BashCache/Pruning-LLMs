# EigenDamage-Style Pruning for LLMs

An implementation of **EigenDamage-inspired pruning** for decoder-only LLMs using K-FAC-style curvature estimation, eigenbasis saliency scoring, and two distinct structured pruning strategies.

## Method Overview

Notation follows the EigenDamage paper (Wang et al. ICML 2019):
- **A** = input activation covariance  (`E[aaᵀ]`)
- **S** = output gradient covariance   (`E[ssᵀ]`)
- K-FAC Fisher ≈ `A ⊗ S`
- Eigenbasis: `F = (Q_S ⊗ Q_A)(Λ_S ⊗ Λ_A)(Q_S ⊗ Q_A)ᵀ`

For each target linear layer:
1. Estimate K-FAC factors `A` and `S` from calibration data.
2. Compute truncated eigendecompositions: `A ≈ Q_A Λ_A Q_Aᵀ`, `S ≈ Q_S Λ_S Q_Sᵀ`.
3. In the eigenbasis, the Kronecker-factored Fisher is ~diagonal, so OBD-style saliency is accurate without compensation.

### Structured Pruning — Two Variants (both implemented and compared)

**Option (a) — True EigenDamage Bottleneck (primary, `bottleneck.py`)**:
- Reparameterize: `W = Q_A W' Q_Sᵀ` (exact identity, since Q_A, Q_S are orthogonal).
- Score rows/columns of `W'` by Algorithm 2: `Θ_r = λ_S[r] · (θ_r)ᵀ A θ_r`.
- Drop low-curvature eigen-directions and deploy as three-matrix bottleneck: `x → Q_Aᵀ → W'_pruned → Q_S → output`.
- **No OBS compensation needed** — pruning stays in the eigenbasis where curvature is diagonal.
- This reparameterization is internal to each layer's weight tensor and is **unaffected by GELU/SiLU/LayerNorm** in neighboring layers.

**Option (b) — Literal Group Removal (`structured_removal.py`)**:
- Score groups (FFN neurons, attention heads) via eigenbasis saliency, but map the decision back to the original basis and physically remove weight rows/columns.
- **OBS-style compensation required** (decisions execute in the correlated original basis).
- Produces a genuinely smaller dense model directly compatible with standard inference code.
- Uses the shared `dependency_graph.py` for atomic group removal.

### Unstructured / N:M Pruning (`unstructured.py`)

- Score individual weights in the eigenbasis (where OBD diagonal approximation is accurate).
- Map saliency back to the original basis; prune there.
- Apply **OBS-style sequential compensation** after each column (required — pruning in the correlated original basis).
- Targets: 50%, 60%, 70% sparsity, plus 2:4 semi-structured.

## Supported Models

| Model | Architecture | Purpose |
|---|---|---|
| `EleutherAI/pythia-410m` | GPT-NeoX | Fast prototype |
| `EleutherAI/pythia-1.4b` | GPT-NeoX | Prototype at scale |
| `meta-llama/Llama-2-7b-hf` | Llama | Primary experiment |
| `meta-llama/Llama-2-13b-hf` | Llama | Optional scale-up |

## Repo Structure

```
eigendamage-llm/
├── README.md
├── requirements.txt
├── pyproject.toml
├── configs/                      # YAML experiment configs per model/method/sparsity
├── src/
│   ├── data/
│   │   ├── calibration.py        # C4 sampling, SparseGPT protocol (seed=0, 128 seqs, 2048 tok)
│   │   └── eval_data.py          # WikiText2/PTB/C4-eval loaders
│   ├── kfac/
│   │   ├── hooks.py              # Forward/backward hooks, empirical Fisher; A and S accumulation
│   │   ├── factors.py            # A/S estimation, randomized eigendecomp, damping; EigenFactors(Q_A, Q_S, ...)
│   │   └── saliency.py           # Eigenbasis scoring + original-basis mapping (unstructured + literal-removal paths)
│   ├── prune/
│   │   ├── dependency_graph.py   # FFN neuron + attention head grouping (shared by structured_removal + LLM-Pruner baseline)
│   │   ├── unstructured.py       # OBS-style sequential pruning + compensation
│   │   ├── bottleneck.py         # True EigenDamage: EigenBottleneckLinear, Algorithm 2 scoring (Option a)
│   │   ├── structured_removal.py # Literal group removal (Option b): dependency-map-based, OBS compensation
│   │   └── baselines/
│   │       ├── magnitude.py
│   │       ├── wanda.py
│   │       ├── sparsegpt.py
│   │       └── llm_pruner.py
│   ├── recovery/
│   │   └── lora_finetune.py      # LoRA recovery, one-shot + iterative
│   └── eval/
│       ├── perplexity.py         # Sliding-window PPL (SparseGPT protocol)
│       └── zero_shot.py          # lm-eval-harness wrapper (7 tasks)
├── tests/
│   ├── test_basis_mapping.py     # Synthetic eigenbasis saliency consistency test (critical)
│   ├── test_bottleneck_reparam.py# Bottleneck reparameterization identity + shape test (critical)
│   ├── test_dependency_graph.py  # Group removal shape-consistency test
│   ├── test_eigendecomp_quality.py# Eigendecomposition accuracy & quality across all models
│   └── test_obs_compensation.py  # OBS compensation math verification
├── scripts/
│   ├── run_calibration.py        # Download/cache C4 calibration data
│   ├── run_pruning.py            # Main pruning driver (takes config YAML)
│   ├── run_recovery.py           # LoRA recovery driver
│   └── run_eval.py               # Evaluation → results/results.csv
└── results/                      # Auto-generated CSV per experiment cell
```

## Quick Start

```bash
pip install -e .
pip install -r requirements.txt

# 1. Cache calibration data (run once)
python scripts/run_calibration.py --model EleutherAI/pythia-410m --seed 0

# 2. Prune (unstructured)
python scripts/run_pruning.py --config configs/pythia_410m_unstructured.yaml \
    --method eigenbasis --sparsity 0.5

# 3. Prune (bottleneck structured, Option a)
python scripts/run_pruning.py --config configs/pythia_410m_structured.yaml \
    --method bottleneck --compression 0.35

# 4. Prune (literal removal, Option b)
python scripts/run_pruning.py --config configs/pythia_410m_structured.yaml \
    --method structured_removal --compression 0.35

# 5. LoRA recovery
python scripts/run_recovery.py --pruned_model results/pythia_410m_eigenbasis_50/ \
    --steps 500 --lora_rank 8

# 6. Evaluate
python scripts/run_eval.py --model results/pythia_410m_eigenbasis_50/ \
    --output results/results.csv
```

## Calibration Protocol

Matches SparseGPT/GPTQ exactly for comparability:
- **Dataset**: C4 (`allenai/c4`, en subset)
- **# sequences**: 128
- **Sequence length**: 2048 tokens
- **Seed**: 0 (matches SparseGPT paper)
- Calibration data cached to `calib_data.pt` — all methods use **identical** inputs

## Experiment Matrix

| Method | Sparsity Type | Targets | Recovery |
|---|---|---|---|
| Magnitude (baseline) | Unstructured | 50/60/70% | Before + after LoRA |
| Wanda (baseline) | Unstructured | 50/60/70% | Before + after LoRA |
| SparseGPT (baseline) | Unstructured, 2:4 | 50/60/70%, 2:4 | Before + after LoRA |
| **Ours (eigenbasis-OBS)** | Unstructured, 2:4 | 50/60/70%, 2:4 | Before + after LoRA, one-shot + iterative |
| LLM-Pruner (baseline) | Structured | 20/35/50% | Before + after LoRA |
| **Ours — Option (a): bottleneck** | Structured | 20/35/50% (nominal + net) | Before + after LoRA, one-shot + iterative |
| **Ours — Option (b): literal removal** | Structured | 20/35/50% | Before + after LoRA, one-shot + iterative |

Run each cell on Pythia-1.4B first (fast sanity pass), then the full matrix on Llama-2-7B (primary reported results).

## Key Correctness Properties

1. **Bottleneck identity** (`test_bottleneck_reparam.py`): `W = Q_S @ W_core @ Q_Aᵀ` holds exactly before pruning.
2. **Basis consistency** (`test_basis_mapping.py`): saliency decisions in eigenbasis map consistently to the original basis.
3. **OBS compensation** (`test_obs_compensation.py`): sequential update reduces quadratic loss vs. one-shot pruning.
4. **Group atomicity** (`test_dependency_graph.py`): coupled weight slices (gate/up/down_proj FFN, q/k/v/o_proj attention) always have consistent shapes after removal.

## Known Risks (flagged per spec)

- If truncated eigendecomp rank `k` materially changes saliency rankings vs. full eigendecomp on the prototype model, this is a real finding and will be reported explicitly.
- The bottleneck variant (Option a) retains `Q_A`/`Q_S` as extra parameters — at low compression ratios, this can eat the parameter savings. Net compression is always reported separately from nominal rank reduction.
- GQA/MQA architectures break the 1-head-per-slice attention grouping. This is flagged in `dependency_graph.py` with a clear error rather than silently mis-grouping.
- If Option (b)'s literal-removal scoring doesn't outperform LLM-Pruner, that is a legitimate negative result — reported honestly.

## References

- LeCun, Denker, Solla. *Optimal Brain Damage*. NeurIPS 1990.
- Hassibi, Stork, Wolff. *Optimal Brain Surgeon*. 1993.
- Wang, Grosse, Fidler, Zhang. *EigenDamage: Structured Pruning in the Kronecker-Factored Eigenbasis*. ICML 2019.
- Frantar, Alistarh. *SparseGPT*. 2023.
- Sun et al. *Wanda*. 2023.
- Ma et al. *LLM-Pruner*. NeurIPS 2023.
- Martens, Grosse. *K-FAC*. ICML 2015.
