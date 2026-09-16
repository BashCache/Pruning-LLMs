# Methodology, findings, and next steps

How every number in the analysis reports was computed, what the results mean, and
what the evidence supports doing next.

## 1. What was measured

### 1.1 The model

LLaDA-8B (instruct variant), a masked-diffusion language model. Instead of
generating tokens left to right, it starts from a fully masked sequence and
repeatedly predicts all remaining masked positions, revealing the most confident
ones. Each model call happens at a diffusion timestep `t` where the masked
fraction is approximately `t/1000`: `t ≈ 1000` means the sequence is almost
fully masked (the start of denoising) and `t ≈ 0` means it is almost clean
(the end). Generation therefore runs from high `t` down to low `t`.

The transformer has 32 blocks. Each block contains 7 linear layers:

- Attention: `q_proj`, `k_proj`, `v_proj`, `attn_out` (a.k.a. `o_proj`)
- Gated MLP: `ff_proj` (gate), `up_proj`, `ff_out` (down)

That gives 32 x 7 = **224 linear layers** in every capture.

### 1.2 The importance score

For a linear layer `y = x W`, a K-FAC approximation to the Fisher information
matrix factorizes into an activation factor `A` and a gradient factor `G`.
The captures store their diagonals:

- `diag_A` — diagonal of the input-activation covariance `E[a a^T]`
- `diag_G` — diagonal of the output-gradient covariance `E[g g^T]`
- `diag_WAW` — diagonal of `W A W^T`
- `diag_WtGW` — diagonal of `W^T G W`

The Optimal Brain Damage estimate of the loss increase from zeroing weight
`W[i,j]` at timestep `t` is:

```
d[i,j,t] = 0.5 * W[i,j]^2 * diag_G[i,t] * diag_A[j,t]
```

Collapsed to a channel score:

- For "producer" layers (`q_proj`, `k_proj`, `v_proj`, `ff_proj`, `up_proj`):
  the score is per **output channel** k: `0.5 * diag_G[k,t] * diag_WAW[k,t]`
- For "consumer" layers (`attn_out`, `ff_out`):
  the score is per **input channel** k: `0.5 * diag_A[k,t] * diag_WtGW[k,t]`

This is why `ff_out` has 12288 channels (the MLP intermediate dimension, its
input axis) while `ff_proj`/`up_proj` have 12288 output channels on the same
axis — the three share a common channel index, which is what makes structured
channel pruning possible.

The saved `pruning_scores.pkl` files contain, per layer:

```
{"raw":        {layer: {timestep: score_vector[channels]}},
 "aggregated": {layer: score_vector[channels]},
 "timesteps":  [t1, t2, ...],
 "layer_order":[layer1, layer2, ...]}
```

`aggregated` is the channel-score vector summed over timesteps (verified:
rank correlation 0.9995–1.0 against recomputing the sum).

### 1.3 The four captures

All calibration used the C4 dataset, 128 samples, and the instruct model.
Captures differ in context length, sampling scheme, and saved timestep density:

| Capture label | Sampling | Context | Diffusion steps | Saved timesteps | Values of t |
|---|---|---:|---:|---:|---|
| `independent_1024` | fresh random corruption per t | 1024 | 32 | 32 | 31, 62, ..., 992 (stride 31) |
| `independent_2048` | fresh random corruption per t | 2048 | 32 | 32 | 31, 62, ..., 992 (stride 31) |
| `trajectory_2048` | one real denoising run | 2048 | 32 | 32 | 31, 62, ..., 992 (stride 31) |
| `independent_2048_256steps` | fresh random corruption per t | 2048 | 256 | 64 | 15, 30, ..., 960 (stride 15) |

- **Independent sampling**: at each saved timestep, a fresh calibration sample
  is corrupted to that timestep's noise level and scored. Timesteps are
  measured in isolation from each other.
- **Trajectory sampling**: one actual generation is run; the model's own
  unmasking decisions carry the state forward from t to t+1, and scores are
  recorded along the way.

Each saved timestep contains a per-channel score vector for every one of the
224 layers. So the primary data object for layer `l` is a matrix
`x` of shape `[T, C]` (T saved timesteps x C channels).

## 2. How each reported number is calculated

All metrics below are computed **per layer** (one `[T, C]` matrix at a time),
in `analysis/analyze_timestep_scores.py`. Reports then average per-layer values
over blocks or projections (`analysis/analyze_layers.py`).

Notation: `x[t, c]` is the score of channel `c` at saved timestep `t`;
`T` is the number of saved timesteps (32 or 64); `C` is the channel count
(4096 for attention layers, 12288 for the gated-MLP intermediate axis).

### 2.1 Ranks and Spearman correlation

`rank(x[t])` assigns each channel its rank within that timestep's score vector
(0 = least important). Spearman correlation between two timesteps is the
Pearson correlation of their rank vectors. It measures **ordering agreement**
independent of score scale: 1 = identical ordering, 0 = unrelated, -1 =
reversed.

### 2.2 Adjacent rank (`adjacent_spearman_mean`)

For each consecutive pair of saved timesteps (t_i, t_{i+1}), compute the
Spearman correlation of their channel rankings. Report the mean over all
`T - 1` pairs (31 pairs for 32-step captures, 63 for the 64-step capture).

- High value (here 0.90–0.99): importance ordering changes **smoothly** —
  neighboring noise levels agree on which channels matter.

### 2.3 Early/late rank (`early_late_spearman`)

Spearman correlation between the **first** saved timestep and the **last**
saved timestep only. One pair per layer.

- Low value (here 0.45–0.68): over the full denoising range the ordering
  drifts substantially — the nearly-clean regime (t=31) and the nearly-
  fully-masked regime (t=992) rank channels differently.

The gap between 2.2 and 2.3 is the central observation: smooth local drift,
large global change.

### 2.4 Static overlap (`static_prune_jaccard_mean`)

1. Build one **static mask**: sum scores across all timesteps,
   `s[c] = sum_t x[t, c]`, then mark the bottom `p`% of channels as pruned
   (`p` = sparsity threshold, e.g. 0.5 for the main report).
2. Build `T` **per-timestep masks**: mark the bottom `p`% of `x[t, :]` for
   each `t`.
3. For each `t`, compute Jaccard overlap `|intersection| / |union|` between
   the per-timestep mask and the static mask. Report the mean over `T`.

Interpretation: how often a single permanent mask picks the same channels that
each individual timestep would have picked. ~0.80 means on average ~80%
agreement.

### 2.5 4-bucket gain (`bucket4_gain_over_static`)

1. Split the `T` sorted timesteps into 4 contiguous groups
   (`torch.tensor_split`: 4x8 for 32-step captures, 4x16 for 64-step).
2. For each bucket `b`, build a bucket mask from `sum_{t in b} x[t, :]`
   (bottom `p`% pruned).
3. Compute the mean Jaccard of each per-timestep mask against **its own
   bucket's** mask (`bucket4_prune_jaccard_mean`).
4. Subtract the static overlap: gain = bucket4 mean − static mean.

Interpretation: how much better masks fit if four contiguous masks replace one.
Positive here (+0.04 to +0.094). **Important:** this measures mask agreement,
not model quality or speed.

### 2.6 Identity CV (`normalized_channel_cv_median`)

Separates "the whole timestep got bigger numbers" from "different channels
became important".

1. Remove per-timestep scale: `x_norm[t, :] = x[t, :] / mean_c |x[t, c]|`.
2. For each channel `c`, compute the coefficient of variation across
   timesteps: `CV[c] = std_t(x_norm[:, c]) / |mean_t(x_norm[:, c])|`.
3. Report the median CV over channels.

- Low CV: the same channels stay relatively important at every timestep.
- High CV: channel importance reshuffles even after removing scale.

### 2.7 Early/late mask overlap (`early_late_prune_jaccard`)

Jaccard overlap between the first timestep's bottom-`p`% mask and the last
timestep's. The mask-level counterpart of 2.3.

### 2.8 Scale range (`scale_max_over_min`)

`mean_c |x[t, c]|` per timestep gives a per-timestep scale `s[t]`;
the metric is `max s[t] / min s[t]`. It answers: how much does the **absolute**
score magnitude vary across timesteps?

- Independent captures: ~9–32x.
- Trajectory capture: millions-fold for most projections, ~10^19–10^20 for
  Q/K — the endpoint-collapse signature analyzed in section 4.

### 2.9 Sanity check (`saved_vs_sum_spearman`, `saved_vs_sum_cosine`, `saved_sum_scale`)

Compares the `aggregated` vector stored in the pickle against
`sum_t x[t, :]` recomputed here. Rank ~1.0 and cosine ~1.0 confirm the saved
aggregate is a plain sum, so all metrics describe the same scoring rule the
collector produced.

### 2.10 How per-layer numbers become per-block numbers

`analyze_layers.py` reads `layer_metrics.csv` (224 rows per dataset) and:

- **Per block**: groups the 7 rows sharing a block index and takes the
  **mean of each metric** (equal weight to all 7 projections). This is the
  main table in `LAYER_REPORT.md` — 32 rows, each an average over
  `q_proj, k_proj, v_proj, attn_out, ff_proj, up_proj, ff_out`.
- **Per block x projection**: no averaging — the full 224-row table in
  `block_projection_metrics.csv`.
- **Trajectory static overlap** column: the same `static_prune_jaccard_mean`
  metric, read from the `trajectory_2048` capture instead of the primary one.
- **Diagnostic label** (a fixed rule, not a fit):
  - `static-friendly`: static overlap >= 0.84 **and** identity CV <= 0.30
  - `protect-or-bucket`: 4-bucket gain >= 0.08 **or** static overlap < 0.75
  - otherwise `moderate-drift`

### 2.11 Cross-dataset agreement

For each pair of captures, compare the two **aggregate** score vectors of each
shared layer (224 layers common to all four): Spearman rank, cosine, and
Jaccard of bottom-`p`% masks. Report the mean over layers, per projection and
overall.

### 2.12 Sparsity thresholds

All mask-based metrics were recomputed at four thresholds. Results live in:

| Directory | Sparsity |
|---|---|
| `results/timestep_scores_s02` | 20% |
| `results/timestep_scores_s03` | 30% |
| `results/timestep_scores_s04` | 40% |
| `results/timestep_scores_all` | 50% |

The layer report and most headline numbers use 50% (bottom-half channels).

### 2.13 Activation/gradient diagnosis (separate from score analysis)

`plot_trajectory_activation_gradients.py` reads the raw K-FAC backup (`.pt`)
for the trajectory capture and plots raw RMS per timestep:

- input activation RMS `sqrt(mean(diag_A))`
- output-gradient RMS `sqrt(mean(diag_G))`
- weight-projected activation RMS `sqrt(mean(diag_WAW))`
- weight-backprojected gradient RMS `sqrt(mean(diag_WtGW))`

These are magnitudes, not ranks — they identify *which factor* moves when the
score scale moves.

### 2.14 Built masks

`build_timestep_masks.py` produced `mlp_masks_s30.pt` and `mlp_masks_s50.pt`
from the primary capture: for each block, normalize the three MLP score
matrices per timestep, average them into a joint channel score, and keep the
top (1−p) channels either globally (static mask) or per bucket (4 bucket
masks). `keep=True` semantics; `ff_proj`/`up_proj` rows and `ff_out` columns
share the channel index.

## 3. What the results show

### 3.1 Independent calibration is reproducible — trajectory is different

| Pair | Mean Spearman | Mean mask Jaccard (50%) |
|---|---:|---:|
| independent 1024 vs 2048 | 0.977 | 0.899 |
| independent 2048 vs 256-step | **0.980** | **0.912** |
| independent 1024 vs 256-step | 0.967 | 0.876 |
| any independent vs trajectory | 0.255–0.279 | 0.416–0.424 |

Conclusion: the independent estimator is stable across context length and
timestep density, so it is trusted as the primary signal. The trajectory
capture produces a materially different ranking — it is not a noisy copy of
the same signal.

### 3.2 Importance drifts smoothly but substantially

Per-capture summary (50% sparsity):

| Capture | Adjacent rank | Early/late rank | Static overlap | 4-bucket gain |
|---|---:|---:|---:|---:|
| independent_1024 | 0.942 | 0.456 | 0.790 | +0.069 |
| independent_2048 | 0.962 | 0.450 | 0.805 | +0.078 |
| independent_2048_256steps | 0.957 | 0.573 | 0.817 | +0.065 |
| trajectory_2048 | 0.857 | 0.437 | 0.686 | +0.082 |

Adjacent timesteps almost agree (0.94–0.96), so importance changes smoothly;
but the two ends of the saved range (t=31, nearly clean, vs t=992, nearly
fully masked) only moderately agree (0.45–0.57), so the ranking drifts over
the full trajectory. One static mask is plausible (~0.79–0.82
overlap) but not uniformly good; four contiguous masks fit better (+0.065 to
+0.082).

### 3.3 The trajectory score collapse is gradient-driven

Raw RMS curves from the trajectory K-FAC backup:

- Input activation RMS: changes only ~1.09–1.18x from peak to t=992.
- Output-gradient RMS: collapses — peak/endpoint ratio ~1.4e3–2.8e3 for most
  projections, and ~5.2e9 / ~2.2e10 for Q/K.

Since `score ∝ G * A` and `A` is flat, the collapse near t=992 — the
nearly-fully-masked endpoint — is driven by `G`: at that corruption level the
recorded gradient is vanishingly small. Whether this is a genuine property of
the objective (e.g. loss weighting at near-full masking) or a collection
normalization issue is exactly what the audit in section 5 item 1 is for.
Either way, raw trajectory magnitudes must not be averaged into the primary
score until resolved.

### 3.4 Layerwise pattern (primary capture, 50% threshold)

| Region | Behavior | Diagnostic |
|---|---|---|
| Blocks 0–3 | static overlap 0.801–0.836, high identity CV (0.65–0.97) | moderate-drift; channel identity unstable early |
| Blocks 4–9 | lowest static overlap (0.766–0.786); block 7 minimum | weakest region for a static mask — protect |
| Blocks 10–19 | overlap 0.812–0.846, lowest identity CV (~0.17–0.34) | safest first pruning candidates (blocks 15, 17 best) |
| Blocks 20–31 | overlap 0.810–0.841 but largest 4-bucket gains (+0.081–0.094) | priority region for bucketed masks |

- Least static-friendly blocks: **7, 6, 5, 9, 8**.
- Largest 4-bucket gains: **24, 29, 26, 23, 31** — note this list differs
  from the first; "poor static fit" and "benefits from temporal
  specialization" are different statistics.
- Per projection: `attn_out` is the most timestep-sensitive (worst case
  0.634 at block 7; only 0.593 at 20% sparsity). `q_proj`/`k_proj` are the
  most static-friendly.

### 3.5 What is NOT yet established

- No dense vs pruned logit captures exist → probability/output change has not
  been measured (analysis script `analyze_probability_shift.py` is written but
  has not run).
- The preliminary Wanda 50% run pruned only 15 of 290 prunable layers, its
  dense baseline perplexity was already 1288.45, and no latency/size metrics
  were recorded — it is not a usable quality baseline.
- Mask-overlap metrics describe **scoring stability**, not model quality,
  speed, or memory.

## 4. Conclusions

1. Use `independent_2048_256steps` (2048 context, 256-step schedule, 64 saved
   points) as the primary estimator; the other independent captures are
   reproducibility checks (0.967–0.980 agreement).
2. Do not mix trajectory scores into the primary score until its loss/gradient
   normalization is audited — the endpoint collapse is gradient-driven and the
   ranking disagrees with every independent capture.
3. A single static mask is viable but should be **layer/projection aware**:
   protect blocks 4–9 and `attn_out` (lower sparsity or separate budget);
   blocks 15–19 are the safest first pruning candidates; blocks 20–31 are
   where timestep-bucketed masks would add the most.
4. Per-layer/per-projection percentile thresholds are safer than one global
   threshold, because layers differ in score scale.
5. Static scoring formula: expected Fisher damage `sum_t pi[t] * d[t]` with a
   robust variant that adds a high-quantile rank term to protect weights that
   are briefly important in low-scale timestep regions:
   `0.75 * PercentileRank(mean_damage) + 0.25 * Q_0.90(percentile_rank(d[t]))`.
6. Structured pruning must respect coupling: MLP channel k =
   `ff_proj` row k + `up_proj` row k + `ff_out` column k; attention head h =
   Q/K/V output slice h + `attn_out` input slice h.

## 5. Next steps

1. **Audit collection semantics**: timestep direction, mask-ratio mapping,
   loss reduction, gradient averaging, timestep frequency `pi[t]` vs
   calibration sampling `q[t]` (importance weight `pi[t]/q[t]`).
2. **Causal validation**: prune a small sample of candidate groups, measure
   the actual calibration-loss increase, and check Spearman agreement between
   predicted damage and measured damage before trusting any score.
3. **Probability-shift measurement**: run
   `analysis/analyze_probability_shift.py` on teacher-forced dense vs pruned
   logit captures (KL, JS, top-1 flip rate, top-k Jaccard, entropy delta,
   unmask-position Jaccard) — per timestep, not only at the final step.
4. **Static-mask experiments** at 20% and 30% layerwise sparsity, comparing
   mean-Fisher vs robust-Fisher (lambda = 0.1, 0.25, 0.5).
5. **Structured candidates**: coupled MLP-channel masks (already built at
   30%/50%) and coordinated attention-head masks.
6. **Bucketed masks**: compare 1 vs 2 vs 4 masks, keyed by current
   masked-token ratio — focused on blocks 20–31.
7. **Hardware-relevant evaluation**: 2:4 masks with real sparse kernels;
   report actual checkpoint bytes, peak VRAM, latency, and tokens/s —
   zero-filled dense tensors provide none of these by themselves.
8. **AR control**: a size-matched autoregressive model under identical data,
   calibration count, granularity, sparsity, and evaluation budget, before
   claiming diffusion-vs-AR conclusions.

## 6. Artifact index

| Artifact | Location |
|---|---|
| Per-layer metrics (224 rows/capture) | `results/timestep_scores_*/layer_metrics.csv` |
| Per-projection summary | `results/timestep_scores_*/projection_metrics.csv` |
| Cross-capture agreement | `results/timestep_scores_*/dataset_comparisons.csv` |
| Timestep scale profiles | `results/timestep_scores_*/timestep_profiles.csv` |
| Machine-readable summary | `results/timestep_scores_*/summary.json` |
| Human report per threshold | `results/timestep_scores_*/REPORT.md` |
| 32-block table | `results/layerwise_analysis/LAYER_REPORT.md` |
| 224 block x projection rows | `results/layerwise_analysis/block_projection_metrics.csv` |
| Trajectory figures | `analysis/results/timestep_scores/trajectory_*.png/pdf/csv` |
| Coupled MLP masks | `analysis/results/timestep_scores/mlp_masks_s{30,50}.pt` |
| Preliminary Wanda run | `results/illada8b/wanda_50/` |
| Metric computation | `analysis/analyze_timestep_scores.py` |
| Block aggregation + labels | `analysis/analyze_layers.py` |
| Mask builder | `analysis/build_timestep_masks.py` |
| Dense-vs-pruned logit comparison (unused so far) | `analysis/analyze_probability_shift.py` |
