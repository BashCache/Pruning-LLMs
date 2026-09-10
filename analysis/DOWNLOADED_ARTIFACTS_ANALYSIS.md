# Downloaded pruning artifacts: analysis and recommended approach

## Executive decision

Use `independent_2048_256steps` as the primary calibration estimator. Treat
`independent_2048` and `independent_1024` as reproducibility checks. Do not mix
raw trajectory scores into the primary score until the trajectory loss and
gradient normalization are verified: its aggregate ranking is inconsistent
with every independent capture.

Start with a static, layerwise 2:4 or unstructured mask at 20% and 30%
sparsity. Compare canonical expected Fisher damage with a rank-robust variant.
Only test timestep-bucketed masks after this baseline works; four buckets
improve timestep-specific mask agreement, but that statistic alone does not
prove better model quality or runtime.

## Inventory and schema

The downloaded archives contain four score captures and three K-FAC backups:

| Capture | Sampling | Context | Saved timesteps | Role |
|---|---|---:|---:|---|
| `independent_1024` | independent | 1024 | 32 | context/reproducibility check |
| `independent_2048` | independent | 2048 | 32 | reproducibility check |
| `trajectory_2048` | one denoising trajectory | 2048 | 32 | experimental trajectory estimator |
| `independent_2048_256steps` | independent | 2048 | 64 saved points from a 256-step run | primary estimator |

Every score capture contains 224 linear layers (32 blocks times seven
projections), no non-finite scores, raw timestep-wise channel vectors, and a
saved aggregate. The saved aggregates reproduce the sum of raw scores almost
exactly (rank correlation 0.9995--1.0).

The score pickle contains already-collapsed input- or output-channel scores.
The K-FAC backups retain `diag_A`, `diag_G`, `diag_WAW`, and `diag_WtGW` and
are required to reconstruct weight-level Fisher scores or correctly couple
MLP channels and attention heads.

## Main statistical findings

### Cross-capture reproducibility at 50% sparsity

| Pair | Mean Spearman rank | Mean prune-mask Jaccard |
|---|---:|---:|
| independent 1024 vs independent 2048 | 0.977 | 0.899 |
| independent 1024 vs independent 256-step | 0.967 | 0.876 |
| independent 2048 vs independent 256-step | **0.980** | **0.912** |
| independent 1024 vs trajectory | 0.279 | 0.424 |
| independent 2048 vs trajectory | 0.269 | 0.421 |
| independent 256-step vs trajectory | 0.255 | 0.416 |

The independent estimator is highly reproducible across context length and
timestep density. The trajectory estimator is not a noisy version of the same
ranking; it represents a materially different objective or a collection
normalization problem.

At 20% sparsity, where mask selection is stricter, independent 1024/2048 mask
overlap remains 0.817, while independent 1024/trajectory overlap is only
0.176. The conclusion is therefore not an artifact of evaluating at 50%.

### Timestep drift

| Capture | Adjacent rank | Early/late rank | Static-mask overlap (50%) | Four-bucket gain |
|---|---:|---:|---:|---:|
| independent 1024 | 0.942 | 0.456 | 0.790 | +0.069 |
| independent 2048 | 0.962 | 0.450 | 0.805 | +0.078 |
| independent 256-step | 0.957 | 0.573 | **0.817** | +0.065 |
| trajectory 2048 | 0.857 | 0.437 | 0.686 | +0.082 |

Importance changes smoothly between adjacent timesteps but substantially over
the full denoising range. Four contiguous buckets better match timestep-local
masks. The gain is largest at low sparsity (about +0.10 to +0.12 at 20%), but
dynamic masks add storage, switching, and kernel complexity and need an
end-to-end quality win to be worthwhile.

`attn_out` is the least stable projection under a static mask (0.744 overlap
for the primary capture at 50%; 0.593 at 20%). Q/K are most stable. This argues
for projection-aware sparsity or extra protection for attention output rather
than imposing one global threshold.

### Why trajectory magnitudes cannot currently be pooled

Prior activation/gradient analysis shows stable activation terms but a severe
gradient collapse at timestep 992. Median score ranges are millions-fold for
most trajectory projections and roughly `9.4e18` and `3.9e20` for Q and K.
The independent runs have scale ranges of roughly 9--32x. Raw averaging would
let the trajectory's middle timesteps dominate and its endpoint contribute
almost nothing. Rank normalization avoids scale domination but does not solve
the low cross-capture ranking agreement.

## Recommended scoring and pruning design

For weight `W[i,j]` at timestep `t`, use diagonal K-FAC/OBD damage:

```text
d[i,j,t] = 0.5 * W[i,j]^2 * diag_G[i,t] * diag_A[j,t]
```

Build two candidate scores from the primary independent capture:

```text
mean_damage = sum_t pi[t] * d[t]
robust_score = 0.75 * percentile_rank(mean_damage)
             + 0.25 * quantile_0.90(percentile_rank(d[t]))
```

Use the actual inference timestep frequency for `pi[t]`. If calibration was
sampled from another distribution `q[t]`, weight observations by `pi[t]/q[t]`.
Do not assume uniform weighting until collection code confirms it.

Candidate order:

1. Layerwise unstructured Fisher at 20% and 30%: scientific baseline.
2. Layerwise 2:4 Fisher at 50%: hardware-oriented candidate; benchmark actual
   sparse kernels, not dense tensors containing zeros.
3. Coupled MLP-channel pruning: jointly score `ff_proj` row, `up_proj` row,
   and `ff_out` column for the same intermediate channel.
4. Coordinated attention-head pruning: jointly score Q/K/V output slices and
   the corresponding `attn_out` input slice.
5. Only after static candidates pass, compare 1, 2, 4, and 8 masks keyed by
   masked-token ratio rather than generation-loop index.

Never independently remove the three gated-MLP components or the four parts
of an attention head. Prefer per-layer/per-projection thresholds initially;
global pruning can over-prune scale-small layers and the existing `attn_out`
instability makes that risk concrete.

## Validation matrix and gates

Run the following for sparsities 0%, 20%, 30%, 40%, and 50% where applicable:

| Axis | Values |
|---|---|
| Score | magnitude/Wanda, mean Fisher, robust Fisher (`lambda` 0.1/0.25/0.5) |
| Pattern | unstructured, 2:4, coupled MLP channel, attention head |
| Time masks | static, 2 buckets, 4 buckets (8 only if 4 helps) |
| Calibration | independent primary, trajectory diagnostic |

Before full evaluation, perform a small causal validation: prune sampled
groups, measure the actual calibration-loss increase, and correlate predicted
damage with observed damage using Spearman rank. A pruning score should not be
promoted merely because it correlates with another estimated score.

For every surviving candidate record diffusion-model likelihood/loss,
generation quality/tasks, perplexity only where semantically valid, achieved
sparsity, checkpoint bytes, peak VRAM, prefill/generation latency, and tokens/s.
Use identical seeds, prompts, timestep schedules, and calibration examples.

## Problems in the existing baseline

The saved Wanda result is not yet a trustworthy quality baseline:

- baseline WikiText-2 perplexity is 1288.45, already too poor to make the
  increase to 1731.20 an informative pruning comparison;
- only 15 of 290 reported prunable layers were actually pruned;
- generation and prefill measurement were disabled, so every latency and
  throughput value is zero;
- the dense checkpoint size and peak VRAM did not decrease despite 50% zeros.

Fix evaluation/tokenization and layer discovery first, confirm all intended
linear layers are modified, and distinguish theoretical effective size/FLOPs
from measured storage and speed.

## Concrete next run

1. Audit timestep direction, loss reduction, gradient accumulation/averaging,
   and independent versus trajectory sample counts.
2. Stream one model layer/shard at a time and reconstruct primary per-weight
   scores; never materialize an 8B-parameter FP32 score tensor.
3. Produce static mean-Fisher and robust-Fisher masks at 20% and 30%.
4. Validate predicted versus measured loss damage on a small sample of masks.
5. Evaluate the winners end to end; then add 2:4 and four-bucket variants.

Machine-readable evidence is under `results/timestep_scores_all` and the
`results/timestep_scores_s02`, `s03`, and `s04` directories.
