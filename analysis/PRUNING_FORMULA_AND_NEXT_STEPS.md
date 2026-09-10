# Timestep-aware K-FAC pruning for LLaDA-8B

## What the current artifacts contain

The `.pt` captures store diagonal K-FAC quantities for 224 linear layers over
multiple diffusion timesteps:

- `diag_A`: diagonal input-activation covariance;
- `diag_G`: diagonal output-gradient covariance;
- `diag_WAW`: diagonal of `W A W^T`;
- `diag_WtGW`: diagonal of `W^T G W`.

The 1-D tensors in `pruning_scores.pkl` are already-collapsed input- or
output-unit damage scores. The original `.pt` data is needed to construct
per-weight scores or a differently coupled structured score.

## Meaning of rank and mask overlap

Pruning retains weights or units with the largest importance scores. Therefore
the ordering of scores is often more important than their absolute scale.

Spearman rank correlation compares this ordering between two timesteps:

- `1`: identical importance ordering;
- `0`: unrelated ordering;
- `-1`: reversed ordering.

For example, scores `[0.8, 0.1, 0.5, 0.2]` order the units from least to most
important as `[2, 4, 3, 1]`. At 50% sparsity, units 2 and 4 are removed.

Rank correlation does not directly say whether the same units are pruned.
Jaccard mask overlap measures that directly:

\[
J(M_a,M_b)=\frac{|M_a\cap M_b|}{|M_a\cup M_b|}.
\]

The independent captures have adjacent-timestep rank correlation around
0.94--0.96, but early/late correlation around 0.45--0.57. Importance therefore
drifts smoothly while still changing substantially over the full trajectory.

## Canonical per-weight Fisher damage

For layer \(l\), timestep \(t\), and weight \(W_{l,ij}\), K-FAC approximates
the Fisher matrix by

\[
F_{l,t}\approx G_{l,t}\otimes A_{l,t}.
\]

The diagonal Fisher entry for a weight is

\[
[F_{l,t}]_{ij,ij}\approx [G_{l,t}]_{ii}[A_{l,t}]_{jj}.
\]

The diagonal Optimal Brain Damage estimate of the loss increase caused by
zeroing that weight is

\[
\boxed{
d_{l,ij,t}=\frac12 W_{l,ij}^{2}[G_{l,t}]_{ii}[A_{l,t}]_{jj}
}.
\]

This is the base score for unstructured, N:M, channel, and head pruning.

## Static timestep aggregation

For a single permanent mask, expected Fisher damage is

\[
\boxed{
\bar d_{l,ij}=\sum_t\pi_t d_{l,ij,t}
},
\]

where \(\pi_t\) is the frequency of timestep \(t\) in actual generation. If
calibration timesteps were sampled from another distribution \(q(t)\), use
importance weighting:

\[
\bar d_{l,ij}=\frac1N\sum_{n=1}^N
\frac{\pi_{t_n}}{q(t_n)}d_{l,ij,t_n}.
\]

The lowest values of \(\bar d\) are pruned. This expected-damage formula is the
main theoretical baseline.

## Robust time-aware aggregation

A mean can hide a weight that is very important during a smaller timestep
region. At the same time, trajectory score magnitudes collapse near \(t=992\),
so magnitude-only mixing is unsafe until that collapse is diagnosed.

Let \(r_{l,ij,t}\in[0,1]\) be the percentile rank of \(d_{l,ij,t}\) within its
pruning group at timestep \(t\). Define

\[
E_{l,ij}=\operatorname{PercentileRank}\left(\sum_t\pi_t d_{l,ij,t}\right)
\]

and a high-timestep-risk statistic

\[
R_{l,ij}=Q_{0.90}\left(\{r_{l,ij,t}\}_{t=1}^T\right).
\]

The proposed robust score is

\[
\boxed{
S^{\mathrm{robust}}_{l,ij}
=(1-\lambda)E_{l,ij}+\lambda R_{l,ij}
},
\]

starting with \(\lambda=0.25\). The expected Fisher term remains primary; the
rank-quantile term protects weights that become important in a limited region
without being distorted by timestep-wide scale changes.

## Bucket-aware masks

The high adjacent correlation suggests using a few contiguous masks rather
than one mask per timestep. For bucket \(b\), compute

\[
D^{(b)}_{l,ij}=\sum_{t\in b}\pi_{t|b}d_{l,ij,t},
\]

then

\[
S^{(b)}_{l,ij}=(1-\lambda)
\operatorname{PercentileRank}(D^{(b)}_{l,ij})
+\lambda Q_{0.90}\left(\{r_{l,ij,t}:t\in b\}\right).
\]

The current four candidate regions are `15-240`, `255-480`, `495-720`, and
`735-960`. They must ultimately be selected from the actual noise/masked-token
ratio, not blindly from the generation-loop index:

\[
\hat t\approx1000\frac{\text{currently masked target tokens}}
{\text{initial target tokens}}.
\]

## Structured MLP channel damage

LLaDA's gated MLP computes

\[
h_k=\operatorname{SiLU}(W^{ff}_k x)(W^{up}_k x),\qquad
y=W^{out}h.
\]

Removing intermediate channel \(k\) must jointly remove row \(k\) of
`ff_proj`, row \(k\) of `up_proj`, and column \(k\) of `ff_out`. Its grouped
damage is

\[
\boxed{
D^{MLP}_{l,k,t}=\frac12\left[
G^{ff}_{kk}(WAW^T)^{ff}_{kk}
+G^{up}_{kk}(WAW^T)^{up}_{kk}
+A^{out}_{kk}(W^TG W)^{out}_{kk}
\right]
}.
\]

This coupling is why the first generated structural masks target the MLP. It
does not imply that only MLP parameters can be pruned.

## Structured attention-head damage

Attention-head removal must jointly prune matching slices of `q_proj`,
`k_proj`, `v_proj`, and the input axis of `attn_out`:

\[
\boxed{
D^{head}_{l,h,t}=\sum_{k\in h}\left[
D^{q,out}_{l,k,t}+D^{k,out}_{l,k,t}+D^{v,out}_{l,k,t}
+D^{o,in}_{l,k,t}\right]
}.
\]

The required output-side score is

\[
D^{out}_{k,t}=\frac12G_{kk,t}(WAW^T)_{kk,t},
\]

and the input side of `attn_out` is

\[
D^{o,in}_{k,t}=\frac12A^o_{kk,t}(W_o^TG_oW_o)_{kk,t}.
\]

Although the score pickle saves the output side of `attn_out`, the `.pt`
captures include `diag_A` and `diag_WtGW`, so attention-head scores can be
reconstructed.

## Unstructured and 2:4 masks

For unstructured pruning, use the per-weight score directly. For 2:4 pruning,
partition each weight row into groups of four and retain the two weights with
the largest score in every group:

\[
M_{ij}=\mathbf{1}\left[S_{ij}\text{ is among the largest two in its group}\right].
\]

This preserves the time-aware Fisher criterion while producing a pattern that
supported sparse hardware can accelerate.

## Required experiments

1. Verify timestep direction, calibration sampling distribution, loss
   reduction, and gradient normalization in the collection code.
2. Reconstruct per-weight Fisher scores one model shard and one layer at a
   time. Reduce them immediately into masks so an 8B FP32 score tensor is never
   materialized.
3. Generate unstructured, 2:4, coupled MLP-channel, and coordinated
   attention-head candidates.
4. Compare expected Fisher with robust Fisher for
   \(\lambda\in\{0,0.1,0.25,0.5\}\).
5. Compare one, two, four, and eight timestep buckets at 20%, 30%, 40%, and 50%
   sparsity.
6. Diagnose trajectory scale collapse before mixing trajectory and independent
   magnitudes. Until then, use the 256-sample independent capture as the main
   estimator.
7. On a server, perform controlled ablations and correlate predicted damage
   with measured calibration-loss increase.
8. Evaluate quality, peak VRAM, real checkpoint size, generation latency, and
   tokens/second. Zero-filled dense tensors do not by themselves accelerate
   ordinary dense PyTorch kernels.

The principal comparison should therefore be the canonical expected-damage
score versus the rank-risk extension:

\[
S^{mean}_{l,ij}=\sum_t\pi_t d_{l,ij,t},
\]

\[
S^{robust}_{l,ij}=0.75\operatorname{RankPercentile}(S^{mean}_{l,ij})
+0.25Q_{0.90}\left(\{\operatorname{RankPercentile}(d_{l,ij,t})\}_t\right).
\]


## Trajectory visualization

The generated trajectory figure is available as
[PNG](results/timestep_scores/trajectory_timestep_analysis.png) and
[PDF](results/timestep_scores/trajectory_timestep_analysis.pdf). Its underlying
values are in
[CSV](results/timestep_scores/trajectory_timestep_analysis.csv).

The visualization separates four effects:

1. Fisher-score magnitude on a logarithmic scale;
2. adjacent-timestep rank and prune-mask stability;
3. the full timestep-to-timestep rank-correlation matrix;
4. each timestep's agreement with one static aggregate mask.

The score scale peaks around `t=620-651` and collapses at `t=992`. At
`t=992`, relative Q/K scale is only approximately `8.6e-19` and
`2.6e-20`; the other projections are approximately `1e-6`. Ordering also
changes most strongly in the final `961 -> 992` interval. Across all layers,
adjacent rank correlation is `0.857`, while the correlation between the
lowest and highest timestep regions is only about `0.581`. This confirms
that the trajectory result contains both a global magnitude collapse and a
real change in channel ordering. The two phenomena should not be conflated
when constructing the pruning formula.


## Direct activation and gradient changes

Rank correlation only describes ordering. The actual K-FAC magnitudes are
plotted separately in
[activation/gradient curves](results/timestep_scores/trajectory_activation_gradient_magnitude.png)
([PDF](results/timestep_scores/trajectory_activation_gradient_magnitude.pdf))
and
[block heatmaps](results/timestep_scores/trajectory_activation_gradient_magnitude_block_heatmaps.png)
([PDF](results/timestep_scores/trajectory_activation_gradient_magnitude_block_heatmaps.pdf)).
The plotted statistics are exported as
[CSV](results/timestep_scores/trajectory_activation_gradient_magnitude.csv).

Each curve reports a raw RMS quantity rather than a rank:

- input activation RMS: `sqrt(mean(diag_A))`;
- output-gradient RMS: `sqrt(mean(diag_G))`;
- weight-projected activation RMS: `sqrt(mean(diag_WAW))`;
- weight-backprojected gradient RMS: `sqrt(mean(diag_WtGW))`.

The activation terms are comparatively stable. From their peak to `t=992`,
input activation RMS changes by only about `1.09-1.18x` across the projections.
Projected activation RMS changes by about `1.00-1.74x`. Activations therefore
do not explain the many-orders-of-magnitude Fisher-score collapse.

The gradient terms show a very different trajectory. Their magnitude is low at
`t=31`, rises to a broad maximum around `t=620-806`, and collapses at
`t=992`. For attention output, V, and MLP projections, output-gradient RMS at
the peak is approximately `1.4e3-2.8e3` times its value at `t=992`. Q/K are
much more extreme: peak-to-`t=992` ratios are approximately `5.2e9` and
`2.2e10`. Backprojected-gradient RMS shows the same behavior, including Q/K
ratios of approximately `5.3e9` and `2.7e10`.

Because output-unit Fisher damage is

\[
D^{out}_{k,t}=\frac12G_{kk,t}(WAW^T)_{kk,t},
\]

and `WAW` remains relatively stable while `G` collapses, the trajectory score
collapse is overwhelmingly gradient-driven. The current trajectory objective
assigns most Fisher importance to the middle-to-late trajectory and almost no
Q/K importance to the nearly fully masked endpoint.

This has two consequences for pruning. First, raw expected Fisher aggregation
will intentionally emphasize the middle trajectory; that is correct only if
the collected gradient and loss weighting match the generation objective.
Second, the percentile-rank risk term protects weights that are relatively
important at an endpoint even when the whole endpoint has small gradient
scale. The server ablation must determine whether this endpoint protection
improves generation or merely preserves directions with negligible loss
sensitivity.
