# How LLaDA projection weights function and what can be pruned

## Status

This document separates architectural facts, measured score behavior, and hypotheses. Numerical weight/score findings below are measured from `results/weight_score_summary.json` after the attn_out axis correction. The first reversible causal intervention on real coupled MLP channels has also been measured (block 17, one fixed state); see "Measured causal pilot" below.

## Architectural function

Each of the 32 transformer blocks contains seven analyzed linear projections.

### Attention

- `q_proj`: produces query channels that determine what each token searches for.
- `k_proj`: produces key channels that determine how tokens can be matched.
- `v_proj`: produces value channels carrying information through attention.
- `attn_out`: mixes concatenated head outputs back into the residual stream.

A structurally removed attention head must coordinate the matching Q, K, V output slices and the corresponding `attn_out` input slice. Pruning one component alone can create zeros, but it does not remove a complete head or guarantee acceleration.

The saved `attn_out` pruning-score vector is output-side: it scores rows entering the residual stream. It is not the input-side slice required for head pruning. The input-side `attn_out` score must be reconstructed as `0.5 * diag_A * diag_WtGW` from the K-FAC backup.

### Gated MLP

- `ff_proj`: produces the gate branch.
- `up_proj`: produces the value branch.
- Their elementwise gated product forms the intermediate channel.
- `ff_out`: maps intermediate channels back into the residual stream.

Intermediate channel `k` is one coupled structure: row `k` of `ff_proj`, row `k` of `up_proj`, and column `k` of `ff_out`. A structured MLP mask must use one shared decision for all three pieces.

## What makes a weight removable

For weight `W[i,j]`, the diagonal K-FAC/Optimal Brain Damage approximation is

```text
damage[i,j,t] = 0.5 * W[i,j]^2 * diag_G[i,t] * diag_A[j,t]
```

The three factors answer different questions:

1. `W^2`: how much connection strength is removed.
2. `diag_A`: how strongly the input direction is used.
3. `diag_G`: how sensitive the objective is to the output direction.

Magnitude alone ignores the latter two. Activation-only pruning ignores the output objective. Fisher damage is still only a local approximation and must be tested by intervention.

## Measured shard-wise weight/score results

From `results/weight_score_summary.json`, global unweighted layer means after the attn_out axis correction.

| Metric at 20% budget | Value |
|---|---:|
| Fisher-vs-weight-energy Spearman | 0.244118 |
| Fisher/magnitude mask Jaccard | 0.227948 |
| Fisher-selected damage fraction | 0.043141 |
| Magnitude-selected damage fraction | 0.299031 |
| Canonical robust-selected damage | 0.043268 |
| Fisher-selected weight energy | 0.176953 |
| Magnitude-selected weight energy | 0.146001 |
| Top-20%-damage concentration | 0.706664 |

| Metric at 30% budget | Value |
|---|---:|
| Fisher/magnitude mask Jaccard | 0.293786 |
| Fisher-selected damage fraction | 0.071460 |
| Magnitude-selected damage fraction | 0.375860 |
| Robust-selected damage | 0.071579 |
| Top-30%-damage concentration | 0.767241 |

**Interpretation:** magnitude and Fisher select substantially different channels. Magnitude selects ~6.93x as much estimated Fisher damage at 20% (0.299031/0.043141), but this is predicted damage only. Robust and mean are very similar at these budgets.

**Projection exception (measured):** `attn_out` at 20% has Fisher-selected damage 0.104992 vs magnitude 0.158389 and top concentration 0.497226 — unlike Q/K, where Fisher-selected damage is only 0.003045/0.002162 and top concentration is 0.933379/0.953205. These are corrected output-row scores; they do not carry input-head semantics and must not be compared as head-pruning signals.

## Measured causal pilot: block-17 coupled MLP ablation

Reversible activation-hook ablation (no weight modification) on one fixed 64-token neutral state, 50% masked (32 positions), 64 coupled MLP channels per candidate. Hooked `ff_proj` and `up_proj` outputs and zeroed the same channel index in both, functionally equivalent to also deleting `ff_out` column k. Script: `findings/scripts/run_mlp_causal_micro.py`; tests `tests/test_mlp_causal_micro.py` (31 passed).

| Candidate | Predicted damage frac | NLL delta | KL | JS | Top-1 flip | Top-k Jaccard | Max logit delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| fisher_low | .001247516 | -.001187801 | 3.800566e-05 | 9.367306e-06 | 0 | 1.0 | .110549629 |
| fisher_mid | .004035162 | .019088984 | .001478305 | .000369081 | .0625 | 1.0 | .481501102 |
| fisher_high | .070103069 | .006007433 | .003098990 | .000761571 | 0 | .9375 | 1.117616892 |
| robust_low | .001273758 | -.001375675 | 4.388818e-05 | 1.082258e-05 | 0 | 1.0 | .109967649 |
| magnitude_low | .015330352 | -.004110336 | .000467835 | .000116390 | 0 | .979166667 | .357766509 |
| random | .005882909 | .004065037 | 7.777790e-05 | 1.950782e-05 | 0 | 1.0 | .157647610 |

Dense replay after hook removal reproduced dense selected logits exactly (max abs delta 0), confirming reversibility.

**Derived interpretation (limited):**

- Across all six candidates, Spearman of predicted damage vs KL = 0.828571 (p=0.041563), vs JS = 0.828571, vs max absolute logit delta = 0.771429. Predicted vs signed NLL delta is only 0.142857; vs absolute NLL delta 0.657143 (p=0.156175).
- Within Fisher low/mid/high only, KL, JS, and max-logit ordering is perfectly monotone (Spearman 1.0). Signed NLL is not monotone.
- Magnitude-low has 12.2887x Fisher-predicted damage, 12.3096x KL, and 12.4251x JS versus Fisher-low, despite removing less squared-weight energy. This is the first causal evidence that Fisher adds information beyond magnitude on this state.
- Mean-Fisher low and robust low overlap 49/64 and produce similar shifts (robust KL only 1.1548x Fisher-low). No basis yet to prefer robust.
- NLL can improve after ablation on one state and is noisy/signed; distributional metrics (KL, JS, max logit delta) are more consistent with local Fisher damage here. Signed NLL does not support ranking; KL/JS/max-logit-delta do support ranking on this state.
- Strict limitation: n=6 interventions, one block, one text, one corruption seed, one mask ratio, only 0.52% of block MLP channels. This is causal evidence on one fixed state — it validates infrastructure and provides pilot evidence only; it does not establish a pruning method or full-model sparsity safety.

## Cross-state update: blocks 17 and 7 across three corruption states

The pilot was repeated on three fixed 64-token corrupted states (seed2234/r0.25, seed1234/r0.50, seed3234/r0.75) for core candidates fisher_low, fisher_high, magnitude_low, random (64 coupled channels each, 0.52% of block MLP) in blocks 17 and 7. All six runs reproduced dense exactly on replay (max abs delta 0). Artifacts: `results/mlp_causal_micro/cross_state/cross_state_summary.json`, `combined_interventions.csv`; analysis script `scripts/analyze_causal_micro.py`. All correlations below are descriptive — repeated candidate scores mean rows are not independent, so no p-values are attached.

**Block 17 (12 interventions).** Predicted-damage vs KL Spearman 0.842075; JS 0.842075; max abs logit 0.777300; signed NLL 0.064775; absolute NLL 0.626159. Mean KL: fisher_low 3.843031e-05, fisher_high 0.002127658, magnitude_low 0.000301189, random 0.000418344. magnitude_low/fisher_low KL ratio per state: 6.739959, 12.309624, 5.439203 — Fisher-low preserves distributions better than magnitude-low in all three states. Fisher-high has the largest KL in all three states.

**Block 7 (12 interventions).** Predicted-damage vs KL Spearman 0.475017; JS 0.475017; max abs logit 0.453425; signed NLL -0.302283; absolute NLL 0.259100. Mean KL: fisher_low 0.000104716, fisher_high 0.007550279, magnitude_low 0.0000700642, random 0.0000802354. magnitude_low/fisher_low KL ratio per state: 1.886614, 0.088730, 1.640084 — fine-grained low-candidate ordering is inconsistent: magnitude is worse in two states but 11.27x less disruptive in the r0.50 state, and its mean KL is lower. Fisher-high has the largest KL in all three states, with top-1 flips at r0.50 (0.0625) and r0.75 (0.041667); fisher_low flipped at r0.50 (0.03125); other core interventions had zero flips.

**Overall (24 interventions, 6 block-state combinations).** Predicted vs KL 0.693537; JS 0.693537; max abs logit 0.690910; signed NLL -0.144487; absolute NLL 0.433461. Correlation is partly driven by Fisher-high groups.

**Revised interpretation:**

1. High Fisher damage reliably identifies critical coupled MLP groups in both tested blocks and every state; Fisher is currently more convincing as a protection signal (what not to prune) than as a universal exact ordering among bottom candidates.
2. In stable block 17, low Fisher consistently preserves distributions better than low magnitude across all three tested states — supports Fisher-first pruning there.
3. In timestep-unstable block 7, low Fisher does not consistently beat magnitude/random — a counterexample to a global one-policy mask; it supports protecting blocks 5–9 or assigning them a smaller budget rather than claiming Fisher failure globally.
4. Possible explanations — timestep instability, score-calibration vs synthetic-neutral-text distribution shift, or local quadratic approximation error — remain hypotheses; none is chosen.
5. Signed one-state NLL remains unsuitable as the sole gate; KL/JS and token/ranking changes are the primary immediate measures, with NLL aggregated over more real samples.
6. Supported provisional policy: per-block structured MLP decisions — Fisher-low in stable regions, protect high-Fisher channels everywhere, conservative/no pruning in unstable blocks until aligned held-out C4 tests. No full-model mask yet.
7. Next gate: test the same groups on multiple real held-out C4 texts with matched corrupted states (not only the built-in neutral paragraph), then expand blocks/ratios. Only if the low-Fisher advantage is reproducible should a ~5–10% coupled MLP pilot mask be attempted.

## Held-out C4 update: domain-aligned states in blocks 17 and 7

The same coupled-MLP interventions ran on three held-out real texts: `allenai/c4` config `en`, split `validation`, streaming rows 0,1,2, first 2000 chars after stripping (row 0 was shorter); inputs stored under `findings/inputs/` with SHA-256 provenance in `c4_validation_manifest.json`. All runs: seq_len 64, mask ratio 0.5, corruption seed 4242, 32 masked positions, 64 coupled channels, candidates fisher_low/fisher_high/magnitude_low/random, blocks 7 and 17. All dense replay deltas exactly 0. Correlations remain descriptive (no p-values; repeated candidate scores violate row independence). Artifacts: `results/mlp_causal_micro/c4_cross_text/cross_state_summary.json`, `combined_interventions.csv`.

**Block 17 on C4 (12 interventions, 3 texts).** Predicted vs KL 0.820484; JS 0.820484; max abs logit 0.842075; signed NLL 0.410242; absolute NLL 0.669342. Mean KL: fisher_low 4.600162e-05, fisher_high 0.001967285, magnitude_low 0.000233782, random 0.000348151. magnitude/fisher-low KL ratios: 7.738450, 5.572270, 2.186842 — Fisher-low better in all 3 texts. fisher_high largest KL in all 3. Flip-rate sums: fisher_low 0; fisher_high 0.09375; magnitude_low 0.03125; random 0.03125.

**Block 7 on C4 (12 interventions, 3 texts).** Predicted vs KL 0.561384; JS 0.561384; max abs logit 0.345467; signed NLL -0.539792; absolute NLL 0.518200. Mean KL: fisher_low 5.496736e-05, fisher_high 0.001938626, magnitude_low 4.303076e-05, random 8.719125e-05. magnitude/fisher-low KL ratios: 0.563073, 0.746129, 1.343456 — magnitude-low lower KL on 2/3 texts and lower mean KL. fisher_high largest KL in all 3. Flip-rate sums: fisher_low 0; fisher_high 0.125; magnitude_low 0; random 0.

**Overall C4 (24 interventions, 6 block-text combinations).** Predicted vs KL 0.735570; JS 0.735570; max abs logit 0.659386; signed NLL -0.112962; absolute NLL 0.559558.

**Revised interpretation:**

1. C4 domain alignment strengthens the block-17 Fisher-low evidence: it is now better than magnitude-low in all 6 tested block-17 states (3 neutral corruption states + 3 held-out C4 texts).
2. C4 does not eliminate the block-7 counterexample: magnitude-low is lower in 2/3 C4 texts and one neutral state. Generic domain shift alone is therefore not an adequate explanation, though sample-level calibration mismatch remains possible.
3. High-Fisher remains the largest-KL group in all 12 block-state/text combinations across both experiment sets: the strongest current result is high-Fisher protection.
4. Block identity must not be aggregated away; a global mask/policy is unsupported. Blocks 5–9 stay protected/conservative.
5. The next experiment is the 5% block-17 scale test reported below. No full-model mask is justified by the 0.52% results alone.

## Block-17 5% scale test on held-out C4

The coupled intervention was increased from 64 to 614 of 12,288 MLP channels (4.997%) in block 17 and repeated on the same three C4 texts. The Fisher, magnitude, and random groups contained 1.551%, 6.236%, and 4.954% of total predicted block damage, respectively.

| Candidate | Mean KL | Mean JS | Mean max-logit delta | Mean target-NLL delta | Sum of per-text top-1 flip rates |
|---|---:|---:|---:|---:|---:|
| Fisher-low | 0.000840946 | 0.000211656 | 0.400877 | +0.018507 | 0.09375 |
| Magnitude-low | 0.001351893 | 0.000337022 | 0.668839 | +0.005576 | 0.09375 |
| Random | 0.003804919 | 0.000966676 | 0.787500 | +0.027778 | 0.12500 |

Magnitude/Fisher-low KL ratios are 2.4317, 1.7596, and 1.1442 across the three texts. Fisher-low therefore remains the least distribution-changing 5% group on every text. The margin narrows relative to the 0.52% test, and Fisher does not beat magnitude on mean signed target-NLL delta or top-1 flips. The 5% intervention passes the KL/JS gate but not a complete quality gate. It is not yet evidence that a permanent 5% structural prune is safe. Artifacts: `results/mlp_causal_micro/block17_plan_s5.json` and `results/mlp_causal_micro/block17_s5_c4/`.

## Proposed method: reliability-gated consensus Fisher

The analysis supports an MLP-only method that first decides **where** Fisher is reliable, then decides **which coupled channels** to remove. It does not support a global raw-score threshold.

For block `b`, intermediate channel `k`, and timestep `t`, define the additive coupled damage

\[
d_{bkt}=d^{\mathrm{ff\_proj}}_{bkt}+d^{\mathrm{up\_proj}}_{bkt}+d^{\mathrm{ff\_out}}_{bkt},
\]

where the first two terms use output-row K-FAC damage and the last uses input-column K-FAC damage. This is the estimated loss cost of jointly deleting row `k` of `ff_proj`, row `k` of `up_proj`, and column `k` of `ff_out`.

Convert scores to within-block percentile ranks so timestep scale cannot dominate:

\[
m_{bk}=\operatorname{PctRank}_k\left(\sum_t \omega_t d_{bkt}\right),\qquad
q_{bk}=Q_{0.90,t}\left[\operatorname{PctRank}_k(d_{bkt})\right],
\]

with equal `\omega_t=1/T` for the current independent capture. Define the documented risk score

\[
r_{bk}=0.75m_{bk}+0.25q_{bk}.
\]

Use independent captures and timestep persistence as an eligibility gate, not as proof of safety. For a screening threshold `p_screen=0.20`,

\[
e_{bk}=\mathbf{1}\!\left[k\in\bigcap_c \operatorname{Bottom}_{p_{screen}}(m^{(c)}_b)\right]
\mathbf{1}\!\left[\frac{1}{T}\sum_t \mathbf{1}(\operatorname{PctRank}_k(d_{bkt})\le p_{screen})\ge0.90\right]
\mathbf{1}\!\left[r_{bk}\le p_{screen}\right].
\]

The proposed prune priority is

\[
S_{bk}=m_{bk}+\infty\,(1-e_{bk}),
\]

so ineligible or transiently important channels cannot be selected. Among eligible channels, lower mean-Fisher rank is preferred. High-Fisher channels are always protected.

A block receives a nonzero budget only after causal validation. Define the empirical reliability gate

\[
R_b=\frac{1}{N}\sum_{s=1}^{N}\mathbf{1}\left[\mathrm{KL}_{b,s}(\text{Fisher-low})<\mathrm{KL}_{b,s}(\text{magnitude-low})\right].
\]

For the initial pilot, use

\[
p_b=p_{max}\,\mathbf{1}(R_b\ge0.8),\qquad p_{max}=0.05.
\]

These constants are conservative starting settings, not optimized hyperparameters. Block 17 passes this gate on all six tested neutral/C4 states and at the 5% C4 scale. Block 7 does not; it receives `p_b=0`. Untested blocks also receive zero budget until their micro-interventions are measured. Temporal instability provides an additional reason to keep blocks 5–9 protected.

### Method implied by the current evidence

1. Build additive scores for coupled MLP channels only; do not independently prune the three matrices.
2. Use independent-calibration mean Fisher for ordering and cross-capture/timestep consensus as a hard eligibility veto.
3. Allocate budgets per block through held-out causal reliability, beginning with at most 5% in validated blocks.
4. Keep magnitude and random masks as controls, not as components mixed into the Fisher score. Block 7 does not yet justify a magnitude fallback; the supported action is no pruning there.
5. Validate aggregated target NLL, KL/JS, flips, and generation before physically slicing tensors. The current 5% block-17 result still fails this complete promotion gate because NLL does not prefer Fisher to magnitude.
6. Physically compress only after validation by slicing the same channel indices from both producer rows and the consumer columns. Zero-valued dense tensors are not a hardware result.
7. Exclude attention from this method until input-side `attn_out` head damage is reconstructed and coordinated Q/K/V/head interventions pass the same causal gate.

This is a plausible, analysis-supported research method, not a finalized pruning algorithm. Its strongest supported parts are coupled structure, high-damage protection, per-block gating, and Fisher ordering in block 17. The consensus eligibility rule and the `R_b` threshold still require direct full-mask validation.

## Current measured temporal behavior

- Independent calibration rankings are internally reproducible across the available C4 captures.
- Adjacent timestep rankings are similar, but low-`t` and high-`t` endpoints differ.
- `attn_out` is the least static-friendly projection family.
- Blocks 5–9 are the weakest static region.
- Blocks 15–19 are the best initial static-test region.
- Blocks 20–31 gain the most descriptive mask agreement from temporal buckets.
- Input activation order is much more stable than full Fisher-damage order, so gradients and weights drive much of the changing decision.

These statements describe estimator behavior, not pruning safety.

## Candidate pruning policies

### Mean Fisher

Use the bottom channels of the timestep-aggregated damage. This is the primary static scientific baseline.

### Rank-robust Fisher

Use

```text
0.75 * percentile_rank(mean_damage)
+ 0.25 * quantile_0.90(percentile_rank(damage_at_each_timestep))
```

This protects channels that are briefly high-ranked even when a whole timestep has a small score scale.

### Magnitude control

Prune the lowest row/column weight energy. This determines whether Fisher statistics add information beyond checkpoint magnitude.

### Random-band control

A seeded random mask with the same channel count measures the scale of damage expected without informed selection.

## Promotion criteria

A score is useful only if it ranks controlled interventions consistently with measured effects. Required immediate metrics are:

- masked-token negative-log-likelihood change;
- dense-to-ablated KL and Jensen–Shannon divergence;
- top-token flip rate;
- probability change on the dense model’s selected token;
- confidence-order changes affecting which positions would unmask;
- later-block activation drift where feasible.

Static full-model pruning is attempted only after low-, medium-, and high-score intervention bands show the expected ordering on held-out corrupted states.
