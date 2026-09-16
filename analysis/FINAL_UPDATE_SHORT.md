# LLaDA Pruning: Clear Results Update

## Data analyzed

The model has **32 transformer blocks**. Each block contains 7 analyzed projections:
`q_proj`, `k_proj`, `v_proj`, `attn_out`, `ff_proj`, `up_proj`, and `ff_out`.
Therefore, each experiment contains **224 block–projection units**.

The primary experiment is the **2048-context, 256-step independent run**. It saved scores at **64 timesteps from t=15 to t=960**. Each saved score is a vector containing one importance value per channel in one projection.

Lower importance means a better pruning candidate. Importance estimates combine:

```text
weight size × input activation × output loss sensitivity
```

## What each reported number means

| Result | Exact calculation | Meaning |
|---|---|---|
| **Adjacent rank = 0.957** | Inside each of the 224 projections, Spearman correlation was calculated between channel-score vectors at consecutive saved timesteps: `15 vs 30`, `30 vs 45`, and so on. The 63 correlations were averaged per projection, then averaged across 224 projections. | Neighboring timesteps usually rank channels similarly. Importance changes smoothly rather than randomly. |
| **Early/late rank = 0.573** | For each projection, its channel-score vector at `t=15` was compared with its vector at `t=960`. Results were averaged across 224 projections. | The two ends of denoising only moderately agree. Smooth small changes accumulate into substantial full-trajectory change. |
| **Static-mask overlap = 0.817** | For each projection, scores were summed over all 64 timesteps to create one static mask. At 50% sparsity, its bottom-half channels were compared with the bottom-half channels selected separately at every timestep. Jaccard overlap was averaged over 64 timesteps and then over 224 projections. | One permanent mask reproduces about 82% mask agreement on average. This measures mask consistency, not model accuracy. |
| **Early/late mask overlap = 0.551** | At 50% sparsity, the channel set pruned at `t=15` was compared directly with the set pruned at `t=960`, then averaged over 224 projections. | Only moderate agreement exists between endpoint pruning decisions. |
| **Four-bucket gain = +0.065** | The 64 timesteps were split into four consecutive groups of 16. Four group-specific masks were built. Their average timestep overlap minus the one-static-mask overlap was calculated per projection, then averaged over 224 projections. | Four masks fit timestep-specific score decisions about 0.065 better than one mask. This does not yet prove better accuracy or speed. |
| **Identity CV = 0.261** | Within every projection, each timestep's score vector was divided by its own mean to remove global scale. For each channel, variation across 64 timesteps was divided by its temporal mean. The median channel value was taken per projection, followed by the median across 224 projections. | Channel identities still change over time, but considerably less than in the trajectory capture. Lower is more stable. |

## What “rank correlation between experiments” means

This was **not a correlation between different layers**.

For the same projection in the same block—for example, block 7 `attn_out`—we first aggregated its channel scores across all timesteps in experiment A. We did the same in experiment B. Spearman correlation was then calculated between those two channel vectors. This was repeated for all matching 224 block–projection units, and the correlations were averaged.

Results:

- Independent 2048 run versus independent 256-step run: **0.980** average rank correlation.
- Independent 1024 run versus independent 2048 run: **0.977**.
- Independent 1024 run versus independent 256-step run: **0.967**.
- Any independent run versus trajectory run: only **0.255–0.279**.

Therefore, independent experiments repeatedly select similar important channels. The trajectory experiment selects a substantially different ordering and should not yet be mixed with them.

At 50% sparsity, independent 2048 and independent 256-step aggregate masks have **0.912 mean Jaccard overlap**. This means their final pruning sets strongly agree, not that 91.2% model quality is retained.

## Layer-level conclusions

These statements use the primary experiment at **50% channel threshold**.

For each block, every stability metric was first calculated separately for its 7 projections. The seven results were then averaged to obtain one block summary.

- Blocks **5–9** have the lowest average static-mask agreement. Their pruning choices change most across timesteps.
- Blocks **15–19** have relatively stable mask choices. They are good candidates for the first controlled pruning experiment, but are not yet proven safe.
- Blocks **20–31** show the largest improvement from four timestep buckets. They are the main region for a later dynamic-mask experiment.
- Block 7 `attn_out` has static overlap **0.634**, making it the clearest timestep-sensitive projection.
- `attn_out` is generally less stable than Q/K projections and should receive a separate or smaller pruning budget.

## Relative score

For one projection and timestep:

```text
relative score = mean channel score at that timestep
                 ÷ mean score for that projection across all timesteps
```

- `1.0×`: equal to that projection's own temporal average.
- `2.0×`: twice its own temporal-average scale.
- `0.5×`: half its own temporal-average scale.

It does **not** mean twice the accuracy, twice the loss, or twice the importance of another layer. It only shows when the same projection becomes globally more or less sensitive.

## Final interpretation and next step

The analysis establishes **score reproducibility and timestep stability**. It does not yet establish actual pruning quality.

Next, build 20% and 30% static masks from the independent 256-step capture. Protect blocks 5–9 and `attn_out` initially. Then prune one layer or group at a time and measure actual loss, probability KL/JS divergence, token flips, and unmask-position changes. Only after that validation should four timestep masks or higher sparsity be tested.

## Additional analysis completed before pruning

### 1. Cross-run and cross-timestep pruning consensus

For each matching block–projection unit, masks were built separately from all three independent experiments. We also counted how frequently every channel appeared in the primary run's timestep-specific prune masks.

| Nominal threshold | Cross-run mask Jaccard | Prune budget agreed by all 3 runs | Prune budget low-ranked in at least 90% of timesteps | Mean-mask vs robust-mask Jaccard |
|---:|---:|---:|---:|---:|
| 20% | 0.813 | 84.4% | 48.5% | 0.934 |
| 30% | 0.847 | 87.4% | 56.6% | 0.954 |

These percentages describe agreement inside the proposed prune budget. For example, at a 20% threshold, 84.4% of that proposed set is selected by all three independent runs. Only 48.5% of the proposed set remains low-ranked in at least 90% of the 64 timesteps.

A stricter **safe-core candidate** was defined as a channel that:

1. is selected by all three independent aggregate masks;
2. is selected in at least 90% of primary-run timesteps; and
3. is also selected by the robust rank-risk mask.

At the 20% threshold, this intersection contains **9.47% of all channels**, or **47.4% of the intended 20% prune budget**. At the 30% threshold it contains **16.65% of all channels**, or **55.5% of that budget**.

“Safe core” means high statistical agreement, not proven zero quality loss.

### 2. Are the same input channels active across timesteps?

This used the K-FAC activation backup containing 256 available timesteps from `t=3` to `t=768`. Sixty-four evenly spaced timesteps were analyzed. The lowest 20% of `diag_A` values were treated as low-activation input channels.

| Activation result | Exact meaning |
|---|---|
| Adjacent activation rank = **0.998** | The input-channel activation ordering is almost identical at neighboring sampled timesteps, averaged over all 224 projections. |
| Early/late activation rank = **0.806** | Input-channel ordering remains fairly similar between `t=3` and `t=768`, but is not identical. |
| Adjacent low-activation Jaccard = **0.957** | Neighboring timesteps select nearly the same bottom-20% activation channels. |
| Early/late low-activation Jaccard = **0.592** | The endpoint low-activation sets overlap only moderately. |
| Persistent-low coverage = **77.8%** | Of a 20% low-activation budget, 77.8% remains in the low set for at least 90% of sampled timesteps. |
| Always-low coverage = **65.4%** | Of that budget, 65.4% remains low at every one of the 64 sampled timesteps. |
| Activation vs input-damage rank = **0.838** | Aggregate activation is strongly related to input-side Fisher damage. |
| Low-activation vs low-damage Jaccard = **0.589** | The actual bottom-20% sets only moderately overlap. Activation alone would select many different channels from Fisher damage. |

Q, K, and V have identical `diag_A` statistics because they consume the same normalized attention input. `ff_proj` and `up_proj` also have identical input-activation statistics because they consume the same MLP input. This confirms that activation is shared, but the weights and output gradients make their final damages different.

Important artifact warning: this activation backup uses timestep keys `3–768`, while the primary score pickle uses 64 saved keys `15–960`. Their timestep mapping must be audited before combining their values directly.

## Concrete direction: analyze first, then prune in stages

We should **not apply a final 20–50% mask yet**. The correct sequence is:

### Stage 0 — required audit

- Verify why the activation backup and score pickle have different timestep ranges.
- Verify timestep direction, masking ratio, sample count, loss reduction, and gradient averaging.
- Confirm that all 224 intended projections map to the correct model tensors.

### Stage 1 — low-risk pilot

- Build the 20%-threshold safe-core intersection described above.
- Its current average size is approximately **9.47% of channels**.
- Keep `attn_out` and blocks 5–9 under separate reporting because their consensus is weakest.
- Apply one block or coupled group at a time, not the whole model immediately.

### Stage 2 — causal validation

For every tested layer/group, measure:

- actual calibration-loss change;
- dense-versus-pruned KL and Jensen–Shannon divergence;
- top-token flip rate and confidence change;
- changed unmask-position set;
- downstream activation drift in later blocks.

Check whether predicted Fisher damage ranks interventions in the same order as measured damage. If it does not, revise the score before increasing sparsity.

### Stage 3 — first full static comparison

Compare on identical prompts and seeds:

1. unpruned model;
2. corrected magnitude/Wanda baseline;
3. safe-core mask;
4. full 20% mean-Fisher mask;
5. full 20% robust-Fisher mask.

Record quality, likelihood/loss, checkpoint size, VRAM, latency, and tokens per second. Dense tensors containing zeros do not count as measured acceleration.

### Stage 4 — only after the 20% result passes

- Increase to 30% pruning.
- Test coupled MLP channels and coordinated attention heads.
- Compare one static mask with 2 and 4 timestep masks.
- Test hardware-supported 2:4 sparsity.
- Finally repeat the matched protocol on an autoregressive model.

## Final decision

The evidence is strong enough to begin a **small safe-core pruning pilot**, but not strong enough to choose the final mask or sparsity. The next decisive evidence must come from actual loss, probability, downstream-activation, and generation measurements after controlled pruning.
