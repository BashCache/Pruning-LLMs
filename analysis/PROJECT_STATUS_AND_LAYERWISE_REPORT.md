# LLM pruning study: status, layerwise findings, AR comparison, and next experiments

## Executive summary

The project now has a working modular pruning framework, four analyzed
timestep-score captures for LLaDA-8B, three K-FAC backups, a preliminary Wanda
run, and statistical analyses at 20%, 30%, 40%, and 50% channel thresholds.
The new layerwise analysis separates all 32 transformer blocks and all seven
linear projections per block.

The strongest measured conclusions are:

1. Independent diffusion calibration is reproducible across 1024/2048 context
   and 32/64 saved timesteps (aggregate rank correlation 0.967--0.980).
2. Trajectory calibration produces a different ranking (0.255--0.279 versus
   independent captures) and has an extreme gradient-driven endpoint collapse.
3. Adjacent timestep rankings are stable, but early and late timestep rankings
   differ substantially. One static mask is plausible, but not uniformly good
   for every layer and projection.
4. Blocks 5--9 have the weakest static agreement. Blocks 20--31 show the
   largest potential gain from timestep buckets. `attn_out` is generally the
   most timestep-sensitive projection.
5. No matched pruned checkpoint or saved dense/pruned logits exists in the
   results directory. Consequently, probability change is not yet measured;
   the current evidence is saliency and mask stability, not output behavior.

## What has been completed

```mermaid
flowchart LR
    A[Proposal and hypotheses] --> B[Modular pruning framework]
    B --> C[Independent K-FAC captures<br/>1024 and 2048 context]
    B --> D[Trajectory K-FAC capture<br/>2048 context]
    C --> E[256-step independent capture]
    C --> F[Cross-dataset rank and mask analysis]
    D --> F
    E --> F
    D --> G[Activation/gradient magnitude diagnosis]
    F --> H[20/30/40/50% mask-overlap analysis]
    H --> I[32-block x 7-projection analysis]
    B --> J[Preliminary 50% Wanda run]
    I --> K[Current pruning recommendation]
    G --> K
    J --> L[Baseline problems identified]
```

### Repository implementation

The framework registers Wanda, SparseGPT, sink-aware Wanda/SparseGPT, and
EigenDamage-style pruning. It contains activation, gradient, and Hessian
collectors; unstructured, structured, and N:M strategies; evaluation and
efficiency metrics; sparse serialization; and benchmark utilities.

### Collected artifacts

There are four complete score pickles, each covering 224 linear layers:
32 transformer blocks times `q_proj`, `k_proj`, `v_proj`, `attn_out`,
`ff_proj`, `up_proj`, and `ff_out`. No non-finite values were found. The three
K-FAC backups retain diagonal activation and gradient factors needed for
weight-, channel-, and head-level reconstruction.

### Existing analyses

- Dataset and projection comparisons at four sparsity thresholds.
- Timestep rank correlation and prune-mask Jaccard overlap.
- Static versus four-bucket mask agreement.
- Trajectory score magnitude and timestep-correlation visualization.
- Direct activation/gradient RMS analysis showing that the trajectory endpoint
  collapse is gradient-driven rather than activation-driven.
- A layerwise output containing one row per block and another containing all
  224 block/projection combinations.

## Layer-by-layer findings

The detailed 32-row table is in
[`results/layerwise_analysis/LAYER_REPORT.md`](../results/layerwise_analysis/LAYER_REPORT.md),
and the complete 224-row table is in
[`block_projection_metrics.csv`](../results/layerwise_analysis/block_projection_metrics.csv).

### Depth regions

| Region | Observed behavior | Pruning implication |
|---|---|---|
| Blocks 0--3 | Good average static overlap (0.801--0.836), but large channel-identity variation in some projections | Do not infer safety from overlap alone; validate low sparsity and preserve residual-critical outputs |
| Blocks 4--9 | Lowest static overlap; minimum at block 7 (0.766) | Protect initially or assign lower sparsity; block 7 `attn_out` is the clearest dynamic candidate |
| Blocks 10--19 | Static overlap improves; blocks 15 and 17 are most static-friendly | Best initial region for controlled pruning trials, subject to causal loss tests |
| Blocks 20--31 | Very high adjacent stability but largest four-bucket gains; full-trajectory ordering still drifts | Static masks may work, but this is the priority region for a later bucket-mask ablation |

The five least static blocks are 7, 6, 5, 9, and 8. The largest four-bucket
gains occur in blocks 24, 29, 26, 23, and 31. These two lists differ because
“poor static agreement” and “large benefit from temporal specialization” are
not the same statistic.

### Projection behavior

| Projection | Most sensitive block | Primary-capture static overlap | Interpretation |
|---|---:|---:|---|
| `attn_out` | 7 | 0.634 | Most fragile static projection; protect or allocate separately |
| `ff_out` | 7 | 0.767 | Must be coupled to the same gated-MLP intermediate channel |
| `ff_proj` | 4 | 0.757 | Jointly prune with `up_proj` and `ff_out` |
| `up_proj` | 6 | 0.756 | Jointly prune with `ff_proj` and `ff_out` |
| `q_proj` | 1 | 0.770 | Usually stable across time, but early blocks can differ |
| `k_proj` | 7 | 0.812 | Most static-friendly projection family overall |
| `v_proj` | 31 | 0.755 | Late-layer exception; rejects a simple monotonic depth rule |

```mermaid
flowchart TB
    X[One transformer block] --> A1[q_proj]
    X --> A2[k_proj]
    X --> A3[v_proj]
    A1 --> AT[Attention heads]
    A2 --> AT
    A3 --> AT
    AT --> AO[attn_out input slices]
    X --> F1[ff_proj rows]
    X --> F2[up_proj rows]
    F1 --> M[Shared gated MLP channel]
    F2 --> M
    M --> FO[ff_out columns]
    AO --> R1[Residual stream]
    FO --> R1
```

The graph is also the structural pruning constraint: attention pieces and
gated-MLP pieces cannot be independently removed while claiming head/channel
compression.

## Why diffusion pruning differs from autoregressive pruning

Both families can use magnitude, Wanda, Fisher, K-FAC, or reconstruction-based
scores. The difference is the distribution of states on which those scores
must be valid and how a perturbation changes future computation.

| Property | Autoregressive model | Masked diffusion LM |
|---|---|---|
| Attention | Causal; token sees its prefix | Bidirectional/non-causal over current corrupted sequence |
| Prediction target | Next token | Every currently masked token |
| Inference state | Prefix grows one token at a time | Mask ratio decreases through repeated refinement |
| Model calls | Roughly one sequential call per generated token, often with KV cache | Many full-sequence denoising calls, with parallel token proposals |
| Error propagation | A changed token alters every later conditional and cached state | Changed logits alter token proposals, confidence ordering, which positions unmask, and later refinements |
| Calibration axis | Position/prefix length and prompt distribution | Corruption level, timestep, masked-token ratio, and trajectory history |
| Static-mask assumption | One next-token regime is often a reasonable default | Must remain useful across substantially different corruption regimes |
| Dynamic pruning key | Usually depth/token phase, if used at all | Masked-token ratio or learned denoising phase—not loop index alone |

```mermaid
sequenceDiagram
    participant AR as AR model
    participant D as Diffusion LM
    Note over AR: causal next-token generation
    AR->>AR: prefix -> logits for token k
    AR->>AR: sample token k
    AR->>AR: changed token becomes future context
    Note over D: iterative parallel refinement
    D->>D: corrupted sequence -> logits at all masked positions
    D->>D: compute token confidence
    D->>D: reveal highest-confidence positions
    D->>D: new mask pattern changes the next full pass
```

For AR, a layer's pruning damage is normally averaged over next-token examples.
For LLaDA, the corresponding damage is timestep-dependent:

```text
d[layer, i, j, t] = 0.5 * W[layer, i, j]^2
                         * diag_G[layer, i, t]
                         * diag_A[layer, j, t]
```

A deployable static score integrates over the generation distribution
`pi[t]`. A robust score supplements this mean with a high quantile of within-
timestep percentile rank, protecting a weight that is briefly important even
when that timestep has a small global gradient scale.

The project does not yet contain an AR K-FAC capture, so claims about different
AR depth allocation remain hypotheses. The controlled AR experiment must use
a size-matched model, identical data/calibration count, structural granularity,
sparsity, and evaluation budget.

## How pruning can change final probabilities

In the current low-confidence LLaDA sampler, each iteration computes logits
for the full sequence, converts them with softmax, selects a proposed token at
each masked position, ranks those proposals by their probability, and unmasks
the most confident positions. Pruning can therefore change both token identity
and the *order in which positions become fixed*.

```mermaid
flowchart LR
    W[Pruned weights] --> H[Changed hidden states]
    H --> Z[Changed vocabulary logits z]
    Z --> P[p = softmax z]
    P --> T[Possible top-token flip]
    P --> C[Changed confidence ordering]
    C --> U[Different positions unmasked]
    T --> N[Different next denoising state]
    U --> N
    N --> F[Different final sequence distribution]
```

Probability change must be measured at every diffusion step and masked
position, then at the final step. For dense distribution `p` and pruned
distribution `q`, record:

- `KL(p || q)` and symmetric Jensen--Shannon divergence;
- top-1 token flip rate and top-k set overlap;
- change in probability assigned to the dense model's selected token;
- entropy change `H(q) - H(p)`;
- true-token negative-log-likelihood change where a reference exists;
- confidence-rank Spearman correlation;
- Jaccard overlap of positions selected for unmasking;
- final token agreement, edit distance, and task score.

These metrics should be broken down by timestep bucket, sequence position,
layer/projection pruned, and sparsity. A final-only KL is insufficient because
two models can finish similarly after taking very different refinement paths,
or diverge because of one early confidence-ordering change.

### Layer attribution experiment

To determine how each layer changes probabilities, keep the input corruption,
seed, and mask schedule fixed and prune exactly one target at a time:

1. one complete block;
2. one projection within a block;
3. one coupled MLP channel group;
4. one coordinated attention head;
5. the full proposed mask.

For each intervention, compare dense and pruned logits on the same pre-recorded
states first (“teacher-forced trajectory”). Then run free trajectories where
each model chooses its own unmasking states. The first isolates immediate logit
sensitivity; the second measures accumulated generation effects.

```mermaid
flowchart TD
    S[Recorded corrupted states] --> D[Dense forward]
    S --> P[One-layer pruned forward]
    D --> M[Immediate probability metrics]
    P --> M
    M --> R{Pass causal validation?}
    R -- No --> X[Protect layer or revise score]
    R -- Yes --> G[Free-trajectory paired generation]
    G --> E[Final quality and efficiency evaluation]
```

## Recommended pruning policy from current evidence

1. Use `independent_2048_256steps` as the primary estimator. Use the other two
   independent captures as reproducibility checks.
2. Do not mix trajectory magnitudes into the primary score until its loss and
   gradient normalization are audited.
3. Begin at 20% and 30% layerwise sparsity. Protect blocks 4--9 and
   `attn_out`, or give them lower budgets, during the first experiment.
4. Use blocks 15--19 as early pruning candidates, but promote them only if
   measured loss and probability shifts validate their predicted damage.
5. Use per-layer/per-projection percentile scores initially; raw global
   thresholds can confuse layer scale with relative importance.
6. Compare mean Fisher with robust Fisher (`lambda` 0.1, 0.25, 0.5).
7. After static masks work, test four masks, focusing analysis on blocks
   20--31. Select masks using current masked-token ratio.
8. For acceleration, test 2:4 masks with supported sparse kernels. Zeros in a
   dense tensor do not reduce checkpoint size, VRAM, or latency automatically.

## Required validation gates

```mermaid
flowchart TD
    A[Audit collection semantics] --> B[Reconstruct scores one layer/shard at a time]
    B --> C[Single-layer predicted vs measured damage]
    C -->|Spearman and probability shift acceptable| D[20% and 30% static masks]
    C -->|Poor agreement| B
    D --> E[End-to-end DLM quality]
    E --> F[2:4 kernel benchmark]
    E --> G[1 vs 2 vs 4 timestep masks]
    F --> H[AR control with matched protocol]
    G --> H
    H --> I[Model-family conclusions]
```

The collection audit must verify timestep direction, mask-ratio mapping,
sample counts, loss reduction, gradient averaging, `pi[t]`, and any importance
weight `pi[t]/q[t]`.

## Limitations and unresolved issues

- No AR score capture has been downloaded or generated, so the AR comparison
  is mechanistic and experimental—not an empirical layerwise comparison yet.
- No dense/pruned logit pairs or complete pruned checkpoint exist under
  `results`; final probability changes cannot yet be numerically reported.
- The preliminary Wanda run pruned only 15 of 290 reported prunable layers.
- Its dense baseline perplexity was 1288.45, generation/prefill timing was
  disabled, and physical model size/VRAM did not improve. It should not be used
  to choose a final pruning method.
- Mask overlap evaluates stability of a scoring rule; it does not establish
  accuracy, likelihood, generation quality, or hardware speed.

## Output index

- `analysis/pruning_explorer.html`: self-contained interactive explanation and
  layer explorer built from the real CSV measurements.
- `analysis/build_pruning_explorer.py` and `pruning_explorer.template.html`:
  reproducible generator and editable source for the explorer.
- `analysis/DOWNLOADED_ARTIFACTS_ANALYSIS.md`: artifact-level conclusions and
  proposed scoring formula.
- `analysis/PRUNING_FORMULA_AND_NEXT_STEPS.md`: mathematical derivation and
  trajectory magnitude diagnosis.
- `results/timestep_scores_all/`: 50% dataset/projection metrics.
- `results/timestep_scores_s02`, `s03`, `s04`: 20%, 30%, and 40% analyses.
- `results/layerwise_analysis/LAYER_REPORT.md`: all 32 block summaries.
- `results/layerwise_analysis/block_projection_metrics.csv`: all 224
  block/projection summaries.
- `results/illada8b/wanda_50/`: preliminary Wanda result and its measurement
  context.
