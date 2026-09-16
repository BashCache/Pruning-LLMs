# Complete findings and proposed pruning method

## 1. Current status

This is the canonical consolidated report for the LLaDA pruning investigation. It records the evidence available through the construction of the first consensus-gated 5% coupled-MLP mask and its first held-out C4 intervention.

The strongest conclusion is not that one global Fisher mask is ready. The supported direction is:

> Use Fisher primarily to protect high-damage structures, prune only coupled MLP channels, make decisions per block, and allow a block to receive a budget only after low-Fisher interventions outperform controls on matched held-out states.

The proposed method is called **Reliability-Gated Consensus Fisher**. It is a research method under causal validation, not yet a production pruning algorithm.

## 2. Model and available evidence

### Checkpoint

- Model: local `LLaDA-8B-Instruct` checkpoint.
- Architecture: 32 transformer blocks.
- Hidden width: 4096.
- MLP width: 12,288.
- Attention heads: 32.
- Checkpoint index size: 16,031,162,368 bytes.
- Analyzed linear projections per block: `q_proj`, `k_proj`, `v_proj`, `attn_out`, `ff_proj`, `up_proj`, `ff_out`.
- Total analyzed block/projection units: 224.

### Primary score capture

- Dataset: C4 independent corruption calibration.
- Context: 2048.
- Available score points: 64 timesteps from numeric `t=15` to `t=960`.
- Score artifact: `/home/vanshnawander/ANLP/Pruning-timestep-256/c4-2048-256-timesteps-instruct/pruning_scores.pkl`.

Two additional independent captures are available at 1024 and 2048 context with 32 timestep points. A trajectory capture exists but remains diagnostic because its score ranking differs materially and its gradient scale collapses strongly.

## 3. What the weights do

### Attention

- `q_proj` creates query channels.
- `k_proj` creates key channels.
- `v_proj` creates value channels.
- `attn_out` mixes concatenated attention-head outputs into the residual stream.

A complete attention head must be removed jointly from matching Q, K, and V output slices and the corresponding `attn_out` input slice.

### Gated MLP

- `ff_proj` creates the gate branch.
- `up_proj` creates the value branch.
- Their elementwise product creates the intermediate representation.
- `ff_out` maps the intermediate representation back to the residual stream.

Intermediate channel `k` is one structure. Structured deletion must jointly remove:

1. row `k` of `ff_proj`;
2. row `k` of `up_proj`;
3. column `k` of `ff_out`.

Independent pruning of these three tensors is not a valid structured MLP method.

## 4. K-FAC/Fisher score semantics

For one linear weight `W[i,j]`, diagonal K-FAC/OBD estimated damage is

\[
d_{ij,t}=\frac{1}{2}W_{ij}^{2}\,G_{i,t}\,A_{j,t}.
\]

The factors represent:

- `W²`: removed connection strength;
- `diag_A`: use of the input direction;
- `diag_G`: objective sensitivity of the output direction.

Magnitude omits activation and objective sensitivity. Activation-only scoring omits output sensitivity. Fisher remains a local quadratic approximation, so it must be tested by intervention.

### Corrected channel axes

The score vectors were reconstructed from the K-FAC backup at 51 overlapping timesteps.

- `attn_out` matches output-row damage `0.5 * diag_G * diag_WAW`: mean Spearman 0.999988.
- The `attn_out` input-column formula has mean Spearman 0.001299 and is not the saved score.
- `ff_out` matches input-column damage: mean Spearman approximately 0.999998.
- Q/K/V, `ff_proj`, and `up_proj` match output-row damage: approximately 0.999996–0.999998.

Therefore the saved `attn_out` score cannot be used for attention-head input slicing. Input-side `attn_out` head damage must be reconstructed from the K-FAC backup before attention pruning is tested.

## 5. Timestep behavior

### Score drift

For the primary capture:

- adjacent-timestep rank correlation: 0.957;
- low/high numeric endpoint correlation: 0.573;
- static 50% mask Jaccard: 0.817;
- endpoint 50% mask Jaccard: 0.551;
- four-bucket mask-agreement gain: +0.065;
- normalized channel identity CV: 0.261.

Importance changes smoothly at adjacent timesteps but accumulates meaningful endpoint drift.

### Number of masks

Fraction of each local prune set recovered by timestep buckets:

| Masks | 20% | 30% | 50% |
|---:|---:|---:|---:|
| 1 | 0.8141 | 0.8470 | 0.8962 |
| 2 | 0.8503 | 0.8779 | 0.9177 |
| 4 | 0.8806 | 0.9034 | 0.9354 |
| 8 | 0.8951 | 0.9155 | 0.9436 |
| 16 | 0.9101 | 0.9277 | 0.9518 |

Four masks are a descriptive elbow, but no dynamic-mask quality or runtime benefit has been demonstrated.

### Timestep-density convergence

Relative to the 64-point aggregate:

| Points | Aggregate rank correlation | Shared bottom-20% mask |
|---:|---:|---:|
| 8 | 0.98062 | 0.9039 |
| 16 | 0.99103 | 0.9378 |
| 32 | 0.99682 | 0.9647 |

More timestep density is lower priority than more texts, seeds, blocks, and causal interventions.

## 6. Activation behavior

Using all 256 available activation timesteps:

- adjacent activation Spearman: 0.99857;
- endpoint activation Spearman: 0.80633;
- persistent bottom-20% activation at least 90% of timesteps: 0.77865;
- always-low activation coverage: 0.63866;
- aggregate activation versus input-damage Spearman: 0.80154;
- bottom-20% activation/damage Jaccard: 0.56339.

Activation ordering is exceptionally stable, but activation alone does not identify low Fisher damage reliably enough. Weights and gradients materially change the pruning decision.

## 7. Weight magnitude versus Fisher

Corrected global unweighted layer means:

### 20% channel budget

- Fisher/weight-energy Spearman: 0.244118.
- Fisher/magnitude mask Jaccard: 0.227948.
- Fisher-selected predicted damage: 0.043141.
- Magnitude-selected predicted damage: 0.299031.
- Robust-selected predicted damage: 0.043268.
- Top-20%-damage concentration: 0.706664.

Magnitude selects approximately 6.93 times as much estimated Fisher damage as Fisher at this budget.

### 30% channel budget

- Fisher/magnitude mask Jaccard: 0.293786.
- Fisher-selected damage: 0.071460.
- Magnitude-selected damage: 0.375860.
- Robust-selected damage: 0.071579.
- Top-30%-damage concentration: 0.767241.

Magnitude and Fisher select materially different channels. Mean and robust Fisher are very similar at these budgets. These are predicted-damage findings, not causal quality results.

## 8. Resource-safe causal experiment infrastructure

The first automatic 8-bit `device_map="auto"` load caused the desktop application to terminate during model construction. It never reached a forward and the offload directory remained empty. Quantization/device-map construction is the likely mechanism, but this was not independently proven.

The working implementation uses checkpoint-native BF16 streaming:

- model initialized on `meta`;
- existing safetensor shards are used directly as the SSD weight source;
- only `model.transformer.ln_f.weight` remains resident;
- embedding, each transformer block, and output matrix stream to the GPU when executed;
- no duplicate 16 GB model is created;
- expandable CUDA allocator segments are enabled;
- typical peak allocated GPU memory: 2,977 MB;
- typical process high-water RSS: approximately 2.0–2.2 GB;
- forward time: approximately 21–24 seconds for sequence length 64.

Every completed causal run performs a final dense replay after hook removal. All recorded replay differences are exactly zero.

## 9. Causal micro-intervention findings

All interventions are reversible functional ablations on identical corrupted states. A shared channel index is zeroed in both `ff_proj` and `up_proj`, making the gated intermediate channel zero without modifying checkpoint weights.

### Initial block-17, 64-channel pilot

On one 64-token, 50%-masked state:

| Candidate | Predicted damage fraction | NLL delta | KL | JS | Top-1 flip | Top-5 Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| Fisher-low | 0.0012475 | -0.001188 | 0.0000380 | 0.00000937 | 0 | 1.000 |
| Fisher-mid | 0.0040352 | +0.019089 | 0.001478 | 0.000369 | 0.0625 | 1.000 |
| Fisher-high | 0.0701031 | +0.006007 | 0.003099 | 0.000762 | 0 | 0.9375 |
| Robust-low | 0.0012738 | -0.001376 | 0.0000439 | 0.0000108 | 0 | 1.000 |
| Magnitude-low | 0.0153304 | -0.004110 | 0.000468 | 0.000116 | 0 | 0.9792 |
| Random | 0.0058829 | +0.004065 | 0.0000778 | 0.0000195 | 0 | 1.000 |

Predicted damage correlates with KL and JS much better than with signed NLL. Fisher-low and robust-low are similar; this did not establish a robust-score advantage.

### Neutral-text states across blocks 17 and 7

Three states used mask ratios 0.25, 0.50, and 0.75 with different seeds.

Block 17:

- predicted damage versus KL/JS Spearman: 0.842075;
- Fisher-low mean KL: 0.00003843;
- magnitude-low mean KL: 0.00030119;
- magnitude/Fisher-low KL ratio: 6.74, 12.31, 5.44 across states;
- Fisher-high largest KL in all states.

Block 7:

- predicted damage versus KL/JS Spearman: 0.475017;
- Fisher-low mean KL: 0.00010472;
- magnitude-low mean KL: 0.00007006;
- magnitude/Fisher-low KL ratio: 1.89, 0.089, 1.64;
- Fisher-high largest KL in all states.

Block 7 is a counterexample to one global low-Fisher policy. High Fisher still identifies critical groups, but fine-grained ordering among low candidates is unreliable there.

### Held-out C4, 64-channel interventions

Three provenance-recorded C4 validation texts were evaluated at 50% masking.

Block 17:

- Fisher-low mean KL: 0.00004600;
- magnitude-low mean KL: 0.00023378;
- random mean KL: 0.00034815;
- magnitude/Fisher-low KL ratio: 7.74, 5.57, 2.19;
- Fisher-low beats magnitude on every text.

Block 7:

- Fisher-low mean KL: 0.00005497;
- magnitude-low mean KL: 0.00004303;
- random mean KL: 0.00008719;
- magnitude/Fisher-low KL ratio: 0.563, 0.746, 1.343;
- magnitude beats Fisher on two of three texts.

C4 domain alignment does not remove the block-7 counterexample. Sample-level mismatch, timestep instability, and approximation error remain possible explanations.

### Block-17 mean-Fisher 5% scale test

The intervention was increased to 614/12,288 channels, or 4.997%.

| Candidate | Predicted damage | Mean KL | Mean JS | Mean NLL delta | Flip-rate sum |
|---|---:|---:|---:|---:|---:|
| Fisher-low | 0.015515 | 0.000841 | 0.000212 | +0.018507 | 0.09375 |
| Magnitude-low | 0.062364 | 0.001352 | 0.000337 | +0.005576 | 0.09375 |
| Random | 0.049536 | 0.003805 | 0.000967 | +0.027778 | 0.12500 |

Fisher has the lowest KL/JS on all three texts. Magnitude/Fisher KL ratios are 2.43, 1.76, and 1.14. The advantage narrows at larger pruning. Fisher does not beat magnitude on mean signed target NLL or top-1 flips, so 5% mean-Fisher is not promoted as safe.

## 10. Proposed method: Reliability-Gated Consensus Fisher

### 10.1 Coupled MLP damage

For block `b`, intermediate channel `k`, timestep `t`:

\[
d_{bkt}=d^{ff\_proj}_{bkt}+d^{up\_proj}_{bkt}+d^{ff\_out}_{bkt}.
\]

The first two terms are output-row damage; `ff_out` is input-column damage. This is the additive local cost of deleting the complete coupled channel.

### 10.2 Mean and timestep-risk ranks

\[
m_{bk}=\operatorname{PctRank}_k\left(\sum_t \omega_t d_{bkt}\right),
\]

\[
q_{bk}=Q_{0.90,t}\left[\operatorname{PctRank}_k(d_{bkt})\right],
\]

\[
r_{bk}=0.75m_{bk}+0.25q_{bk}.
\]

The current independent capture uses equal timestep weights `ω_t=1/T`. Percentile ranks prevent timestep score scale from dominating.

### 10.3 Consensus eligibility

With `p_screen=0.20`, channel eligibility is

\[
e_{bk}=\mathbf{1}\left[k\in\bigcap_c Bottom_{p_{screen}}(m^{(c)}_b)\right]
\mathbf{1}\left[\frac{1}{T}\sum_t\mathbf{1}(PctRank_k(d_{bkt})\le p_{screen})\ge0.90\right]
\mathbf{1}\left[r_{bk}\le p_{screen}\right].
\]

This requires:

1. bottom-20% joint damage in every independent capture;
2. bottom-20% at at least 90% of primary timesteps;
3. bottom-20% robust rank.

The prune priority is

\[
S_{bk}=m_{bk}+\infty(1-e_{bk}).
\]

Ineligible channels cannot be selected. Eligible channels are ordered by primary mean Fisher.

### 10.4 Block reliability and budget

For matched held-out states `s`:

\[
R_b=\frac{1}{N}\sum_s\mathbf{1}\left[KL_{b,s}(Fisher\text{-}low)<KL_{b,s}(Magnitude\text{-}low)\right].
\]

Initial pilot budget:

\[
p_b=p_{max}\mathbf{1}(R_b\ge0.8),\qquad p_{max}=0.05.
\]

These are conservative starting values, not optimized constants.

- Block 17 passes the reliability gate.
- Block 7 fails and receives zero budget.
- Untested blocks receive zero budget.
- Blocks 5–9 remain protected because they are temporally unstable and block 7 fails causal low-rank validation.
- Magnitude remains a control, not a fallback policy.

### 10.5 Structural application

After quality validation, physically remove the selected indices from:

- `ff_proj.weight[selected_rows, :]`;
- `up_proj.weight[selected_rows, :]`;
- `ff_out.weight[:, selected_columns]`.

The three matrices must retain one shared reduced intermediate width. Dense zeros alone do not reduce checkpoint size, VRAM, latency, or throughput.

Attention is excluded until input-side `attn_out` damage is reconstructed and complete head interventions are validated.

## 11. Consensus 5% mask construction

The next experiment code recomputed consensus on the **joint coupled damage**, rather than intersecting three independently generated projection masks.

Three captures were extracted one at a time to compact artifacts so large pickles never coexist in memory:

- independent 1024 context: 32 timesteps;
- independent 2048 context: 32 timesteps;
- primary independent 2048/256-step: 64 saved timesteps.

Saved aggregate versus reconstructed joint raw-sum agreement:

- independent 1024 Spearman approximately 1.000000;
- independent 2048 Spearman approximately 1.000000;
- primary Spearman 0.999411 and cosine 0.999599.

For block 17:

- channels: 12,288;
- 20% screening count: 2,458;
- unanimous bottom-20% across captures: 2,116;
- persistent bottom-20% at least 90% timesteps: 1,169;
- robust bottom-20%: 2,458;
- satisfying all conditions: 1,144, or 9.310%;
- selected by lowest primary mean damage: 614, or 4.997%;
- no backfilling was needed;
- overlap with mean-Fisher 5% mask: 555/614, or 90.39%;
- overlap with robust-low: 585/614;
- overlap with magnitude-low: 50/614;
- consensus predicted damage fraction: 0.015690;
- mean-Fisher predicted damage fraction: 0.015515.

### Consensus causal result across three C4 texts

| Candidate | Mean NLL delta | Mean KL | Mean JS | Mean max-logit delta | Flip-rate sum |
|---|---:|---:|---:|---:|---:|
| Consensus Fisher | +0.011513 | 0.000812979 | 0.000204814 | 0.364483 | 0.09375 |
| Mean Fisher | +0.018507 | 0.000840946 | 0.000211656 | 0.400877 | 0.09375 |
| Magnitude | +0.005576 | 0.001351893 | 0.000337022 | 0.668839 | 0.09375 |
| Random | +0.027778 | 0.003804919 | 0.000966676 | 0.787500 | 0.12500 |

Relative to mean Fisher, consensus reduces mean NLL delta by 37.79%, KL by 3.33%, JS by 3.23%, and maximum-logit shift by 9.08%; top-1 flip totals are equal. Consensus has lower NLL than mean Fisher on all three texts and lower KL/JS on two of three. On the third text, consensus KL is 0.001465 versus 0.001220 for mean Fisher.

Relative to magnitude, consensus lowers aggregate KL by 39.86%, JS by 39.23%, and maximum-logit shift by 45.51%, but magnitude has the lower mean signed NLL delta. Magnitude also has slightly lower KL on the third text. Consensus therefore modestly improves mean Fisher on average and substantially improves distribution preservation over magnitude/random, but it still does not pass a complete quality gate.

All three dense replay differences are exactly zero. Artifacts are under `findings/results/mlp_causal_micro/consensus_block17/aggregate/`.

## 12. Current supported pruning policy

1. Prune complete coupled MLP channels only.
2. Protect high-Fisher structures everywhere.
3. Never use one global raw threshold across blocks or projections.
4. Use independent-calibration joint mean Fisher for ordering.
5. Use cross-capture unanimity, timestep persistence, and robust rank as hard eligibility vetoes.
6. Give a block a budget only after held-out causal reliability passes.
7. Start with at most 5% in a validated block.
8. Keep block 7 and currently blocks 5–9 unpruned.
9. Keep attention unpruned until head semantics and interventions are complete.
10. Require aggregate NLL, KL/JS, token flips, generation, and physical compression measurements before promotion.

## 13. Claims not established

The work has not established that:

- 5% block-17 pruning is quality-safe;
- the modest aggregate consensus improvement generalizes beyond block 17 or the three current texts;
- blocks 15–19 all behave like block 17;
- a multi-block or whole-model mask is safe;
- dynamic timestep masks improve quality or runtime;
- dense tensors containing zeros provide hardware acceleration;
- trajectory-derived scores are valid for final pruning;
- attention heads can be safely removed;
- the current method improves generation quality.

## 14. Immediate next experiments

1. Test another temporally stable block before generalizing block 17.
2. Increase held-out C4 texts and corruption seeds to estimate NLL uncertainty.
3. Recompute and test consensus independently in every candidate block; do not transfer block-17 indices or reliability.
4. If consensus continues to pass, test a small multi-block mask while blocks 5–9 remain protected.
5. Add masked-diffusion generation evaluation before permanent pruning.
6. Only then physically slice coupled tensors and measure checkpoint size, VRAM, latency, and throughput.

## 15. Reproducible artifacts

### Reports

- `findings/ALL_FINDINGS_AND_PROPOSED_METHOD.md`
- `findings/EXPERIMENT_LOG.md`
- `findings/WEIGHT_FUNCTION_AND_PRUNING.md`
- `findings/README.md`

### Scripts

- `findings/scripts/analyze_weight_scores.py`
- `findings/scripts/run_mlp_causal_micro.py`
- `findings/scripts/analyze_causal_micro.py`
- `findings/scripts/prepare_consensus_mlp_plan.py`

### Inputs

- `findings/inputs/c4_validation_manifest.json`
- `findings/inputs/c4_validation_stream_0.txt`
- `findings/inputs/c4_validation_stream_1.txt`
- `findings/inputs/c4_validation_stream_2.txt`

### Consensus artifacts

- `findings/results/mlp_causal_micro/consensus_block17/independent_1024.pt`
- `findings/results/mlp_causal_micro/consensus_block17/independent_2048.pt`
- `findings/results/mlp_causal_micro/consensus_block17/independent_2048_256steps.pt`
- `findings/results/mlp_causal_micro/consensus_block17/diagnostics.json`
- `findings/results/mlp_causal_micro/consensus_block17/block17_consensus_s5_plan.json`
- `findings/results/mlp_causal_micro/consensus_block17/c4_val0/`
- `findings/results/mlp_causal_micro/consensus_block17/c4_val1/`
- `findings/results/mlp_causal_micro/consensus_block17/c4_val2/`
- `findings/results/mlp_causal_micro/consensus_block17/aggregate/`

## 16. Verification status

Before the consensus extension, the complete repository test suite had 56 passing tests and the mock pruning pipeline passed all methods. The consensus extension currently has 37 focused tests passing and all new scripts compile. Full-suite verification will be rerun after the remaining consensus experiments and final aggregation.
