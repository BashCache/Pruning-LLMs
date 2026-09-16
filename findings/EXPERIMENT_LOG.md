# Experiment log

## 2026-09-16 — Initial audit

### Goal

Turn the existing descriptive timestep analysis into controlled pruning experiments while preserving every finding and limitation.

### Measured environment

- Local checkpoint: `models/LLaDA-8B-Instruct`
- Checkpoint size in index: 16,031,162,368 bytes
- Architecture: 32 blocks, hidden size 4096, MLP size 12288, 32 attention heads
- Primary score capture: 224 block/projection units and 64 saved timestep points (`t=15..960`)
- GPU: NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB
- System RAM: 15 GiB, approximately 9.8 GiB available at audit time
- Free filesystem space: approximately 51 GiB

### Audit findings

1. **Measured:** The primary score names match the local checkpoint names (`model.transformer.blocks.<n>.<projection>`).
2. **Measured:** Real weights can be read one tensor at a time from six safetensor shards, so weight/score analysis does not require loading the full model.
3. **Measured:** The existing evaluator computes shifted next-token cross-entropy. That objective is autoregressive and is not a valid primary LLaDA pruning metric.
4. **Measured:** The existing generated MLP masks use normalized mean plus standard deviation with `risk_lambda=1.0`; they do not implement the documented rank-quantile robust score.
5. **Measured:** The downloaded capture-generation code is not present in this repository. Timestep weighting and gradient normalization therefore remain unaudited from source.
6. **Decision:** Use fixed corrupted states and masked-token metrics for causal micro-experiments. Do not overwrite checkpoint tensors.

### Score-axis and artifact audit

The saved raw score vectors were compared with both channel-collapse formulas in the K-FAC backup at all 51 overlapping keys from `t=15` through `t=765`, across all 32 blocks.

- `attn_out` versus output score `0.5 * diag_G * diag_WAW`: mean Spearman **0.999988**.
- `attn_out` versus input score `0.5 * diag_A * diag_WtGW`: mean Spearman **0.001299**.
- `ff_out` versus its input score: mean Spearman **0.999998**.
- Q/K/V/`ff_proj`/`up_proj` versus their output scores: mean Spearman **0.999996–0.999998**.

**Measured correction:** The score pickle stores output-channel scores for `attn_out`, Q, K, V, `ff_proj`, and `up_proj`; only `ff_out` is input-channel scored. Previous notes that treated the saved `attn_out` vector as input-side are incorrect.

**Pruning implication:** The saved score vector can rank `attn_out` residual-output rows, but it cannot be combined directly with Q/K/V to remove attention heads. Coordinated head scoring requires the K-FAC backup’s input-side `attn_out` factors.

**Artifact finding:** The K-FAC backup and score pickle are from the same computation over their overlapping keys, but the backup stops at `t=768` while the score pickle continues to `t=960`. Why the backup is truncated or differently indexed remains unresolved.

## 2026-09-16 — Preliminary timestep-resolution checks

### Primary-score grid convergence

Aggregate scores from evenly spaced subsets were compared with the full 64-point aggregate.

| Saved points used | Mean rank correlation with 64-point aggregate | Shared bottom-20% mask |
|---:|---:|---:|
| 8 | 0.98062 | 0.9039 |
| 16 | 0.99103 | 0.9378 |
| 32 | 0.99682 | 0.9647 |

**Derived finding:** Denser timestep capture has diminishing numerical returns after 16–32 well-spaced points within this calibration run. This does not test new prompts, seeds, or score validity.

### Static versus multiple masks

The fraction of each timestep-local prune set recovered by contiguous masks was measured on the 64-point primary capture.

| Masks | 20% sparsity | 30% sparsity | 50% sparsity |
|---:|---:|---:|---:|
| 1 | 0.8141 | 0.8470 | 0.8962 |
| 2 | 0.8503 | 0.8779 | 0.9177 |
| 4 | 0.8806 | 0.9034 | 0.9354 |
| 8 | 0.8951 | 0.9155 | 0.9436 |
| 16 | 0.9101 | 0.9277 | 0.9518 |

**Derived finding:** Four masks are a practical descriptive elbow. The 4-to-8-mask gain is only 0.8–1.5 percentage points. Dynamic masks remain unpromoted because agreement is not quality or speed.

### Full 256-point activation check

| Metric | Original 64-point result | All 256 points |
|---|---:|---:|
| Adjacent activation rank | 0.99824 | 0.99857 |
| Endpoint activation rank | 0.80633 | 0.80633 |
| Persistent-low activation, at least 90% | 0.77798 | 0.77865 |
| Always-low activation | 0.65401 | 0.63866 |
| Activation-versus-input-damage rank | 0.83772 | 0.80154 |
| Bottom-20% activation/damage Jaccard | 0.58886 | 0.56339 |

**Measured finding:** Activation identity is genuinely stable across dense timestep sampling, but activation alone is a weaker proxy for Fisher damage than the 64-point subset suggested.

## 2026-09-16 — Coupled-MLP causal pilot: resource chronology and block-17 result

### Resource and failure chronology

- **Measured failure:** the initial automatic 8-bit load attempt (`AutoModel.from_pretrained` with `load_in_8bit`, `device_map="auto"`, CPU offload) caused desktop/app termination during model construction. It never reached a forward and the offload folder stayed empty. Observed system used memory rose from ~6.7 to ~10 GiB and swap increased. Quantization/device-map construction is the likely mechanism, not proven fact.
- **Measured:** the score-plan precompute loaded the monolithic 447,314,604-byte pickle and peaked at 1,502,368 kB (~1.43 GiB) RSS; it was therefore split into a separate `--prepare-only` process. The compact plan is `results/mlp_causal_micro/block17_plan.json` (10,463 bytes; 64 timesteps, 12,288 channels, group size 64).
- **Measured:** the unsafe loader was replaced by checkpoint-native BF16 streaming: meta model construction; 290 parameters read directly from the existing six safetensor shards through Accelerate `dispatch_model` with an explicit offload index; only `model.transformer.ln_f.weight` is resident; all blocks/embedding/output map to disk. No duplicate checkpoint files; offload dir 4 KiB.
- **Measured compatibility failures (three), each before any complete forward:** (1) `ModuleNotFoundError: model` — fixed by repo-root path insertion; (2) missing `config.use_cache` attribute — fixed by explicit `use_cache=False`; (3) safetensors rejecting `torch.device('cuda:0')` — fixed by integer device index 0.
- **Measured loader-only check:** 7.0 s, 1,036.4 MB max RSS.
- **Measured all-candidate run:** model load 6.92 s / 1,036.7 MB high-water RSS; each forward 21.20–22.42 s; peak GPU allocated 2,977.141 MB; process max RSS 2,015.348 MB; dense replay max abs delta 0 (exact reversibility).

### Block-17 causal pilot

Reversible hook ablation of 64 coupled MLP channels per candidate on one fixed 64-token state, 50% masked (32 positions). Metrics at masked positions only; dense forward reused; dense replay after hook removal matched dense exactly.

| Candidate | Predicted damage frac | NLL delta | KL | JS | Top-1 flip | Top-k Jaccard | Max logit delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| fisher_low | .001247516 | -.001187801 | 3.800566e-05 | 9.367306e-06 | 0 | 1.0 | .110549629 |
| fisher_mid | .004035162 | .019088984 | .001478305 | .000369081 | .0625 | 1.0 | .481501102 |
| fisher_high | .070103069 | .006007433 | .003098990 | .000761571 | 0 | .9375 | 1.117616892 |
| robust_low | .001273758 | -.001375675 | 4.388818e-05 | 1.082258e-05 | 0 | 1.0 | .109967649 |
| magnitude_low | .015330352 | -.004110336 | .000467835 | .000116390 | 0 | .979166667 | .357766509 |
| random | .005882909 | .004065037 | 7.777790e-05 | 1.950782e-05 | 0 | 1.0 | .157647610 |

**Derived interpretation:**

- Predicted damage vs KL Spearman 0.828571 (p=0.041563); vs JS 0.828571; vs max abs logit delta 0.771429; vs signed NLL delta only 0.142857; vs absolute NLL delta 0.657143 (p=0.156175).
- Within Fisher low/mid/high, KL, JS, and max-logit ordering are perfectly monotone (Spearman 1.0); signed NLL is not.
- magnitude_low vs fisher_low: 12.2887x predicted damage, 12.3096x KL, 12.4251x JS, while removing less squared-weight energy — first causal evidence that Fisher adds information beyond magnitude on this state.
- fisher_low vs robust_low overlap 49/64 with similar shifts (robust KL only 1.1548x fisher-low): no basis yet to prefer robust.
- Signed NLL does not support ranking (noisy, can improve after ablation); KL/JS/max-logit-delta do support ranking on this state.

**Limitation:** n=6 interventions, one block, one text, one corruption seed, one mask ratio, 0.52% of block MLP channels. Infrastructure validated; pilot evidence only — not a pruning method or full-model sparsity safety result.

### Artifacts

- Plan: `findings/results/mlp_causal_micro/block17_plan.json`
- All-candidate run: `findings/results/mlp_causal_micro/block17_all/` (summary.json, interventions.csv, candidates.json)
- Smoke run: `findings/results/mlp_causal_micro/block17_smoke/`
- Script: `findings/scripts/run_mlp_causal_micro.py`; tests `tests/test_mlp_causal_micro.py` (31 passed)

## 2026-09-16 — Cross-state causal runs: blocks 17 and 7

### Design

Three fixed 64-token corrupted states (seed2234/r0.25, seed1234/r0.50, seed3234/r0.75); core candidates fisher_low, fisher_high, magnitude_low, random; 64 coupled MLP channels (0.52% of block MLP) per intervention. Blocks 17 and 7 run with the same states and count. All six runs had dense replay max abs delta exactly 0. Streaming stayed bounded: ~21–24 s per forward, ~2.98 GiB peak allocated GPU, ~2.0 GiB process high-water (established run values).

Correlations below are descriptive: the cross-state summary warns that repeated candidate scores make rows non-independent and naive p-values invalid; none are reported.

### Block 17 aggregate (12 interventions)

- Spearman predicted damage vs KL 0.842075; JS 0.842075; max abs logit 0.777300; signed NLL 0.064775; absolute NLL 0.626159.

| Candidate | Mean KL |
|---|---:|
| fisher_low | 3.843031e-05 |
| fisher_high | 0.002127658 |
| magnitude_low | 0.000301189 |
| random | 0.000418344 |

- magnitude_low/fisher_low KL ratio by state: 6.739959, 12.309624, 5.439203 — Fisher-low beats magnitude-low on KL in all 3 states.
- fisher_high has the largest KL in all 3 states.

### Block 7 aggregate (12 interventions)

- Spearman predicted damage vs KL 0.475017; JS 0.475017; max abs logit 0.453425; signed NLL -0.302283; absolute NLL 0.259100.

| Candidate | Mean KL |
|---|---:|
| fisher_low | 0.000104716 |
| fisher_high | 0.007550279 |
| magnitude_low | 0.0000700642 |
| random | 0.0000802354 |

- magnitude_low/fisher_low KL ratio by state: 1.886614, 0.088730, 1.640084 — inconsistent fine-grained ordering: magnitude worse in 2 states but 11.27x less disruptive at r0.50; its mean KL is lower.
- fisher_high has the largest KL in all 3 states; top-1 flips at r0.50 (0.0625) and r0.75 (0.041667). fisher_low flipped at r0.50 (0.03125). Other block-7 core interventions had zero flips.

### Overall (24 interventions)

Predicted vs KL 0.693537; JS 0.693537; max abs logit 0.690910; signed NLL -0.144487; absolute NLL 0.433461. Correlation partly driven by Fisher-high groups.

### Interpretation

High Fisher reliably flags critical groups everywhere tested — best current use is a protection signal. In stable block 17, Fisher-low preserves distributions better than magnitude-low in all three states (Fisher-first supported there). In unstable block 7, Fisher-low does not consistently beat magnitude/random — a counterexample to a single global policy, arguing for protecting blocks 5–9 or smaller budgets there. Signed single-state NLL remains unsuitable as sole gate. Provisional policy: per-block decisions, Fisher-low in stable regions, protect high-Fisher channels everywhere, conservative/no pruning in unstable blocks pending aligned held-out C4 tests. Next gate: same groups on real held-out C4 texts with matched corrupted states, then more blocks/ratios; only a reproducible low-Fisher advantage justifies a ~5–10% coupled MLP pilot mask.

### Artifacts

- `findings/results/mlp_causal_micro/cross_state/cross_state_summary.json`
- `findings/results/mlp_causal_micro/cross_state/combined_interventions.csv`
- Analysis: `findings/scripts/analyze_causal_micro.py`

## 2026-09-16 — Held-out C4 aligned-state runs: blocks 17 and 7

### Provenance and resources

- Texts: `allenai/c4`, config `en`, split `validation`, streaming rows 0,1,2; first 2000 chars after stripping (row 0 shorter). Stored under `findings/inputs/`; manifest `findings/inputs/c4_validation_manifest.json` records SHA-256 provenance.
- All runs: seq_len 64, mask ratio 0.5, corruption seed 4242, 32 masked positions, candidates fisher_low/fisher_high/magnitude_low/random, 64 coupled MLP channels, blocks 7 and 17.
- Runs: `c4_val0_seed4242_r50`, `c4_val1_seed4242_r50`, `c4_val2_seed4242_r50`. All dense replay deltas exactly 0. Max observed process RSS among these summaries 2209.852 MB; peak allocated GPU 2977.141 MB.
- Harness now records input source/hash/chars; tests 33 passed.
- Correlations descriptive only; repeated candidate scores make rows non-independent; no p-values.

### Block 17 on C4 (12 interventions, 3 texts)

Spearman predicted vs KL 0.820484; JS 0.820484; max abs logit 0.842075; signed NLL 0.410242; absolute NLL 0.669342.

| Candidate | Mean KL | Flip-rate sum |
|---|---:|---:|
| fisher_low | 4.600162e-05 | 0 |
| fisher_high | 0.001967285 | 0.09375 |
| magnitude_low | 0.000233782 | 0.03125 |
| random | 0.000348151 | 0.03125 |

- magnitude/fisher-low KL ratios (val0,val1,val2): 7.738450, 5.572270, 2.186842 — Fisher-low better in all 3 texts.
- fisher_high largest KL in all 3.

### Block 7 on C4 (12 interventions, 3 texts)

Spearman predicted vs KL 0.561384; JS 0.561384; max abs logit 0.345467; signed NLL -0.539792; absolute NLL 0.518200.

| Candidate | Mean KL | Flip-rate sum |
|---|---:|---:|
| fisher_low | 5.496736e-05 | 0 |
| fisher_high | 0.001938626 | 0.125 |
| magnitude_low | 4.303076e-05 | 0 |
| random | 8.719125e-05 | 0 |

- magnitude/fisher-low KL ratios (val0,val1,val2): 0.563073, 0.746129, 1.343456 — magnitude-low lower KL on 2/3 texts and lower mean KL.
- fisher_high largest KL in all 3.

### Overall C4 (24 interventions, 6 block-text combinations)

Predicted vs KL 0.735570; JS 0.735570; max abs logit 0.659386; signed NLL -0.112962; absolute NLL 0.559558.

### Conclusions

1. Block-17 Fisher-low now beats magnitude-low in all 6 tested block-17 states (3 neutral + 3 C4): domain alignment strengthens, not weakens, the evidence.
2. Block-7 counterexample persists on real text (magnitude-low lower in 2/3 C4 texts + 1 neutral state); generic domain shift alone does not explain it — sample-level calibration mismatch remains possible.
3. High-Fisher is the largest-KL group in all 12 block-state/text combinations across both sets: high-Fisher protection is the strongest current result.
4. Block identity must not be aggregated away; no global mask/policy. Blocks 5–9 remain protected/conservative.
5. Next: scale block-17 coupled MLP pruning to ~5% (614 channels) on held-out C4 (mean-Fisher vs magnitude vs random); no full-model mask. If 5% Fisher remains safer, add stable blocks and a safe-core policy.

### Artifacts

- `findings/results/mlp_causal_micro/c4_cross_text/cross_state_summary.json`
- `findings/results/mlp_causal_micro/c4_cross_text/combined_interventions.csv`
- Inputs/manifest: `findings/inputs/`, `findings/inputs/c4_validation_manifest.json`

## 2026-09-16 — Block-17 5% coupled-MLP scale test on held-out C4

### Design

- Plan `findings/results/mlp_causal_micro/block17_plan_s5.json`: 614/12288 channels = 0.04996745 (4.997%) per candidate.
- Same three held-out C4 texts, mask ratio 0.5, corruption seed 4242, 32 masked positions.
- Candidates: fisher_low, magnitude_low, random.
- Predicted damage fractions: Fisher 0.015514783; magnitude 0.062364239; random 0.049536327.
- Plan overlaps: Fisher/robust 556/614; Fisher/magnitude 54/614; Fisher/random 33/614.
- Aggregates: `findings/results/mlp_causal_micro/block17_s5_c4/`.
- All three dense replay deltas exactly 0; same bounded streamer.
- Correlations descriptive only; no p-values (repeated candidate scores/non-independence warning stands).

### Results (mean over 3 C4 texts)

| Candidate | Mean KL | Mean JS | Mean max-logit delta | Mean signed NLL delta | Flip-rate sum |
|---|---:|---:|---:|---:|---:|
| fisher_low | 0.000840946 | 0.000211656 | 0.400877 | +0.018507 | 0.09375 |
| magnitude_low | 0.001351893 | 0.000337022 | 0.668839 | +0.005576 | 0.09375 |
| random | 0.003804919 | 0.000966676 | 0.787500 | +0.027778 | 0.125 |

- Magnitude/Fisher KL ratios by text: 2.4317, 1.7596, 1.1442 — Fisher lowest KL/JS in all 3, but the margin narrows.
- Descriptive predicted-vs KL/JS rho 0.632456; max-logit 0.685160; signed NLL -0.210819.

### Conclusion (partial pass)

- 5% Fisher passes the distributional comparison against magnitude/random on all 3 texts.
- It does not pass a complete quality gate: mean NLL worsens more than magnitude (+0.018507 vs +0.005576) and the flip total ties magnitude. 5% is not called safe; no permanent prune is promoted.
- Proposed policy formula ("reliability-gated consensus Fisher") is recorded in `WEIGHT_FUNCTION_AND_PRUNING.md`: coupled additive damage, percentile mean + 90th-risk, cross-capture/timestep eligibility, per-block causal gate R_b, initial pmax 5%, block-7/unstable blocks protected, attention excluded.
- Next gate: construct and causally test the actual consensus-eligible 5% block-17 mask (this run was mean-Fisher only); increase held-out C4 texts for aggregated NLL uncertainty; test at least one additional stable block. No full-model mask before these.
