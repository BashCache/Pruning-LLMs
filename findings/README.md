# Pruning findings

This directory is the canonical record for experiments started after the initial exploratory analysis.

## Evidence policy

Every conclusion is labeled as one of:

- **Measured**: directly supported by an artifact or experiment recorded here.
- **Derived**: calculated from measured outputs without a new model run.
- **Hypothesis**: plausible explanation that still needs an intervention.
- **Blocked**: cannot currently be tested, with the reason recorded.

Score correlation and mask overlap are not treated as model-quality evidence. A pruning policy is promoted only after a controlled dense-versus-ablated comparison on identical corrupted states.

## Current experiment order

1. ~~Relate real checkpoint weights to timestep-wise Fisher scores.~~ **Done** — corrected shard-wise results in `results/weight_score_summary.json` (see `WEIGHT_FUNCTION_AND_PRUNING.md`).
2. ~~Test timestep-density and mask-count convergence.~~ **Done** — see EXPERIMENT_LOG preliminary checks.
3. ~~Run reversible single-layer/channel ablations on fixed corrupted states.~~ **Done** — reversible hook ablation ran on a 6 GB GPU via checkpoint-native BF16 SSD streaming; dense replay delta 0.
4. ~~Compare magnitude, mean Fisher, robust Fisher, and control masks.~~ **Done (pilot scope)** — block-17 six-candidate pilot complete; KL/JS/max-logit-delta rank-consistent with predicted damage (Spearman up to 0.829), signed NLL is not. First causal evidence on one fixed state that Fisher adds information beyond magnitude.
5. ~~Repeat low/high/magnitude/random on multiple corruption seeds and ratios in block 17, then block 7.~~ **Done** — three states per block, 24 interventions total, all replays exact (delta 0). Block 17: low Fisher beats low magnitude on KL in all 3 states. Block 7 (timestep-unstable): ordering inconsistent — counterexample to a global one-policy mask. High Fisher flags critical groups in every state; best current use is protection. See EXPERIMENT_LOG cross-state section.
6. ~~Test the same groups on multiple real held-out C4 texts with matched corrupted states.~~ **Done** — 3 held-out C4 validation texts, 24 interventions, all replays delta 0. Block 17: Fisher-low beats magnitude-low in all 6 tested states total. Block 7 counterexample persists on real text; no global policy. High-Fisher is the largest-KL group in all 12 combinations — protection signal confirmed.
7. ~~Scale block-17 coupled MLP pruning to ~5% (614 channels) on held-out C4.~~ **Done — partial pass** — Fisher lowest KL/JS on all 3 texts (magnitude/Fisher KL ratios 2.43/1.76/1.14, margin narrowing), but mean NLL worsens more than magnitude and flip total ties magnitude. Not called safe; no permanent prune.
8. **Next gate:** construct and causally test the consensus-eligible 5% block-17 mask (the 5% run was mean-Fisher only; formula in `WEIGHT_FUNCTION_AND_PRUNING.md`), increase held-out C4 texts for aggregated NLL uncertainty, and test at least one additional stable block. No full-model mask before these.
9. Consider timestep-switched masks and hardware sparsity only after the static baseline passes.

## Files

- `EXPERIMENT_LOG.md`: chronological commands, configurations, results, and failures.
- `WEIGHT_FUNCTION_AND_PRUNING.md`: consolidated interpretation of how projection weights function and what pruning constraints follow.
- `results/`: machine-readable experiment outputs.
- `scripts/`: reproducible experiment scripts.

## Important safeguards

- The local model checkpoint is never overwritten.
- Causal micro-experiments use temporary masks or activation hooks and restore dense behavior after each intervention.
- LLaDA is not evaluated with next-token autoregressive perplexity as the primary quality metric.
- Conventional 2:4 sparsity always removes exactly 50% of weights inside each group of four; it is not a 20% or 30% method.
