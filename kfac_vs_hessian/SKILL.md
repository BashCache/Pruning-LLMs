---
name: "kfac-hessian-study"
description: "Use to write the design document or code the experiments testing whether KFAC approximates the Hessian better than other methods for pruning."
---

# KFAC vs. Hessian approximation study

## Question
Does KFAC approximate the layer-block Hessian better than competing methods at comparable calibration time and memory, and does that improve pruning?

Hypothesis: KFAC is closer to the Hessian than diagonal methods (OBD, Diagonal Fisher) and WoodFisher. This is to be tested, not assumed. EKFAC is a refinement of KFAC, reported as a reference and not counted as a competitor.

GGN is out of scope. KFAC approximates the Fisher, so its error against the Hessian mixes the Fisher-Hessian gap with the Kronecker factorization error. State this as a limitation; do not claim to separate them.

## Modes
- **Document**: write the experimental design using the outline at the end. Leave result cells empty.
- **Code**: implement and run the experiments in priority order.

## Confirm before starting
Ask for anything missing: model and checkpoint, datasets, downstream tasks, layers in scope, hardware and time budget, sparsity levels.
Working assumption: a diffusion language model. If it is not diffusion, drop the timestep experiments.

## Experiment and metrics outline
| # | Experiment | Procedure | Methods | Metrics | Question answered |
|---|---|---|---|---|---|
| 1 | Curvature fidelity | Compare each approximation with the exact block Hessian | OBD, Diagonal Fisher, WoodFisher, KFAC, SparseGPT (ablation), EKFAC (reference) | HVP error, scale-invariant error, cosine similarity, quadratic form error, inverse residual | Which is closest to the Hessian? |
| 2 | Importance estimation | Predicted vs. measured loss change after zeroing weight sets | Experiment 1 methods, plus OBS on small blocks | Spearman, Kendall, top-k and bottom-k overlap | Are weights ranked correctly? |
| 3 | Pruning performance | Several sparsity levels, no recovery | All curvature/pruning methods, including EigenDamage, OBA | Perplexity, downstream accuracy, AUC over sparsity | Does better curvature give better pruning? |
| 4 | Timestep analysis | Repeat 1 and 2 per timestep bin | Experiment 1 methods | Per-bin fidelity, rank correlation, loss degradation | Does curvature change across timesteps? |
| 5 | Timestep ablation | Global vs. per-timestep vs. timestep-weighted | KFAC variants | Metrics of 1 and 3 | Is timestep-aware KFAC worth it? |
| 6 | Computational cost | Identical hardware | All | Calibration time, peak memory, inference latency | What does accuracy cost? |
| 7 | Recovery | Same recovery budget for every pruned model | Experiment 3 methods | Performance before and after | Do differences survive recovery? |

With limited compute, run 1-3 first on a few representative layers.

## Methods
| Method | Definition |
|---|---|
| Exact block Hessian | Reference. Explicit for blocks up to about 5,000 parameters, Hessian-vector products (HVP) above |
| OBD | Diagonal of the Hessian (exact if small, else Hutchinson with reported error) |
| Diagonal Fisher | Mean of squared per-sequence gradients, labels sampled from the model |
| OBS | Damped inverse of the exact block Hessian, small blocks only |
| WoodFisher | Iterative rank-one inverse of the block empirical Fisher |
| KFAC | G kron A, with A from layer inputs and G from output gradients, labels sampled from the model |
| EKFAC (reference) | KFAC eigenbasis; eigenvalues are second moments of per-sequence gradients projected onto it |
| SparseGPT | Hessian of layer reconstruction error, 2 E[a a^T]; equals KFAC structure with G = I |
| EigenDamage | Structured pruning in the KFAC eigenbasis |
| OBA | Hessian-vector-product pruning. Read the paper or official code first; do not implement from memory |

## Fairness rules
- Same checkpoint, layers, calibration data, sample count, noise seeds, masks and timesteps for all methods.
- Calibration and evaluation data are disjoint.
- Damping: lambda = alpha * mean(|diag|), alpha in {1e-4, 1e-3, 1e-2, 1e-1, 1}. The exact Hessian can be indefinite, so for estimators built on it (OBS) the grid is shifted: lambda = -lambda_min + alpha * mean(|diag|), where lambda_min is that of the matrix actually inverted (OBS's own calibration Hessian, never the validation Hessian). H + lambda I then has smallest eigenvalue alpha * mean(|diag|) for every alpha, so the sweep does not collapse to one near-singular value. PSD approximations (KFAC, EKFAC, WoodFisher, Diagonal Fisher, SparseGPT) use the plain grid. Log the shift whenever it is applied.
- Choose alpha on the validation split by validation loss after pruning one block at the default sparsity, using the method's own saliency at that lambda and, where the experiment applies OBS compensation, after that same compensation. Do not choose it by inverse residual: that quantity shrinks as lambda grows and always selects the largest damping. If the sweep is flat (saliency ignores lambda: OBD, Diagonal Fisher), use curvature.default_alpha and log flat_sweep. Never choose on test.
- Batch weighting (every Fisher-type estimator; curvature/base.py): the reference Hessian and the evaluation loss average batches uniformly, each batch's loss being the mean over its M_b masked tokens. Every estimator targets the same mixture: KFAC uses A_b = mean x x', G_b = M_b * sum_s g_s g_s' (g = gradient of the batch-mean loss), then averages batches uniformly; per-sequence estimators (Diagonal Fisher, EKFAC, WoodFisher) weight sequence n by M_n^2 / M_b and average batches uniformly. Without this, KFAC scaled with the mask ratio (about r * H) and Diagonal Fisher with 1/M, so each method was silently fitted to a different timestep mixture and Exp 5's weights w_t became w_t * r_t. token_convention accepts only "per_token" and rejects anything else.
- Report scale-invariant metrics so a scaling constant cannot decide the ranking.
- At least 3 seeds. Report mean and a bootstrap 95% interval.
- Weight compensation: OBS-style compensation (pruning/base.py, obs_compensate_block; experiments/common.py, apply_pruning) is applied to the curvature-saliency methods (OBS, OBD, Diagonal Fisher, WoodFisher, KFAC, EKFAC, SparseGPT), identically in Experiments 3, 5, 6 and 7. OBA is reported uncompensated. Compare across these two groups with that difference in mind. Compensation needs the method's dense block matrix, so it runs only on blocks up to explicit_max_params; larger blocks are pruned by mask only (never skipped, never approximated), and every result lists compensated_blocks and uncompensated_blocks. At LLaDA scale every in-scope block is larger, so all curvature methods there are mask-only; OBS alone is skipped because it needs the explicit Hessian.
- Timestep-mixture inverse diagonals are Hutchinson estimates (inv_diag_probes, default 256). Measured on the tiny model: 64 probes gave about 14% max relative error and 0.94 correlation with the exact diagonal; 256 gave about 6% and 0.98.
- CPU peak memory is not reported (tracemalloc misses PyTorch allocations). Memory numbers come from CUDA runs only.

## Experiment details

### 1. Curvature fidelity
On each block, with v drawn from (a) random Gaussian vectors and (b) real pruning perturbations (negated pruned weights, zero elsewhere):
- HVP error: ||Hv - H~v|| / ||Hv||
- Scale-invariant error: min over one scalar c, shared by all probes of a block, of ||Hv - c H~v|| / ||Hv||, plus cosine(Hv, H~v). The shared c matters: a per-probe c makes a quadratic error zero by construction.
- Quadratic form error: |v'Hv - v'H~v| / |v'Hv|. Scale-invariant version: |v'Hv - c v'H~v| / |v'Hv| with the same shared c. Report absolute error too when the denominator is near zero.
- c is constrained to c >= 0: an approximation that points the wrong way must not score like a correct one. The fitted c is reported.
- Noise floor: the exact Hessian on the calibration split, scored against the evaluation-split reference with the same metrics. No approximation fitted on calibration data can be expected to beat it.
- Raw errors are reported as diagnostics only. Decisions use the scale-invariant errors, because methods differ in overall scale (mean vs per-sequence reduction, token counts).
- Inverse residual: x = (H~ + lambda I)^-1 v, then ||(H + lambda I)x - v|| / ||v||, with the same lambda for H and H~

Repeat against calibration sample count (scale-invariant errors, raw HVP error as a diagnostic).

### 2. Importance estimation
Reference: measured loss change after zeroing a set of weights, using fixed evaluation data and noise.
- Test sets of several sizes and shapes: random sets, rows, columns. Single-weight changes are usually too small to measure and only test the diagonal.
- Score: 0.5 * d' H~ d for d = -w on the set. Report separately with the first-order term added as g'd + c * 0.5 d' H~ d, where c >= 0 is one scalar per method and block fitted to the VALIDATION exact Hessian on the same test directions. Without c, the true-scale gradient term is added to an arbitrarily scaled H~ (SparseGPT's 2E[aa'] is not on the loss scale). The unscaled sum is a labelled diagnostic.
- Random sets: several sets per size; report rank metrics within each size as well as pooled (pooled correlations are dominated by the between-size ordering).
- OBS-style single-weight score: w_i^2 / (2 [(H~ + lambda I)^-1]_ii).
- Metrics: Spearman, Kendall, top-k and bottom-k overlap.

### 3. Pruning performance
Perplexity (or the model's likelihood bound, clearly labelled), downstream accuracy, AUC over sparsity. Report structured and unstructured methods in separate tables. AUC uses achieved sparsity or compression on the x-axis (EigenDamage's rank granularity can differ from the nominal level; its budget k(d_in + d_out) is rounded down so it never exceeds the target).
- Structured KFAC scores a row u by the exact 0.5 * G_uu * w_u' A w_u (column: 0.5 * A_vv * W[:,v]' G W[:,v]) at every block size; no diagonal fallback.
- Downstream accuracy for diffusion models is Monte-Carlo ELBO multiple choice: LLaDA through evaluation/eval_diffusion.py, shifted-logit models (Dream; model.shift_logits) through evaluation/eval_dream.py, which applies Dream's one-position logit shift and BOS/EOS convention. The scorer used is recorded.

### 4. Timestep analysis
Fidelity and loss degradation per timestep bin, each against the exact Hessian of that bin, on Gaussian and pruning probes. Bins partition 1..T without shared edges; timesteps are interior points of each bin (t=1, where most sequences get one forced mask, is not used). The summary aggregates the scale-invariant errors; raw errors are labelled diagnostics.

### 5. Timestep ablation
- Global KFAC: one G and A over all timesteps
- Per-timestep KFAC: one G_t and A_t per bin
- Timestep-weighted KFAC: sum of w_t (G_t kron A_t)

Fix the weighting rule before looking at test results.

All variants see the same data: per-bin calibration batches (each calibration sequence re-noised at that bin's timesteps), with the global KFAC fitted on their union. Validation and evaluation sequences are split evenly across bins and noised at that bin's timesteps, so the reference weights bins uniformly. Pruning uses the same compensation rule as Experiment 3.

### 6. Computational cost
Calibration time, peak memory, inference latency, on identical hardware. The timed pipeline is Experiment 3's (fit, validation damping sweep, masks, compensation), with a per-stage breakdown.

### 7. Recovery
Performance before and after, with the same recovery budget for every method. Pruning is identical to Experiment 3 (same compensation), for the unstructured methods and the structured ones (row KFAC, OBA, plus EigenDamage). Recovery fine-tunes only the pruned blocks (all other parameters frozen, so no gradients are allocated for the rest of the model); it is masked full-weight fine-tuning on the calibration batches, not LoRA.

## Coding rules
- Layout: `configs/`, `curvature/` (one module per method, common interface: `fit`, `mvp`, `inv_mvp`, `diag`), `pruning/`, `experiments/` (one script per experiment), `tests/`, `results/`.
- Disable dropout. Use an attention implementation that supports double backward.
- Required tests before any real run, on a tiny model in float64: HVP matches an explicit Hessian; each mvp and inv_mvp matches its dense matrix; KFAC matches the exact Fisher for a single linear layer with one input vector; vec ordering in the Kronecker product is correct.
- Smoke test end to end, then report the estimated cost before launching the full run.
- Save config, seed and code version with every result. Never fill in, estimate or invent a result; mark failed or skipped runs as such.

## Decision rule
Fix before running. Proposed: KFAC counts as better only if it has lower scale-invariant HVP error and scale-invariant quadratic form error than OBD, Diagonal Fisher and WoodFisher on most blocks, with non-overlapping intervals, at no more than comparable cost. Evaluate on Gaussian and pruning probes separately. If it does not, say so. EKFAC results are shown beside KFAC, including where EKFAC is better. Report pruning results separately, including where they disagree with fidelity.

## Document outline
1. Question, hypotheses and decision rule
2. Methods and their assumptions
3. Setup: model, data, layers, hardware
4. Experiment and metrics outline, then experiments 1-7 with empty result tables
5. Fairness controls
6. Limitations, including the Fisher-Hessian gap and block-diagonal scope
7. Compute budget and timeline