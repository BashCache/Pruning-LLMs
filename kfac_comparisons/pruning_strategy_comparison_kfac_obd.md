# Structural Pruning Strategy Comparison

## 30% Sparsity

| Strategy | PPL Wiki2 | PPL C4 | PPL Sum | Winogrande | ARC-Easy | ARC-Challenge | PIQA | BoolQ | OpenBookQA |
|----------|-----------|--------|---------|------------|----------|---------------|------|-------|------------|
| K-FAC OBD sum | 102.36 | 69.80 | **172.16** | 0.5691 | 0.5311 | 0.3157 | 0.6366 | 0.6532 | 0.1840 |
| K-FAC OBD mean | 102.06 | 65.94 | **168.01** | 0.5691 | 0.5311 | 0.3157 | 0.6366 | 0.6532 | 0.1840 |
| K-FAC OBD log_decay (a0→1) | 103.23 | 66.62 | **169.85** | 0.5659 | 0.5391 | 0.3174 | 0.6338 | 0.6636 | 0.1920 |
| K-FAC OBD log_decay (a1→0) | **95.77** | **61.77** | **157.54** ✅ | **0.5793** | 0.5231 | 0.2867 | 0.6289 | **0.7018** | 0.1840 |
| K-FAC OBD log_decay_reversed | 103.15 | 65.91 | **169.06** | 0.5651 | 0.5379 | 0.3080 | 0.6328 | 0.7021 | 0.1860 |
| K-FAC OBD sqrt_decay | 102.08 | 66.46 | **168.54** | 0.5643 | 0.5383 | 0.3012 | 0.6322 | 0.6746 | 0.1920 |
| K-FAC OBD linear_ramp | 102.19 | 64.37 | **166.56** | 0.5643 | 0.5130 | 0.2918 | 0.6295 | 0.6969 | **0.2140** |
| K-FAC OBD inv_linear | 100.44 | 66.75 | **167.19** | 0.5841 | 0.5526 | 0.3148 | 0.6344 | 0.7055 | 0.2040 |
| K-FAC OBD mean_plus_1.0std | 98.62 | 65.00 | **163.62** | 0.5793 | **0.5636** | 0.3089 | **0.6485** | 0.6685 | 0.2000 |
| **Sink Aware** | — | — | — | **0.6740** | **0.7175** | **0.3820** | **0.6955** | — | — |

> **Note:** `log_decay (a1→0)` achieves the lowest combined perplexity at 30% sparsity. `Sink Aware` dominates all accuracy metrics by a large margin (no perplexity reported).

---

## 50% Sparsity

> ⚠️ Perplexity was not reported for 50% runs. Accuracy only.

| Strategy | Winogrande | ARC-Easy | ARC-Challenge | PIQA | BoolQ | OpenBookQA |
|----------|------------|----------|---------------|------|-------|------------|
| K-FAC OBD 1st log_decay | 0.5288 | 0.2715 | 0.2125 | 0.5201 | 0.3795 | 0.1580 |
| K-FAC OBD mean | 0.5217 | 0.2778 | 0.2065 | 0.5201 | 0.3795 | 0.1460 |
| K-FAC OBD sum | 0.5185 | 0.2761 | 0.2090 | 0.5223 | 0.3783 | 0.1360 |
| K-FAC OBD 2nd log_decay | 0.5178 | 0.2664 | 0.1980 | 0.5152 | 0.3789 | 0.1440 |
| K-FAC OBD log_decay_reversed | 0.5193 | 0.2664 | 0.2005 | 0.5239 | 0.3786 | 0.1480 |
| K-FAC OBD sqrt_decay | 0.5138 | 0.2698 | 0.2082 | 0.5250 | 0.3786 | 0.1440 |
| K-FAC OBD linear_ramp | 0.5075 | 0.2609 | 0.1980 | 0.5256 | 0.3786 | 0.1480 |
| K-FAC OBD inv_linear | 0.5225 | 0.2702 | 0.2159 | 0.5180 | 0.3786 | 0.1400 |
| K-FAC OBD inv_quadratic | 0.5178 | 0.2782 | 0.2031 | 0.5229 | 0.3807 | 0.1400 |
| K-FAC OBD exp_decay | 0.5209 | 0.2673 | 0.2142 | 0.5218 | 0.3786 | 0.1500 |
| K-FAC OBD cosine_decay | 0.5280 | 0.2715 | 0.2031 | 0.5245 | 0.3783 | 0.1520 |
| K-FAC OBD gaussian_bandpass | 0.5501 | 0.2765 | 0.2082 | 0.5277 | 0.3783 | 0.1480 |
| K-FAC OBD triangular_window | 0.5233 | 0.2778 | 0.2056 | 0.5234 | 0.3783 | 0.1520 |
| K-FAC OBD mask_entropy | 0.5154 | 0.2706 | 0.1954 | 0.5256 | 0.3786 | 0.1440 |
| K-FAC OBD snr_weighted | 0.5091 | 0.2879 | 0.2031 | 0.5180 | 0.3823 | 0.1680 |
| K-FAC OBD max_pooling | 0.5170 | 0.2744 | 0.2125 | 0.5267 | 0.3798 | 0.1580 |
| **Sink Aware** | **0.5724** | **0.5279** | **0.2362** | **0.6037** | — | — |

> **Note:** At 50% sparsity K-FAC OBD strategies collapse to near-random accuracy. `Sink Aware` dominates all reported accuracy metrics by a wide margin. Among K-FAC OBD schedules, `gaussian_bandpass` leads on Winogrande; `snr_weighted` leads on ARC-Easy, BoolQ, and OpenBookQA.

---

## Cross-Sparsity Summary (Best Strategies)

| Metric | Best @ 30% | Score | Best @ 50% | Score |
|--------|-----------|-------|-----------|-------|
| PPL Wiki2 ↓ | K-FAC OBD log_decay (a1→0) | 95.77 | — | — |
| PPL C4 ↓ | K-FAC OBD log_decay (a1→0) | 61.77 | — | — |
| PPL Sum ↓ | K-FAC OBD log_decay (a1→0) | 157.54 | — | — |
| Winogrande ↑ | Sink Aware | 0.6740 | Sink Aware | **0.5724** |
| ARC-Easy ↑ | Sink Aware | 0.7175 | Sink Aware | **0.5279** |
| ARC-Challenge ↑ | Sink Aware | 0.3820 | Sink Aware | **0.2362** |
| PIQA ↑ | Sink Aware | 0.6955 | Sink Aware | **0.6037** |
| BoolQ ↑ | K-FAC OBD inv_linear | 0.7055 | K-FAC OBD snr_weighted | 0.3823 |
| OpenBookQA ↑ | K-FAC OBD linear_ramp | 0.2140 | K-FAC OBD snr_weighted | 0.1680 |

> **Key Takeaway:** Sink-aware pruning dominates accuracy benchmarks at **both** 30% and 50% sparsity, with especially large gaps at 50% (e.g., ARC-Easy: 0.5279 vs best K-FAC OBD 0.2879). Among K-FAC OBD weight-schedule strategies, `log_decay (a1→0)` (higher budget on earlier layers, protecting later ones) gives the best perplexity at 30%, suggesting later transformer layers are more sensitive to pruning.

---

## Strategy Formulae

All strategies aggregate per-layer, per-timestep K-FAC OBD saliency scores `s_i(t)` (one scalar per neuron `i`, per diffusion timestep `t`) into a single final score used for pruning decisions. `T_max = max(timesteps)`.

### Baseline Aggregations

- **sum** — Unweighted sum across all timesteps:
  `score_i = Σ_t  s_i(t)`

- **mean** — Uniform average across all timesteps:
  `score_i = (1/T) · Σ_t  s_i(t)`

---

### Log-Decay Variants
The per-timestep weight is:

```
α(t) = α_min + ((α_max − α_min) / ln(T)) · ln(T − t + 1)

score_i = Σ_t  α(t) · s_i(t)
```

where `T = total_timesteps` (e.g. 1000). Key boundary values:
- At `t = 1` (cleanest timestep): `ln(T − 1 + 1) = ln(T)` → `α(1) = α_max`
- At `t = T` (noisiest timestep): `ln(T − T + 1) = ln(1) = 0` → `α(T) = α_min`

So the weight always **decays logarithmically from `α_max` at clean timesteps to `α_min` at noisy timesteps**, and swapping `α_min`/`α_max` reverses the emphasis:

- **log_decay (a0→1)** — `α_min=0.0, α_max=1.0`:
  - `α(t=1) = 1.0`,  `α(t=T) = 0.0`
  - → **Emphasises clean** (low-noise) timesteps; weights decay to zero at the noisy end.

- **log_decay (a1→0)** — `α_min=1.0, α_max=0.0`:
  - `α(t=1) = 0.0`,  `α(t=T) = 1.0`
  - → **Emphasises noisy** timesteps; weights grow from zero at the clean end.

- **log_decay_reversed** — Custom weight `w(t) = ln(t + 1)`, directly heavier at larger (noisier) `t`:
  `score_i = Σ_t  ln(t + 1) · s_i(t)`


---

### Decay / Ramp Schedules (Custom Weighted Sum)

All compute `score_i = Σ_t  w(t) · s_i(t)` with the following weight functions:

- **sqrt_decay** — Heavier at small (clean) `t`:
  `w(t) = sqrt(T_max - t + 1)`

- **linear_ramp** — Recency bias; heavier at noisy `t`:
  `w(t) = t / T_max`

- **inv_linear** — Anti-recency; heavier at clean `t`:
  `w(t) = 1 - t / T_max`

- **inv_quadratic** — Sharper clean-step focus:
  `w(t) = (1 - t / T_max)²`

- **exp_decay** — Exponential clean-emphasis:
  `w(t) = exp(-2 · t / T_max)`

- **cosine_decay** — Smooth cosine curve, peaks at `t = 0`:
  `w(t) = 0.5 · (1 + cos(π · t / T_max))`

---

### Windowed / Bandpass Schedules

- **gaussian_bandpass** — Gaussian centred at mid-diffusion (`0.5·T_max`), `σ = 0.2·T_max`; focuses saliency on the middle of the denoising trajectory:
  `w(t) = exp(-0.5 · ((t - 0.5·T_max) / (0.2·T_max))²)`

- **triangular_window** — Linear tent function peaking at `t = 0.5·T_max`:
  `w(t) = max(0,  1 - 2 · |t/T_max - 0.5|)`

---

### Information-Theoretic / SNR Schedules

- **mask_entropy** — Binary entropy of the mask ratio `p = t/T_max`; peaks at `t = 0.5·T_max` where diffusion mask uncertainty is maximal:
  `w(t) = -p·log₂(p) - (1-p)·log₂(1-p),   p = t / T_max`

- **snr_weighted** — Discrete signal-to-noise ratio; higher weight for cleaner timesteps:
  `w(t) = (T_max - t) / (t + 10)`

---

### Non-Linear Pooling

- **max_pooling** — Takes the peak saliency across all timesteps per neuron; no temporal weighting:
  `score_i = max_t  s_i(t)`

---

### Mean ± λ·Std (Variance-Aware)

For each neuron `i`, computes a (optionally weighted) mean `μ` and standard deviation `σ` across timesteps, then combines them. An optional `weight_tag` (e.g. `inv_linear`) can be applied to `μ` and `σ` before combination; otherwise uniform weights are used.

- **mean_plus_1.0std** — Rewards neurons with high peak saliency:
  `score_i = μ(s_i) + 1.0 · σ(s_i)`

  Followed by min-shift: `score_i ← score_i - min(score_i)` to ensure non-negativity.

---

> **Notation:** `t` = diffusion timestep (0 = fully clean data, T_max = fully noisy). All final scores are min-shifted to `[0, ∞)` before pruning decisions are made.
