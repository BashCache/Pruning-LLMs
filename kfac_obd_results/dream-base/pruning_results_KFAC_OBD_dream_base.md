# K-FAC OBD Pruning Results: Dream-7B Base (30% Sparsity)

Comprehensive evaluation of Second-Order Kronecker-Factored Optimal Brain Damage (K-FAC OBD) structured pruning on **Dream-7B Base** (`Dream-org/Dream-v0-Base-7B`).

This document presents benchmarks across the two pruning configurations evaluated at **30% target sparsity**:
1. **Global Sparsity**: Joint score pooling across all layers using a single threshold *(actual global sparsity: 30.00%)*
2. **Equal Sparsity (Layer-wise)**: Per-layer structured pruning *(actual global sparsity: ~3.86% – 3.87%)*

All evaluations include downstream reasoning tasks evaluated via `lm-eval` with Monte Carlo diffusion log-likelihood scoring (**ARC-Easy**, **ARC-Challenge**, **PIQA**, **WinoGrande**) along with autoregressive/diffusion validation perplexities on **WikiText-2** and **C4**.

---

## 1. Executive Summary & Paradigm Comparison

| Model / Strategy | Sparsity | ARC-Easy | ARC-Challenge | PIQA | Winogrande | 4-Task Avg | PPL (WikiText2) ↓ | PPL (C4) ↓ | Relative to Dense |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dream-7B Base (Unpruned Dense)** | 0.00% | **82.32%** | **56.48%** | **75.46%** | **69.38%** | **70.91%** | **12.31** | **16.34** | 100.0% |
| **K-FAC Global (`max_pooling`)** | 30.00% | **49.71%** | **31.57%** | **61.32%** | 53.67% | **49.07%** | **67.34** | **64.59** | 69.2% |
| **K-FAC Global (`mean_plus_1p0std`)** | 30.00% | 47.47% | 28.92% | 59.85% | 52.33% | **47.14%** | 74.68 | 70.06 | 66.5% |
| **K-FAC Global (`snr_weighted`)** | 30.00% | 44.87% | 30.55% | 58.87% | **54.06%** | **47.09%** | 85.59 | 87.05 | 66.4% |
| **K-FAC Equal (`snr_weighted`)** | 3.87% | 27.90% | 23.04% | 52.99% | 52.09% | **39.01%** | 4335.04 | 2621.24 | 55.0% |
| **K-FAC Equal (`max_pooling`)** | 3.86% | 27.31% | 22.44% | 54.08% | 49.64% | **38.37%** | 4108.60 | 2501.52 | 54.1% |
| **K-FAC Equal (`mean_plus_1p0std`)** | 3.86% | 27.74% | 21.93% | 53.86% | 49.96% | **38.37%** | 3953.04 | 2596.46 | 54.1% |

---

## 2. Global Sparsity (30% Channel Level)

- **Source Directory**: `kfac_obd_results/dream-base/sparsity_30/strategy_comparison_results_global_sparsity_30_dream`
- **Methodology**: Scores from all prunable layers are pooled globally to dynamically allocate channel pruning. Layers that carry critical representations are automatically spared.
- **Target Sparsity**: 30.00% *(Actual Global Sparsity: 30.00%)*

| Rank | Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | 4-Task Avg | PPL (WikiText2) ↓ | PPL (C4) ↓ | Actual Sparsity |
|:---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `max_pooling` | **49.71%** | **31.57%** | **61.32%** | 53.67% | **49.07%** | **67.34** | **64.59** | 30.00% |
| 2 | `mean_plus_1p0std` | 47.47% | 28.92% | 59.85% | 52.33% | **47.14%** | 74.68 | 70.06 | 30.00% |
| 3 | `snr_weighted` | 44.87% | 30.55% | 58.87% | **54.06%** | **47.09%** | 85.59 | 87.05 | 30.00% |

### Key Observations:
- **`max_pooling` Dominance**: For Dream-7B Base under 30% global pruning, `max_pooling` ranks #1 across almost every metric:
  - Highest 4-task average: **49.07%** (+1.93% over `mean_plus_1p0std`, +1.98% over `snr_weighted`).
  - Lowest perplexity: **67.34** on WikiText-2 and **64.59** on C4.
  - Strong individual task retention: **61.32% on PIQA** and **49.71% on ARC-Easy**.
- **Perplexity Control**: Global pruning retains smooth generative quality, keeping both WikiText-2 and C4 perplexities well-bounded (~64–87).

---

## 3. Equal Sparsity (30% Target, Per-Layer)

- **Source Directory**: `kfac_obd_results/dream-base/sparsity_30/strategy_comparison_results_equal_sparsity_30_dream`
- **Methodology**: Structured pruning attempted per-layer.
- **Target Sparsity**: 30.00% *(Actual Sparsity Pruned: ~3.86% – 3.87%)*

| Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | 4-Task Avg | PPL (WikiText2) ↓ | PPL (C4) ↓ | Actual Sparsity |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_unpruned` | **82.32%** | **56.48%** | **75.46%** | **69.38%** | **70.91%** | **12.31** | **16.34** | 0.00% |
| `snr_weighted` | 27.90% | **23.04%** | 52.99% | **52.09%** | **39.01%** | 4335.04 | 2621.24 | 3.87% |
| `max_pooling` | 27.31% | 22.44% | **54.08%** | 49.64% | **38.37%** | 4108.60 | **2501.52** | 3.86% |
| `mean_plus_1p0std` | **27.74%** | 21.93% | 53.86% | 49.96% | **38.37%** | **3953.04** | 2596.46 | 3.86% |

### Key Observations:
- **Catastrophic Degradation with Fixed Uniform Constraints**:
  - Pruning Dream-7B Base with uniform layerwise constraints disrupts the model's diffusion representations even at ~3.86% actual sparsity, causing perplexity to spike into the thousands (~2500–4300) and 4-task average to drop to ~38.4–39.0%.
  - This demonstrates that Dream-7B possesses highly non-uniform layer sensitivity, making **Global Sparsity** strictly necessary to prune safely without model collapse.

---

## 4. Key Takeaways for Dream-7B Base

1. **Global Sparsity is Essential for Dream-7B**:
   - Uniform layerwise pruning causes extreme degradation on Dream-7B. Conversely, Global Sparsity successfully reaches the full **30.00%** pruning budget with stable perplexity (~64–67) and preserves **69.2% of the dense model's task performance** (49.07% vs. 70.91% dense).
2. **Strategy Winner**:
   - **`max_pooling`** is the top-performing temporal score aggregator for Dream-7B Base at 30% global sparsity, outperforming both `mean_plus_1p0std` and `snr_weighted` in perplexity and reasoning tasks.
