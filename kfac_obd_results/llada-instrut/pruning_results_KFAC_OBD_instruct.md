# Structural Pruning Strategy Benchmark Results

This document presents experimental evaluation results for structural pruning of diffusion language models across different sparsity levels, granularities (channel-level vs. head-level), and layer-wise sparsity allocation schedules.

---

## 1. Global Sparsity at Channel Level (20%, 30%, 50%)

Evaluation of temporal aggregation strategies under channel-level pruning across target sparsity levels:

- **20% Sparsity**: *(actual sparsity: ~21.42%)*
- **30% Equal Sparsity at All Layers**: *(actual sparsity: ~30.73%)*
- **30% Global Sparsity**: *(actual sparsity: ~28.61% – 29.81%)*
- **50% Sparsity**: *(actual sparsity: ~49.34%)*

### 20% Global Sparsity (Channel Level)

| Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | BoolQ | OpenBookQA | Average (6 tasks) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `max_pooling` | **69.57%** | **41.72%** | **68.55%** | **64.56%** | 83.03% | **25.40%** | **58.81%** |
| `snr_weighted` | 68.77% | 41.55% | 68.50% | 64.25% | 84.04% | 24.20% | 58.55% |
| `mean_plus_1p0std` | 68.18% | 40.10% | 68.12% | 63.46% | **85.17%** | 23.20% | 58.04% |
| `inv_linear` | 67.17% | 39.76% | 67.95% | 64.33% | 84.40% | 23.40% | 57.84% |
| `linear_ramp` | 65.36% | 37.46% | 66.65% | 62.90% | 83.24% | 22.40% | 56.34% |
| `log_decay_a1_0` | 65.07% | 37.46% | 66.38% | 62.90% | 81.35% | 21.80% | 55.83% |

### 30% Equal Sparsity at All Layers (Channel Level)

| Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | Average (4 tasks) |
|:---|---:|---:|---:|---:|---:|
| `LLaDA-8B-Instruct (Dense Unpruned)` | **78.45%** | **49.74%** | **71.27%** | 66.77% | **66.56%** |
| `Sink-Aware` *(Baseline)* | 71.75% | 38.20% | 69.55% | **67.40%** | 61.73% |
| `LLaDA-structure` *(Baseline)* | 69.07% | 37.80% | 68.34% | 66.30% | 60.38% |
| `snr_weighted` | **62.08%** | 34.81% | **66.00%** | 63.30% | **56.55%** |
| `max_pooling` | 61.78% | **35.49%** | **66.00%** | 62.75% | 56.51% |
| `mean_plus_1p0std` | 59.72% | 33.36% | 65.07% | 61.56% | 54.93% |
| `inv_linear` | 58.42% | 34.47% | 65.51% | 61.17% | 54.89% |
| `linear_ramp` | 55.09% | 32.42% | 64.09% | 60.14% | 52.94% |
| `log_decay_a1_0` | 55.09% | 31.23% | 64.31% | 60.30% | 52.73% |

### 30% Global Sparsity (Channel Level)

First 3 are with Sink-Aware, last 2 without sink aware.

| Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | Average (4 tasks) |
|:---|---:|---:|---:|---:|---:|
| `LLaDA-8B-Instruct (Dense Unpruned)` | **78.45%** | **49.74%** | **71.27%** | 66.77% | **66.56%** |
| `Sink-Aware` *(Baseline)* | 71.75% | 38.20% | 69.55% | **67.40%** | 61.73% |
| `LLaDA-structure` *(Baseline)* | 69.07% | 37.80% | 68.34% | 66.30% | 60.38% |
| `snr_weighted` | 64.10% | 36.43% | 67.41% | 62.04% | 57.49% |
| `max_pooling` | 61.62% | 36.52% | 66.65% | 63.54% | 57.08% |
| `snr_weighted (Fine-tuned / LoRA)` | **70.50%** | **42.15%** | **68.55%** | 63.54% | **61.19%** |
| `inv_linear + sink-aware` | 66.04% | 38.74% | 67.19% | 65.51% | **59.37%** |
| `max_pooling + sink-aware` | 66.67% | 39.42% | **68.12%** | 63.22% | 59.36% |
| `snr_weighted + sink-aware` | 67.72% | 40.36% | 67.52% | 61.17% | 59.19% |


### 50% Global Sparsity (Channel Level)

| Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | Average (4 tasks) |
|:---|---:|---:|---:|---:|---:|
| `LLaDA-8B-Instruct (Dense Unpruned)` | **78.45%** | **49.74%** | **71.27%** | **66.77%** | **66.56%** |
| `Sink-Aware` *(Baseline)* | 52.79% | 23.62% | 60.37% | 57.24% | 48.51% |
| `LLaDA-structure` *(Baseline)* | 48.53% | 20.39% | 58.98% | 55.72% | 45.91% |
| `mean_plus_1p0std` | 40.07% | **23.38%** | 60.23% | **53.99%** | **44.42%** |
| `snr_weighted` | **40.99%** | 23.12% | 60.01% | 53.43% | 44.39% |
| `max_pooling` | 40.95% | 21.33% | **60.39%** | 53.43% | 44.03% |
| `inv_linear` | 40.03% | 23.29% | 59.41% | 52.80% | 43.88% |
| `linear_ramp` | 36.62% | 22.27% | 58.49% | 53.35% | 42.68% |
| `log_decay_a1_0` | 36.41% | 20.82% | 57.18% | 51.78% | 41.55% |

> *Reference Baselines: **LLaDA-8B-Instruct (Dense Unpruned)** scores: ARC-Easy: **78.45%**, ARC-Challenge: **49.74%**, PIQA: **71.27%**, WinoGrande: **66.77%** (4-Task Average: **66.56%**). For comparison, **LLaDA-8B-Base (Dense)** unpruned scores: ARC-Easy: 74.20%, ARC-Challenge: 44.37%, PIQA: 79.42%, WinoGrande: 73.88% (4-Task Average: 67.97%).*

### Key Observations across Sparsity Levels
1. **Comparison with Sink-Aware Baseline**:
   - **At 30% Equal Sparsity**: The `Sink-Aware` baseline achieves **61.73%** 4-task average, outperforming `LLaDA-structure` (60.38%) and the best per-layer equal K-FAC OBD strategy (`snr_weighted`: 56.55%, `max_pooling`: 56.51%).
   - **At 30% Global Sparsity**: Combining Sink-Aware activation tracking with K-FAC OBD (`Sink-Aware + K-FAC OBD`) significantly boosts performance to **59.37%** (`inv_linear`), **59.36%** (`max_pooling`), and **59.19%** (`snr_weighted`), closing the gap to the pure Sink-Aware baseline to within ~2.36%. Noticeably, `snr_weighted` achieves **40.36% on ARC-Challenge**, outperforming the pure Sink-Aware baseline (38.20%) and LLaDA-structure (37.80%). Standard Global K-FAC OBD without Sink-Aware reaches 57.49% (`snr_weighted`).
   - **At 50% Sparsity**: The `Sink-Aware` baseline achieves **48.51%** 4-task average (ARC-E: 52.79%, ARC-C: 23.62%, PIQA: 60.37%, WinoG: 57.24%), outperforming `LLaDA-structure` (45.91%) and leading over the best K-FAC OBD strategies (`mean_plus_1p0std`: 44.42%, `snr_weighted`: 44.39%) by +4.09 percentage points.
2. **Strategy Robustness**: Among temporal aggregation schemes for K-FAC OBD, `max_pooling`, `inv_linear`, and `snr_weighted` consistently lead at 20% and 30% sparsity, while variance-aware `mean_plus_1p0std` and `snr_weighted` retain the most accuracy under aggressive 50% pruning.

---

## 2. 20% Sparsity: Structural Regimes & Layer Distribution Comparison

A comparative evaluation of 4 distinct pruning formulations at the 20% overall sparsity budget:
1. **Global Sparsity (Channel Level)**
2. **Global Sparsity (Head Level)**
3. **Layer-wise Sparsity Allocation**
4. **Layer-wise Sparsity Allocation (Aggressive Mid-Layers)**

---

### Layer-wise Sparsity Distributions (Early vs. Mid vs. Late Layers)

The 32 transformer blocks (Blocks 0 to 31) are partitioned into early, mid, and late tiers as follows:

#### Schedule A: Standard Layer-wise Distribution (`diff_layer_20`)
*Overall actual sparsity: 20.22%*

- **Early Layers (Blocks 0 – 14, 15 blocks)**: **10.0%** target *(actual: 10.01%)*
- **Middle Layers (Blocks 15 – 21, 7 blocks)**: **35.0%** target *(actual: 35.01%)*
- **Later Layers (Blocks 22 – 31, 10 blocks)**: **30.0%** target *(actual: 30.00%)*

#### Schedule B: Aggressive Middle-Layers Distribution (`diff_layer_agg_mid_20`)
*Overall actual sparsity: 20.66%*

- **Early Layers (Blocks 0 – 13, 14 blocks)**: **10.71% average**
  - Blocks 0 – 11 (12 blocks): **10.0%** target *(actual: 10.01%)*
  - Blocks 12 – 13 (2 blocks): **15.0%** target *(actual: 15.01%)*
- **Middle Layers (Blocks 14 – 21, 8 blocks)**: **40.0%** target *(actual: 40.01%)* — *more aggressive pruning in the core feature layers*
- **Later Layers (Blocks 22 – 31, 10 blocks)**: **24.0% average**
  - Blocks 22 – 28 (7 blocks): **25.0%** target *(actual: 25.00%)*
  - Blocks 29 – 30 (2 blocks): **20.0%** target *(actual: 20.01%)*
  - Block 31 (1 block): **25.0%** target *(actual: 25.00%)*

---

### Individual Benchmark Results at 20% Sparsity

#### 2.1 Global Sparsity: Channel Level
*Actual Sparsity: 21.42%*

| Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | BoolQ | OpenBookQA | Average (6 tasks) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `max_pooling` | **69.57%** | **41.72%** | **68.55%** | **64.56%** | 83.03% | **25.40%** | **58.81%** |
| `snr_weighted` | 68.77% | 41.55% | 68.50% | 64.25% | 84.04% | 24.20% | 58.55% |
| `mean_plus_1p0std` | 68.18% | 40.10% | 68.12% | 63.46% | **85.17%** | 23.20% | 58.04% |
| `inv_linear` | 67.17% | 39.76% | 67.95% | 64.33% | 84.40% | 23.40% | 57.84% |
| `linear_ramp` | 65.36% | 37.46% | 66.65% | 62.90% | 83.24% | 22.40% | 56.34% |
| `log_decay_a1_0` | 65.07% | 37.46% | 66.38% | 62.90% | 81.35% | 21.80% | 55.83% |

#### 2.2 Global Sparsity: Head Level
*Actual Sparsity: 21.34%*

| Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | BoolQ | OpenBookQA | Average (6 tasks) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `max_pooling` | **69.70%** | **42.32%** | **69.91%** | **63.93%** | **85.78%** | **24.80%** | **59.41%** |
| `snr_weighted` | 67.63% | 40.61% | 69.21% | 63.46% | 82.60% | 24.20% | 57.95% |
| `mean_plus_1p0std` | 67.30% | 39.76% | 69.70% | 62.59% | 84.50% | 23.40% | 57.87% |
| `log_decay_a1_0` | 68.22% | 38.91% | 68.99% | 61.17% | 81.16% | 23.60% | 57.01% |
| `inv_linear` | 67.13% | 39.08% | 69.37% | 61.96% | 81.77% | 22.40% | 56.95% |
| `linear_ramp` | 65.99% | 38.05% | 68.55% | 61.40% | 79.30% | 23.40% | 56.12% |

#### 2.3 Layer-wise Sparsity Allocation (`diff_layer_20`)
*Early: 10% | Mid: 35% | Later: 30% | Overall Actual: 20.22%*

| Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | BoolQ | OpenBookQA | Average (6 tasks) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `max_pooling` | **64.31%** | **37.46%** | 67.85% | 63.38% | 81.74% | 23.80% | **56.42%** |
| `snr_weighted` | 63.30% | 36.52% | **67.95%** | 63.54% | 80.76% | **24.60%** | 56.11% |
| `mean_plus_1p0std` | 61.62% | 36.60% | 67.03% | **63.69%** | **82.87%** | 23.80% | 55.94% |
| `inv_linear` | 61.11% | 36.26% | 66.81% | 62.83% | 82.39% | 23.00% | 55.40% |
| `linear_ramp` | 59.81% | 34.39% | 65.61% | 61.64% | 82.11% | 21.40% | 54.16% |
| `log_decay_a1_0` | 59.60% | 33.96% | 65.67% | 61.72% | 82.20% | 20.40% | 53.92% |

#### 2.4 Layer-wise Sparsity Allocation: Aggressive Mid-Layers (`diff_layer_agg_mid_20`)
*Early: ~10.7% | Mid: 40% | Later: 24% | Overall Actual: 20.66%*

| Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | Average (4 tasks) |
|:---|---:|---:|---:|---:|---:|
| `max_pooling` | **65.24%** | **38.99%** | **68.01%** | 61.56% | **58.45%** |
| `snr_weighted` | 65.07% | 37.80% | 67.79% | **61.56%** | 58.05% |
| `inv_linear` | 62.88% | 37.46% | 67.25% | 61.48% | 57.27% |
| `mean_plus_1p0std` | 63.13% | 37.80% | 67.08% | 60.85% | 57.22% |
| `linear_ramp` | 60.23% | 34.81% | 66.32% | 60.46% | 55.45% |
| `log_decay_a1_0` | 59.76% | 35.07% | 66.65% | 58.96% | 55.11% |

---

### Cross-Regime Comparison at 20% Sparsity (Common 4 Tasks)

Direct comparison across all four 20% setups on ARC-Easy, ARC-Challenge, PIQA, and Winogrande:

| Regime | Configuration / Allocation | Top Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | 4-Task Avg |
|:---|:---|:---|---:|---:|---:|---:|---:|
| **Head-Level Global** | Entire attention heads pruned globally | `max_pooling` | **69.70%** | **42.32%** | **69.91%** | 63.93% | **61.47%** |
| **Channel-Level Global** | Unstructured channel pruning globally | `max_pooling` | 69.57% | 41.72% | 68.55% | **64.56%** | 61.10% |
| **Aggressive Mid-Layers** | Early: ~10.7%, Mid: 40%, Late: 24% | `max_pooling` | 65.24% | 38.99% | 68.01% | 61.56% | 58.45% |
| **Standard Layer-wise** | Early: 10%, Mid: 35%, Late: 30% | `max_pooling` | 64.31% | 37.46% | 67.85% | 63.38% | 58.25% |

### Key Insights
1. **Head-Level vs. Channel-Level**: At 20% global sparsity, **Head-level pruning** achieves top scores (**61.47%** 4-task average, **59.41%** 6-task average with `max_pooling`), slightly edging out channel-level pruning (**61.10%** 4-task average) and demonstrating exceptional attention preservation (PIQA: 69.91%, BoolQ: 85.78%).
2. **Global vs. Non-Uniform Layer Sparsity**: Uniform global thresholding consistently yields higher task retention than rigid per-layer quotas (~61.1–61.5% vs. ~58.2–58.5%).
3. **Aggressive Mid-Layer Allocation**: Increasing pruning budget in middle layers (40%) while safeguarding earlier layers (10-15%) and late layers (20-25%) outperforms uniform higher pruning across all late layers (`diff_layer_20`), lifting ARC-Challenge from 37.46% to 38.99% and ARC-Easy from 64.31% to 65.24%.
