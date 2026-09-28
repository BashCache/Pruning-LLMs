# Proof-of-Concept (PoC): 30% Channel-Level Pruning & LoRA Fine-Tuning Results
## Model: LLaDA-8B-Instruct
 Benchmark Results

### 2.1 30% Global Sparsity (Channel Level)

*Evaluates global thresholding across all transformer blocks, contrasting standard K-FAC OBD, Sink-Aware enhanced variants, and the LoRA fine-tuned model.*

| Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | Average (4 tasks) | Status |
|:---|---:|---:|---:|---:|---:|:---|
| **`LLaDA-8B-Instruct (Dense Unpruned)`** | **78.45%** | **49.74%** | **71.27%** | 66.77% | **66.56%** | *Upper Bound (100% weights)* |
| **`snr_weighted (Fine-tuned / LoRA)`** | **70.50%** | **42.15%** | **68.55%** | 63.54% | **61.19%** | **Fine-Tuned (PoC Target)** |
| `Sink-Aware` *(Baseline)* | 71.75% | 38.20% | 69.55% | **67.40%** | 61.73% | *Published Baseline* |
| `LLaDA-structure` *(Baseline)* | 69.07% | 37.80% | 68.34% | 66.30% | 60.38% | *Published Baseline* |
| `inv_linear + sink-aware` | 66.04% | 38.74% | 67.19% | 65.51% | **59.37%** | *Zero-shot + Sink Aware* |
| `max_pooling + sink-aware` | 66.67% | 39.42% | **68.12%** | 63.22% | 59.36% | *Zero-shot + Sink Aware* |
| `snr_weighted + sink-aware` | 67.72% | 40.36% | 67.52% | 61.17% | 59.19% | *Zero-shot + Sink Aware* |
| `snr_weighted` | 64.10% | 36.43% | 67.41% | 62.04% | 57.49% | *Zero-shot (Standard K-FAC)* |
| `max_pooling` | 61.62% | 36.52% | 66.65% | 63.54% | 57.08% | *Zero-shot (Standard K-FAC)* |

---

### 2.2 30% Equal Sparsity at All Layers (Channel Level)

*Evaluates uniform per-layer channel removal across all transformer blocks without global allocation.*

| Strategy | ARC-Easy | ARC-Challenge | PIQA | Winogrande | Average (4 tasks) |
|:---|---:|---:|---:|---:|---:|
| **`LLaDA-8B-Instruct (Dense Unpruned)`** | **78.45%** | **49.74%** | **71.27%** | 66.77% | **66.56%** |
| `Sink-Aware` *(Baseline)* | 71.75% | 38.20% | 69.55% | **67.40%** | 61.73% |
| `LLaDA-structure` *(Baseline)* | 69.07% | 37.80% | 68.34% | 66.30% | 60.38% |
| **`snr_weighted`** | **62.08%** | 34.81% | **66.00%** | 63.30% | **56.55%** |
| `max_pooling` | 61.78% | **35.49%** | **66.00%** | 62.75% | 56.51% |
| `mean_plus_1p0std` | 59.72% | 33.36% | 65.07% | 61.56% | 54.93% |
| `inv_linear` | 58.42% | 34.47% | 65.51% | 61.17% | 54.89% |
| `linear_ramp` | 55.09% | 32.42% | 64.09% | 60.14% | 52.94% |
| `log_decay_a1_0` | 55.09% | 31.23% | 64.31% | 60.30% | 52.73% |

