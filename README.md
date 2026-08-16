# Pruning-LLMs

This repository contains a modular framework for pruning Auto-Regressive and Diffusion Language Models. It provides tools for collecting activations, applying various pruning methods (like WANDA), saving models in sparse or dense formats, and benchmarking inference performance.

---

## 🚀 Running the Main Pipeline

The main entry point for pruning a model is `run.py`.

### Basic Usage

To prune a model using WANDA to 50% unstructured sparsity:

```bash
python run.py \
    --model meta-llama/Llama-2-7b-hf \
    --method wanda \
    --sparsity_ratio 0.5 \
    --sparsity_type unstructured \
    --output_dir ./pruned_output
```

### 2:4 Semi-Structured Pruning

To prune a model using 2:4 semi-structured sparsity (N:M pattern) and save the sparse representations:

```bash
python run.py \
    --model meta-llama/Llama-2-7b-hf \
    --method wanda \
    --sparsity 0.5 \
    --sparsity_type semi_structured \
    --save_sparse \
    --output_dir ./wanda_pruned_semi
```

---

## ⚡ Running Benchmarks

The `benchmarks/` directory contains tools to evaluate the latency and throughput of your pruned models.

### End-to-End Inference Benchmark

To compare the dense pruned model against 2:4 semi-structured accelerated versions (CUTLASS and cuSPARSELt) and an optional unpruned base model:

```bash
python benchmarks/bench_inference.py \
    --model_dir ./wanda_pruned_semi \
    --base_model meta-llama/Llama-2-7b-hf \
    --dataset wikitext2 \
    --n_samples 100 \
    --seq_len 512 \
    --batch_size 16
```

### Layer-level Benchmark

To benchmark the raw execution time of individual Linear layers (Dense vs PyTorch Semi-Structured):

```bash
python benchmarks/bench_semi_structured.py \
    --batch_size 16 \
    --seq_len 512 \
    --hidden_size 4096
```

---

## 📁 Detailed Project Structure & Modules

### 1. Benchmarks (`benchmarks/`)
Contains scripts for benchmarking the inference performance of large language models, particularly focusing on the speedups achieved through pruning and sparsity.
*   **`bench_inference.py`**: An end-to-end inference benchmark. It measures latency and throughput (tokens/second) across different sparsity variants (dense, CUTLASS 2:4, cuSPARSELt 2:4).
*   **`bench_semi_structured.py`**: A layer-level microbenchmark evaluating the execution time of isolated PyTorch `Linear` layers.

### 2. Collectors (`collectors/`)
Modules responsible for collecting calibration statistics from models during forward or backward passes, essential for data-driven pruning methods like WANDA or SparseGPT or SliceGPT or LLMPruner.
*   **`activation_collector.py`**: Intercepts and accumulates input activations across a calibration dataset to compute activation norm or covariance matrices.
*   **`gradient_collector.py`**: Intercepts and accumulates gradients during a backward pass.

### 3. Config (`config/`)
Holds the configuration classes used throughout the pipeline to provide a structured, strongly-typed way to define and validate hyperparameters.
*   **`base_config.py`**: Defines `PruningConfig`, `EvalConfig`, `CalibrationConfig`, and `SparsityConfig`.

### 4. Core (`core/`)
The core orchestration components of the pruning framework.
*   **`pipeline.py`**: Implements `PruningPipeline`, the main execution flow orchestrating loading, pruning, evaluating, and exporting.
*   **`registry.py`**: A centralized decorator-based registry for discovering available pruning methods dynamically.
*   **`base_pruner.py`**: The abstract base class for all specific pruning methods.

### 5. Data (`data/`)
Handles dataset loading, tokenization, and formatting for both calibration and evaluation.
*   **`evaluation.py`**: Contains the `Evaluator` class for running perplexity benchmarks (e.g., WikiText2) to assess pruning degradation.

### 6. Export (`export/`)
Utilities for saving, serializing, and restoring models after pruning.
*   **`serializer.py`**: Handles writing pruned models to disk, supporting fully dense HuggingFace checkpoints and PyTorch sparse format (`.to_sparse()`) for optimized storage.

### 7. Methods (`methods/`)
Specific algorithmic implementations for pruning LLMs.
*   **`wanda.py`**: Implements WANDA (Pruning by Weights and activations). It calculates a pruning metric by multiplying weight magnitudes with their corresponding input activation norms.

### 8. Metrics (`metrics/`)
Mathematical and evaluative metrics to analyze pruning decisions or layer properties. These may include weight/activation distributions and layer-wise sensitivity scores.

### 9. Strategies (`strategies/`)
Logic for distributing and enforcing sparsity constraints across a model.
*   **Unstructured**: Zeros out the bottom X% of weights globally or per-layer.
*   **Semi-Structured (N:M)**: Enforces exactly N non-zero elements in every contiguous block of M elements (e.g., 2:4).
*   **Structured**: Prunes entire rows, columns, or attention heads.

### 10. Utils (`utils/`)
General-purpose helper functions and utilities used across the entire repository.
*   **`logging_utils.py`**: Standardized console and file logging setup.
*   **`model_utils.py`**: Helpers for interacting with HuggingFace models, freezing layers, or extracting architecture-specific attributes.
