# Pruning-LLMs Project

## Environment
- **Conda env:** `fi-bench` (Python 3.12.12, PyTorch 2.9.1+cu128)
- **Activate:** `source activate fi-bench`
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM)
- **RAM:** 15GB total, ~8GB available

## Running tests
```bash
source activate fi-bench
cd /home/vanshnawander/ANLP/Pruning-LLMs
python -m pytest tests/ -q
```

## Smoke test (tiny mock model, no GPU needed)
```bash
source activate fi-bench
python scripts/test_pipeline_smoke.py
```

## Running pruning experiments
```bash
source activate fi-bench
python run.py --model GSAI-ML/LLaDA-1.5 --method sink_aware \
  --load_8bit --cal_samples 8 --cal_seq_len 256 \
  --sparsity 0.5 --no_generate --no_save
```

## Available pruning methods (registered in core/registry.py)
- `wanda` — Wanda (|W| * sqrt(act_norm))
- `sparsegpt` — SparseGPT (Hessian-based reconstruction)
- `sink_aware` — Sink-Aware Wanda (diffusion-aware activation weighting)
- `sink_aware_sgpt` — Sink-Aware SparseGPT (sink-weighted Hessian)
- `eigen_damage` — EigenDamage/OBD (KFAC Fisher, KFE-based structured pruning)

## Key files
- `run.py` — Main CLI entry point
- `core/pipeline.py` — PruningPipeline orchestrator
- `core/base_pruner.py` — BasePruner abstract class
- `core/registry.py` — Method registry
- `methods/` — Pruning method implementations
- `collectors/` — Activation/Hessian/gradient collectors
- `strategies/` — Sparsity strategies (unstructured, structured, semi-structured)
- `metrics/` — Efficiency and sparsity metrics
- `data/` — Calibration data loaders + evaluation
- `model/` — LLaDA model code (copied from VILA reference)
- `references/` — Reference implementations (Sink-Aware-Pruning, EigenDamage-Pytorch, wanda, sparsegpt, kfac-pytorch)

## Method-specific kwargs (passed via --method_kwargs key=value)
- **sink_aware/sink_aware_sgpt:** diffusion_steps=50, sample_interval=5, mask_id=126336, sink_std=2.0, sink_alpha=5.0
- **sparsegpt:** percdamp=0.01, blocksize=128
- **eigen_damage:** fisher_type=true, eps=1e-10, normalize=true, prune_ratio_limit=0.75

## Memory constraints
LLaDA-1.5 is 8B params (~16GB bf16). With 6GB VRAM:
- Use `--load_8bit` for 8-bit quantization with CPU offload
- Use small calibration sets (`--cal_samples 8 --cal_seq_len 256`)
- Use `--no_generate` to skip generation latency measurement
- Use `--no_save` to skip saving the pruned model (saves disk/memory)
