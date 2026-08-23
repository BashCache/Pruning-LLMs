# Pruning Summary

## Measurement Context

| Field | Value |
|-------|-------|
| model | ./models/iLLaDA-8B-Instruct |
| method | wanda |
| gpu_name | NVIDIA GeForce RTX 4050 Laptop GPU |
| torch_version | 2.9.1+cu128 |
| cuda_version | 12.8 |
| dtype | bfloat16 |
| device | cuda |
| seed | 42 |
| efficiency_config | seq_len=64, batch_size=1, warmup=1, repeats=2, generate_new_tokens=32, measure_generate=False, measure_prefill=False |
| sparsity_config | sparsity_type=unstructured, scope=global, target_sparsity=0.5, n=2, m=4 |

## Quality Metrics

| Metric | Baseline | Pruned | Delta |
|--------|----------|--------|-------|
| perplexity_wikitext2 | 1288.4534 | 1731.2029 | +442.7495 |

## Efficiency Metrics

| Metric | Baseline | Pruned | Delta |
|--------|----------|--------|-------|
| total_params | 1071661056 | 1071661056 | 0 |
| nonzero_params | 1071661056 | 534080495 | -537580561 |
| pruned_params | 0 | 537580561 | 537580561 |
| param_reduction_pct | 0.0000 | 50.1633 | +50.1633 |
| model_size_mb | 2044.0312 | 2044.0312 | +0.0000 |
| effective_size_mb | 2044.0312 | 1018.6777 | -1025.3535 |
| peak_vram_mb | 2052.1567 | 2052.1567 | +0.0000 |
| kv_cache_mb | 8.0000 | 8.0000 | +0.0000 |
| prefill_latency_ms | 0.0000 | 0.0000 | +0.0000 |
| prefill_latency_p50 | 0.0000 | 0.0000 | +0.0000 |
| prefill_latency_p95 | 0.0000 | 0.0000 | +0.0000 |
| prefill_latency_p99 | 0.0000 | 0.0000 | +0.0000 |
| generate_latency_ms | 0.0000 | 0.0000 | +0.0000 |
| generate_latency_p50 | 0.0000 | 0.0000 | +0.0000 |
| generate_latency_p95 | 0.0000 | 0.0000 | +0.0000 |
| generate_latency_p99 | 0.0000 | 0.0000 | +0.0000 |
| prefill_tokens_per_sec | 0.0000 | 0.0000 | +0.0000 |
| generate_tokens_per_sec | 0.0000 | 0.0000 | +0.0000 |
| dense_prefill_flops | 976836624384 | 976836624384 | 0 |
| effective_prefill_flops | 976836624384 | 486823128417 | -490013495967 |
| tflops_dense | 0.0000 | 0.0000 | +0.0000 |
| tflops_effective | 0.0000 | 0.0000 | +0.0000 |
| global_sparsity | 0.0000 | 0.5016 | +0.5016 |
| batch_size | 1 | 1 | 0 |
| seq_len | 64 | 64 | 0 |
| generate_new_tokens | 0 | 0 | 0 |

## Sparsity Metrics (Pruned)

| Metric | Value |
|--------|-------|
| model.embed_tokens.weight | 0.5020 |
| model.layers.0.self_attn.q_proj.weight | 0.5006 |
| model.layers.0.self_attn.k_proj.weight | 0.5007 |
| model.layers.0.self_attn.v_proj.weight | 0.5019 |
| model.layers.0.self_attn.o_proj.weight | 0.5015 |
| model.layers.0.mlp.gate_proj.weight | 0.5013 |
| model.layers.0.mlp.up_proj.weight | 0.5016 |
| model.layers.0.mlp.down_proj.weight | 0.5025 |
| model.layers.0.input_layernorm.weight | 0.0000 |
| model.layers.0.post_attention_layernorm.weight | 0.0000 |
| model.layers.1.self_attn.q_proj.weight | 0.5013 |
| model.layers.1.self_attn.k_proj.weight | 0.5006 |
| model.layers.1.self_attn.v_proj.weight | 0.5014 |
| model.layers.1.self_attn.o_proj.weight | 0.5005 |
| model.layers.1.mlp.gate_proj.weight | 0.5006 |
| model.layers.1.mlp.up_proj.weight | 0.5010 |
| model.layers.1.mlp.down_proj.weight | 0.5002 |
| model.layers.1.input_layernorm.weight | 0.0000 |
| model.layers.1.post_attention_layernorm.weight | 0.0000 |
| global | 50.1633% |
| target_sparsity | 0.5000 |
| achieved_vs_target_delta | 0.0016 |
| sparsity_attn | 0.5009 |
| sparsity_mlp | 0.5012 |
| sparsity_other | 0.5020 |
| n_pruned_layers | 15 |
| n_total_prunable_layers | 290 |
| compression_ratio | 2.0066 |
