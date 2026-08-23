import argparse
from config.base_config import (
    PruningConfig,
    CalibrationConfig,
    SparsityConfig,
    EvalConfig,
    EfficiencyConfig,
    SparsityType,
    SparsityScope,
)
from core.pipeline       import PruningPipeline
from core.registry       import registry
from utils.logging_utils import setup_logging

import methods


def parse_args():
    p = argparse.ArgumentParser(description="Unified LLM Pruning Pipeline")

    # Model
    p.add_argument("--model",      required=True, help="HuggingFace model name or local path")
    p.add_argument("--output_dir", default="./pruned_output")
    p.add_argument("--device",     default="cuda")
    p.add_argument("--dtype",      default="float16")

    # Method
    p.add_argument(
        "--method",
        default="wanda",
        choices=registry.available(),
        help="Pruning method to use",
    )

    # Sparsity
    p.add_argument("--sparsity",      type=float, default=0.5)
    p.add_argument(
        "--sparsity_type",
        default="unstructured",
        choices=["unstructured", "structured", "semi_structured"],
    )
    p.add_argument(
        "--sparsity_scope",
        default="global",
        choices=["global", "local", "layerwise_custom"],
    )
    p.add_argument("--n", type=int, default=2, help="N for N:M sparsity")
    p.add_argument("--m", type=int, default=4, help="M for N:M sparsity")

    # Calibration
    p.add_argument("--cal_dataset",  default="c4")
    p.add_argument("--cal_samples",  type=int, default=128)
    p.add_argument("--cal_seq_len",  type=int, default=2048)

    # Eval
    p.add_argument(
        "--eval_datasets",
        nargs="+",
        default=["wikitext2", "c4"],
    )
    p.add_argument(
        "--eval_tasks",
        nargs="*",
        default=["piqa", "hellaswag"],
    )
    p.add_argument("--eval_seq_len", type=int, default=2048, help="Sequence length for perplexity evaluation")
    p.add_argument("--eval_samples", type=int, default=10, help="Max number of eval samples for perplexity")

    # Efficiency measurement
    p.add_argument("--eff_seq_len",     type=int, default=512,  help="Sequence length for efficiency measurement")
    p.add_argument("--eff_batch_size",  type=int, default=1,    help="Batch size for efficiency measurement")
    p.add_argument("--eff_warmup",      type=int, default=5,    help="Warmup forward passes before timing")
    p.add_argument("--eff_repeats",     type=int, default=10,   help="Timed repeats for latency measurement")
    p.add_argument("--eff_generate_tokens", type=int, default=32, help="New tokens to generate for generate-mode latency")
    p.add_argument("--no_generate",     action="store_true", help="Skip generate-mode latency measurement")
    p.add_argument("--no_prefill",      action="store_true", help="Skip prefill-mode latency measurement")

    # Misc
    p.add_argument("--seed",        type=int,  default=42)
    p.add_argument("--no_save",     action="store_true", help="Skip saving the dense pruned model")
    p.add_argument("--save_sparse", action="store_true", help="Also save COO sparse weights + binary masks under <output_dir>/sparse/")
    p.add_argument("--log_level",   default="INFO")
    p.add_argument("--log_file",    default=None)

    # Method kwargs (pass-through to pruner)
    p.add_argument("--method_kwargs", nargs="*", default=[], help="key=value pairs for method-specific config")
    p.add_argument("--load_8bit", action="store_true", help="Load model in 8-bit (for low VRAM)")

    return p.parse_args()


def _parse_method_kwargs(pairs):
    kwargs = {}
    for pair in pairs:
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        v = v.strip()
        if v.lower() in ("true", "false"):
            kwargs[k.strip()] = v.lower() == "true"
        else:
            try:
                kwargs[k.strip()] = int(v)
            except ValueError:
                try:
                    kwargs[k.strip()] = float(v)
                except ValueError:
                    kwargs[k.strip()] = v
    return kwargs


def build_config(args) -> PruningConfig:
    method_kwargs = _parse_method_kwargs(args.method_kwargs)
    if args.load_8bit:
        method_kwargs["load_8bit"] = True

    return PruningConfig(
        method             = args.method,
        model_name_or_path = args.model,
        device             = args.device,
        dtype              = args.dtype,
        seed               = args.seed,
        output_dir         = args.output_dir,
        save_model         = not args.no_save,
        save_sparse        = args.save_sparse,
        method_kwargs      = method_kwargs,

        calibration = CalibrationConfig(
            dataset     = args.cal_dataset,
            num_samples = args.cal_samples,
            seq_len     = args.cal_seq_len,
            seed        = args.seed,
        ),

        sparsity = SparsityConfig(
            sparsity_type   = SparsityType(args.sparsity_type),
            scope           = SparsityScope(args.sparsity_scope),
            target_sparsity = args.sparsity,
            n               = args.n,
            m               = args.m,
        ),

        eval = EvalConfig(
            datasets   = args.eval_datasets,
            tasks      = args.eval_tasks,
            seq_len    = args.eval_seq_len,
            batch_size = args.eval_samples,
        ),

        efficiency = EfficiencyConfig(
            seq_len             = args.eff_seq_len,
            batch_size          = args.eff_batch_size,
            warmup              = args.eff_warmup,
            repeats             = args.eff_repeats,
            generate_new_tokens = args.eff_generate_tokens,
            measure_generate    = not args.no_generate,
            measure_prefill     = not args.no_prefill,
        ),
    )


def main():
    args   = parse_args()
    setup_logging(level=args.log_level, log_file=args.log_file)

    config = build_config(args)

    pipeline = PruningPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()