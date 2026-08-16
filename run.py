import argparse
from config.base_config import (
    PruningConfig,
    CalibrationConfig,
    SparsityConfig,
    EvalConfig,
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
        nargs="+",
        default=["piqa", "hellaswag"],
    )

    # Misc
    p.add_argument("--seed",        type=int,  default=42)
    p.add_argument("--no_save",     action="store_true", help="Skip saving the dense pruned model")
    p.add_argument("--save_sparse", action="store_true", help="Also save COO sparse weights + binary masks under <output_dir>/sparse/")
    p.add_argument("--log_level",   default="INFO")
    p.add_argument("--log_file",    default=None)

    return p.parse_args()


def build_config(args) -> PruningConfig:
    return PruningConfig(
        method             = args.method,
        model_name_or_path = args.model,
        device             = args.device,
        dtype              = args.dtype,
        seed               = args.seed,
        output_dir         = args.output_dir,
        save_model         = not args.no_save,
        save_sparse        = args.save_sparse,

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
            datasets = args.eval_datasets,
            tasks    = args.eval_tasks,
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