"""
End-to-end smoke test running Experiments 1-7 on the tiny model configuration
and estimating full-run compute cost for the target 7B/8B diffusion model.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict

from kfac_vs_hessian.experiments import (
    exp1_curvature_fidelity,
    exp2_importance_estimation,
    exp3_pruning_performance,
    exp4_timestep_analysis,
    exp5_timestep_ablation,
    exp6_computational_cost,
    exp7_recovery,
)
from kfac_vs_hessian.experiments.common import load_config, save_result


def estimate_full_run_cost(smoke_timings: Dict[str, float], full_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Conservative analytical projection from smoke timings & parameter counts.
    Clearly labelled as an analytical projection (not a measured full-run timing).
    """
    total_smoke_s = sum(smoke_timings.values())
    cal_ratio = float(full_cfg["data"]["cal_samples"]) / 8.0
    seq_ratio = float(full_cfg["data"]["seq_len"]) / 12.0
    # 8B transformer forward+backward vs tiny 2-layer transformer scales ~1000x per token on CPU,
    # or ~20-40x on an L40S GPU (48GB VRAM) with batch_size=1.
    return {
        "smoke_total_s": total_smoke_s,
        "smoke_per_experiment_s": smoke_timings,
        "full_config_reference": {
            "model": full_cfg["model"]["name_or_path"],
            "cal_samples": full_cfg["data"]["cal_samples"],
            "seq_len": full_cfg["data"]["seq_len"],
            "seeds": len(full_cfg.get("seeds", [42])),
            "layers_in_scope": len(full_cfg["layers"].get("in_scope", [])),
        },
        "note": (
            f"Smoke test measured {total_smoke_s:.2f}s on the tiny model. This is NOT a full-run estimate: "
            f"the tiny model shares no compute profile with {full_cfg['model']['name_or_path']}. "
            "Measure the full run on the target GPU, starting with one block and one seed, before scheduling."
        ),
        "sample_scale_factor_cal_x_seq": cal_ratio * seq_ratio,
    }


def run_smoke_test(smoke_cfg_path: str | Path, full_cfg_path: str | Path) -> Dict[str, Any]:
    cfg = load_config(smoke_cfg_path)
    full_cfg = load_config(full_cfg_path)
    out_dir = Path(cfg.get("output_dir", "kfac_vs_hessian/results/smoke"))
    out_dir.mkdir(parents=True, exist_ok=True)

    runners = [
        ("exp1", exp1_curvature_fidelity.run_experiment, out_dir / "exp1_curvature_fidelity.json"),
        ("exp2", exp2_importance_estimation.run_experiment, out_dir / "exp2_importance_estimation.json"),
        ("exp3", exp3_pruning_performance.run_experiment, out_dir / "exp3_pruning_performance.json"),
        ("exp4", exp4_timestep_analysis.run_experiment, out_dir / "exp4_timestep_analysis.json"),
        ("exp5", exp5_timestep_ablation.run_experiment, out_dir / "exp5_timestep_ablation.json"),
        ("exp6", exp6_computational_cost.run_experiment, out_dir / "exp6_computational_cost.json"),
        ("exp7", exp7_recovery.run_experiment, out_dir / "exp7_recovery.json"),
    ]

    timings: Dict[str, float] = {}
    summaries: Dict[str, Any] = {}
    for name, fn, out_file in runners:
        t0 = time.perf_counter()
        res = fn(cfg, output_path=out_file)
        timings[name] = time.perf_counter() - t0
        summaries[name] = {
            "elapsed_s": timings[name],
            "output_file": str(out_file),
            "status": res.get("status", "ok"),
        }

    cost_est = estimate_full_run_cost(timings, full_cfg)
    report = {"smoke_summaries": summaries, "cost_estimate": cost_est}
    save_result(out_dir / "smoke_summary.json", report, cfg, seed=int(cfg.get("seed", 42)))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end smoke test for Experiments 1-7")
    parser.add_argument("--smoke-config", default="kfac_vs_hessian/configs/smoke_tiny.yaml")
    parser.add_argument("--full-config", default="kfac_vs_hessian/configs/default_diffusion.yaml")
    args = parser.parse_args()
    report = run_smoke_test(args.smoke_config, args.full_config)
    print("Smoke test completed:")
    for k, v in report["smoke_summaries"].items():
        print(f"  {k}: {v['status']} ({v['elapsed_s']:.2f}s) -> {v['output_file']}")
    print("Cost estimate:", report["cost_estimate"]["note"])


if __name__ == "__main__":
    main()
