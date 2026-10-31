#!/usr/bin/env bash
# LOCAL: pack only the code run_kfac_obs_structured.py needs (~250 KB; the full repo is ~29 GB).
# Usage: bash experiments/kfac_obs/make_bundle.sh [out.tar.gz]
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-/tmp/kfac_bundle.tar.gz}
tar czf "$OUT" --exclude=__pycache__ \
    run_kfac_obs_structured.py kfac_obs_structured.py \
    timestep_strategies.py data utils config experiments tests diffusion_eval_and_vis/eval_diffusion.py
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
