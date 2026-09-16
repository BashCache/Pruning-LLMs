#!/usr/bin/env python3
"""Build a self-contained, data-driven HTML explainer for the pruning study."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def numeric(row: dict[str, str]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in row.items():
        try:
            out[key] = float(value)
        except (TypeError, ValueError):
            out[key] = value
    return out


def main() -> None:
    layer_rows = [numeric(r) for r in rows(RESULTS / "layerwise_analysis" / "block_projection_metrics.csv")]
    profiles = [numeric(r) for r in rows(RESULTS / "timestep_scores_all" / "timestep_profiles.csv")]
    comparisons = [numeric(r) for r in rows(RESULTS / "timestep_scores_all" / "dataset_comparisons.csv")]
    data = {"layers": layer_rows, "profiles": profiles, "comparisons": comparisons}
    template = (Path(__file__).with_name("pruning_explorer.template.html")).read_text()
    output = Path(__file__).with_name("pruning_explorer.html")
    output.write_text(template.replace("__PRUNING_DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
