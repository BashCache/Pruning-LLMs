#!/usr/bin/env python
"""Resource-bounded coupled-MLP reversible causal micro-pilot for LLaDA-8B.

For each requested block, hooks ff_proj and up_proj outputs and zeroes the
same intermediate channel indices in both (making the gated product zero,
functionally equivalent to also deleting ff_out column k). Weights are never
modified. One dense forward, one forward per selected candidate, one dense
replay after hooks are removed. Only masked-position logits are kept on CPU.
"""

import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import pickle
import resource
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

NEUTRAL_PARAGRAPH = (
    "The history of science is a record of gradual refinement in how we "
    "describe the natural world. Each generation of researchers builds on "
    "the careful observations of those who came before, testing old ideas "
    "against new evidence and revising explanations when the data demand it. "
    "Progress is rarely dramatic; it accumulates through patient measurement, "
    "shared methods, and honest disagreement about what the numbers mean."
)

DEFAULT_MODEL_DIR = "/home/vanshnawander/ANLP/Pruning-LLMs/models/LLaDA-8B-Instruct"
CANDIDATE_NAMES = [
    "fisher_low", "fisher_mid", "fisher_high",
    "robust_low", "magnitude_low", "random",
]
COUPLED_SUFFIXES = ("ff_proj", "up_proj")

CSV_FIELDS = [
    "block", "candidate", "channel_count",
    "predicted_damage_sum", "predicted_damage_fraction",
    "magnitude_energy_sum", "magnitude_energy_fraction",
    "dense_target_nll", "ablated_target_nll", "target_nll_delta",
    "diffusion_objective_delta", "kl_dense_to_ablated", "js_divergence",
    "top1_flip_rate", "topk_jaccard", "top_k", "entropy_delta",
    "prob_delta_dense_top", "max_abs_logit_delta", "forward_seconds",
]



def percentile_ranks(values: torch.Tensor) -> torch.Tensor:
    """Stable percentile ranks in [0, 1]; ties resolved by original order."""
    values = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    n = values.numel()
    if n == 0:
        raise ValueError("percentile_ranks requires a non-empty tensor")
    if n == 1:
        return torch.zeros(1, dtype=torch.float64)
    order = torch.argsort(values, stable=True)
    ranks = torch.empty(n, dtype=torch.float64)
    ranks[order] = torch.arange(n, dtype=torch.float64) / (n - 1)
    return ranks


def select_rank_band(values: torch.Tensor, count: int, band: str) -> torch.Tensor:
    """Indices of `count` items: lowest ranks, highest ranks, or the
    contiguous rank band centered at N//2."""
    values = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    n = values.numel()
    if not 1 <= count <= n - 1:
        raise ValueError(f"count must be in [1, {n - 1}], got {count}")
    order = torch.argsort(values, stable=True)
    if band == "low":
        idx = order[:count]
    elif band == "high":
        idx = order[n - count:]
    elif band == "mid":
        start = max(0, min(n // 2 - count // 2, n - count))
        idx = order[start:start + count]
    else:
        raise ValueError(f"unknown band {band!r}; expected low|mid|high")
    return idx.sort().values


def build_candidates(mean_damage: torch.Tensor, robust_score: torch.Tensor,
                     magnitude_energy: torch.Tensor, count: int,
                     seed: int) -> dict[str, torch.Tensor]:
    n = mean_damage.numel()
    if robust_score.numel() != n or magnitude_energy.numel() != n:
        raise ValueError("score tensors must have equal length")
    if not 1 <= count <= n - 1:
        raise ValueError(f"count must be in [1, {n - 1}], got {count}")
    g = torch.Generator().manual_seed(seed)
    return {
        "fisher_low": select_rank_band(mean_damage, count, "low"),
        "fisher_mid": select_rank_band(mean_damage, count, "mid"),
        "fisher_high": select_rank_band(mean_damage, count, "high"),
        "robust_low": select_rank_band(robust_score, count, "low"),
        "magnitude_low": select_rank_band(magnitude_energy, count, "low"),
        "random": torch.randperm(n, generator=g)[:count].sort().values,
    }


def zero_channels(output: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Return a clone of `output` with output[..., indices] set to zero."""
    out = output.clone()
    out[..., indices] = 0
    return out


def compare_logits(dense: torch.Tensor, ablated: torch.Tensor,
                   targets: torch.Tensor, mask_ratio: float,
                   top_k: int = 5) -> dict[str, float]:
    """Metrics between dense and ablated logits at masked positions.

    dense/ablated: (M, V) float logits; targets: (M,) original token ids.
    """
    if dense.shape != ablated.shape:
        raise ValueError("dense and ablated logits must have identical shapes")
    if dense.ndim != 2:
        raise ValueError("logits must be (M, V)")
    if dense.shape[0] < 1:
        raise ValueError("logits must have at least one row")
    if dense.shape[1] < 2:
        raise ValueError("logits vocab dim must be >= 2")
    if targets.shape != (dense.shape[0],):
        raise ValueError("targets must be (M,) matching rows of logits")
    if not 0 < mask_ratio <= 1:
        raise ValueError("mask_ratio must be in (0, 1]")

    dense = dense.float()
    ablated = ablated.float()
    log_d = F.log_softmax(dense, dim=-1)
    log_a = F.log_softmax(ablated, dim=-1)
    p_d = log_d.exp()
    p_a = log_a.exp()

    nll_d = F.nll_loss(log_d, targets, reduction="mean").item()
    nll_a = F.nll_loss(log_a, targets, reduction="mean").item()
    nll_delta = nll_a - nll_d

    kl = (p_d * (log_d - log_a)).sum(-1).mean().item()
    log_m = torch.logaddexp(log_d, log_a) - math.log(2.0)
    js = (0.5 * (p_d * (log_d - log_m)).sum(-1)
          + 0.5 * (p_a * (log_a - log_m)).sum(-1)).mean().item()

    k = min(top_k, dense.shape[-1])
    top_d = dense.topk(k, dim=-1).indices
    top_a = ablated.topk(k, dim=-1).indices
    flips = (top_d[:, 0] != top_a[:, 0]).float().mean().item()
    jacc = []
    for r in range(dense.shape[0]):
        s_d, s_a = set(top_d[r].tolist()), set(top_a[r].tolist())
        jacc.append(len(s_d & s_a) / max(1, len(s_d | s_a)))
    ent_d = -(p_d * log_d).sum(-1).mean().item()
    ent_a = -(p_a * log_a).sum(-1).mean().item()
    prob_delta = (p_a.gather(1, top_d[:, :1]) - p_d.gather(1, top_d[:, :1]))\
        .mean().item()
    max_abs = (dense - ablated).abs().max().item()

    return {
        "dense_target_nll": nll_d,
        "ablated_target_nll": nll_a,
        "target_nll_delta": nll_delta,
        "diffusion_objective_delta": nll_delta / mask_ratio,
        "kl_dense_to_ablated": kl,
        "js_divergence": js,
        "top1_flip_rate": flips,
        "topk_jaccard": sum(jacc) / len(jacc),
        "top_k": k,
        "entropy_delta": ent_a - ent_d,
        "prob_delta_dense_top": prob_delta,
        "max_abs_logit_delta": max_abs,
    }



def build_input_ids(tokenizer, seq_len: int,
                    text: str = NEUTRAL_PARAGRAPH) -> torch.Tensor:
    if seq_len < 2:
        raise ValueError("seq_len must be >= 2")
    if not text.strip():
        raise ValueError("input text must not be empty")
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError("tokenizer produced no input ids")
    reps = (seq_len + len(ids) - 1) // len(ids)
    ids = (ids * reps)[:seq_len]
    if len(ids) != seq_len:
        raise ValueError("failed to build fixed-length input")
    return torch.tensor([ids], dtype=torch.long)


def corrupt_ids(ids: torch.Tensor, mask_ratio: float, mask_token_id: int,
                seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically replace exactly round(mask_ratio*seq_len) positions
    with mask_token_id. Returns (corrupted_ids, mask_positions)."""
    if not 0 < mask_ratio <= 1:
        raise ValueError("mask_ratio must be in (0, 1]")
    seq_len = ids.shape[1]
    n_mask = round(mask_ratio * seq_len)
    if n_mask < 1:
        raise ValueError(
            f"mask_ratio {mask_ratio} rounds to 0 masked positions "
            f"at seq_len {seq_len}")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(seq_len, generator=g)
    mask_positions = perm[:n_mask].sort().values
    corrupted = ids.clone()
    corrupted[0, mask_positions] = mask_token_id
    return corrupted, mask_positions



def _layer_key(block: int, suffix: str) -> str:
    return f"model.transformer.blocks.{block}.{suffix}"


def canonical_timestep_keys(values: dict, layer: str) -> dict[int, object]:
    result = {}
    for actual in values:
        try:
            canonical = int(actual)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{layer}: non-integer timestep key {actual!r}") from exc
        if canonical in result:
            raise ValueError(
                f"{layer}: duplicate int-equivalent timestep key {actual!r}")
        result[canonical] = actual
    return result


def load_timestep_damage(scores_path: Path, block: int) -> torch.Tensor:
    """Load trusted score pickle {raw: {layer: {timestep: 1-D Tensor}},
    timesteps: [...]} and return [T, N] group damage = ff_proj + up_proj +
    ff_out summed elementwise over timesteps sorted numerically."""
    with open(scores_path, "rb") as fh:
        payload = pickle.load(fh)
    raw = payload["raw"]

    per_layer = {}
    key_maps = {}
    for suffix in ("ff_proj", "up_proj", "ff_out"):
        lname = _layer_key(block, suffix)
        if lname not in raw:
            raise KeyError(f"scores payload missing layer {lname!r}")
        d = raw[lname]
        if not isinstance(d, dict) or not d:
            raise ValueError(f"{lname!r} must map timesteps to tensors")
        per_layer[lname] = d
        key_maps[lname] = canonical_timestep_keys(d, lname)

    ref_name = _layer_key(block, "ff_proj")
    ref = set(key_maps[ref_name])
    for lname, km in key_maps.items():
        if set(km) != ref:
            raise ValueError(
                f"timestep key mismatch: {lname} canonical keys "
                f"{sorted(set(km))} != ff_proj canonical keys {sorted(ref)}")

    timesteps = sorted(ref)
    layers = []
    for suffix in ("ff_proj", "up_proj", "ff_out"):
        lname = _layer_key(block, suffix)
        d = per_layer[lname]
        km = key_maps[lname]
        rows = []
        for t in timesteps:
            row = torch.as_tensor(d[km[t]], dtype=torch.float64)
            if row.ndim != 1:
                raise ValueError(
                    f"{lname}[{t}] must be 1-D, "
                    f"got shape {tuple(row.shape)}")
            rows.append(row)
        layers.append(torch.stack(rows))

    n = layers[0].shape[1]
    for l in layers:
        if l.shape[1] != n:
            raise ValueError("damage rows have inconsistent channel counts")
    return layers[0] + layers[1] + layers[2]


def sliced_axis_energy(model_dir: Path, weight_map: dict, name: str,
                       reduction_dim: int,
                       chunk_rows: int = 128) -> torch.Tensor:
    """Squared-energy of a 2-D weight reduced along `reduction_dim`, read in
    row chunks via safe_open slices so no whole tensor is materialized."""
    from safetensors import safe_open

    if reduction_dim not in (0, 1):
        raise ValueError("reduction_dim must be 0 or 1")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    shard = weight_map.get(name)
    if shard is None:
        raise KeyError(f"{name} not in safetensors index")
    with safe_open(str(model_dir / shard), "pt") as sf:
        sl = sf.get_slice(name)
        shape = sl.get_shape()
        if len(shape) != 2:
            raise ValueError(f"{name} must be 2-D, got {shape}")
        nrows, ncols = shape
        if reduction_dim == 1:
            parts = []
            for s in range(0, nrows, chunk_rows):
                chunk = sl[s:s + chunk_rows, :].to(torch.float32)
                parts.append((chunk ** 2).sum(dim=1))
            return torch.cat(parts).double()
        acc = torch.zeros(ncols, dtype=torch.float64)
        for s in range(0, nrows, chunk_rows):
            chunk = sl[s:s + chunk_rows, :].to(torch.float32)
            acc += (chunk ** 2).sum(dim=0).double()
        return acc


def group_magnitude_energy(model_dir: Path, block: int,
                           chunk_rows: int = 128) -> torch.Tensor:
    """Row squared energy of ff_proj + up_proj + column squared energy of
    ff_out, via chunked shard reads."""
    index_path = model_dir / "model.safetensors.index.json"
    with open(index_path) as fh:
        weight_map = json.load(fh)["weight_map"]
    base = f"model.transformer.blocks.{block}"
    e = sliced_axis_energy(model_dir, weight_map, f"{base}.ff_proj.weight",
                           1, chunk_rows)
    e = e + sliced_axis_energy(model_dir, weight_map,
                               f"{base}.up_proj.weight", 1, chunk_rows)
    e = e + sliced_axis_energy(model_dir, weight_map,
                               f"{base}.ff_out.weight", 0, chunk_rows)
    return e



def candidate_metadata(mean_damage: torch.Tensor,
                       magnitude_energy: torch.Tensor,
                       candidates: dict[str, torch.Tensor]) -> dict:
    mean_damage = torch.as_tensor(mean_damage, dtype=torch.float64).reshape(-1)
    magnitude_energy = torch.as_tensor(
        magnitude_energy, dtype=torch.float64).reshape(-1)
    if not torch.isfinite(mean_damage).all():
        raise ValueError("mean_damage contains non-finite values")
    if not torch.isfinite(magnitude_energy).all():
        raise ValueError("magnitude_energy contains non-finite values")
    total_damage = mean_damage.sum().item()
    total_energy = magnitude_energy.sum().item()
    if total_damage <= 0:
        raise ValueError("total predicted damage must be positive")
    if total_energy <= 0:
        raise ValueError("total magnitude energy must be positive")
    meta = {}
    for name in CANDIDATE_NAMES:
        if name not in candidates:
            raise ValueError(f"missing candidate {name!r}")
        idx = torch.as_tensor(candidates[name], dtype=torch.long)
        overlaps = {o: int(len(set(idx.tolist())
                               & set(torch.as_tensor(candidates[o],
                                                     dtype=torch.long)
                                     .tolist())))
                    for o in CANDIDATE_NAMES if o != name}
        meta[name] = {
            "indices": idx.tolist(),
            "overlaps": overlaps,
            "predicted_damage_sum": float(mean_damage[idx].sum()),
            "predicted_damage_fraction":
                float(mean_damage[idx].sum() / total_damage),
            "magnitude_energy_sum": float(magnitude_energy[idx].sum()),
            "magnitude_energy_fraction":
                float(magnitude_energy[idx].sum() / total_energy),
        }
    return meta


def prepare_plan(args) -> dict:
    if args.scores is None:
        raise ValueError("preparation requires --scores")
    with open(args.model_dir / "model.safetensors.index.json") as fh:
        index_total_size = json.load(fh)["metadata"]["total_size"]
    blocks = {}
    for b in args.blocks:
        tsd = load_timestep_damage(args.scores, b)
        mean_damage = tsd.sum(dim=0)
        joint = torch.stack([percentile_ranks(row) for row in tsd])
        robust = (0.75 * percentile_ranks(mean_damage)
                  + 0.25 * torch.quantile(joint, 0.90, dim=0))
        energy = group_magnitude_energy(args.model_dir, b,
                                        args.energy_chunk_rows)
        cands = build_candidates(mean_damage, robust, energy,
                                 args.group_size, args.seed)
        blocks[str(b)] = {
            "timesteps": int(tsd.shape[0]),
            "channels": int(tsd.shape[1]),
            "candidates": candidate_metadata(mean_damage, energy, cands),
        }
    return {
        "format_version": 1,
        "model_dir": str(args.model_dir.resolve()),
        "scores": str(args.scores.resolve()),
        "score_file_size": args.scores.stat().st_size,
        "checkpoint_index_total_size": index_total_size,
        "preparation": {
            "blocks": list(args.blocks),
            "group_size": args.group_size,
            "seed": args.seed,
            "energy_chunk_rows": args.energy_chunk_rows,
            "robust_score":
                "0.75*rank(mean_damage)+0.25*Q0.90(timestep_rank)",
        },
        "blocks": blocks,
    }


def validate_plan(plan: dict, model_dir: Path, blocks: list[int]) -> None:
    if plan.get("format_version") != 1:
        raise ValueError("plan format_version must be 1")
    if plan.get("model_dir") != str(model_dir.resolve()):
        raise ValueError(
            f"plan model_dir {plan.get('model_dir')!r} does not match "
            f"{str(model_dir.resolve())!r}")
    prep = plan.get("preparation") or {}
    group_size = prep.get("group_size")
    pblocks = plan.get("blocks")
    if not isinstance(pblocks, dict):
        raise ValueError("plan missing 'blocks' mapping")
    for b in blocks:
        entry = pblocks.get(str(b))
        if entry is None:
            raise ValueError(f"plan missing block {b}")
        if entry.get("channels", 0) <= 1:
            raise ValueError(f"plan block {b} channels must be > 1")
        cands = entry.get("candidates")
        if not isinstance(cands, dict):
            raise ValueError(f"plan block {b} missing candidates")
        for name in CANDIDATE_NAMES:
            if name not in cands:
                raise ValueError(f"plan block {b} missing candidate {name!r}")
            indices = cands[name].get("indices")
            if not isinstance(indices, list):
                raise ValueError(
                    f"plan block {b} candidate {name} indices must be a list")
            if len(indices) != group_size:
                raise ValueError(
                    f"plan block {b} candidate {name} has {len(indices)} "
                    f"indices, expected group_size {group_size}")
            if any(not isinstance(i, int) or isinstance(i, bool)
                   for i in indices):
                raise ValueError(
                    f"plan block {b} candidate {name} indices must be ints")
            if len(set(indices)) != len(indices):
                raise ValueError(
                    f"plan block {b} candidate {name} has duplicate indices")
            if any(i < 0 or i >= entry["channels"] for i in indices):
                raise ValueError(
                    f"plan block {b} candidate {name} index out of range "
                    f"[0, {entry['channels']})")


def build_streaming_device_map(n_layers: int,
                               execution_device: str) -> dict[str, str]:
    if n_layers <= 0:
        raise ValueError("n_layers must be > 0")
    if execution_device in ("cpu", "disk", "meta"):
        raise ValueError(
            f"execution_device must be an accelerator device, "
            f"got {execution_device!r}")
    return {
        "model.transformer.wte": "disk",
        **{f"model.transformer.blocks.{i}": "disk"
           for i in range(n_layers)},
        "model.transformer.ln_f": execution_device,
        "model.transformer.ff_out": "disk",
    }


def build_safetensor_offload_index(
        model_dir: Path, weight_map: dict,
        resident_prefixes: tuple[str, ...]) -> tuple[dict, list[str]]:
    offload_index = {}
    resident_names = []
    for name, shard in weight_map.items():
        if any(name == p or name.startswith(p + ".")
               for p in resident_prefixes):
            resident_names.append(name)
            continue
        shard_path = (model_dir / shard).resolve()
        if not shard_path.is_file():
            raise FileNotFoundError(
                f"checkpoint shard {shard_path} for weight {name} missing")
        offload_index[name] = {
            "safetensors_file": str(shard_path),
            "weight_name": name,
        }
    return offload_index, sorted(resident_names)


def load_resident_parameters(model, model_dir: Path, weight_map: dict,
                             resident_names: list[str],
                             device: torch.device) -> None:
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open

    for name in resident_names:
        shard = weight_map.get(name)
        if shard is None:
            raise KeyError(f"resident parameter {name} not in weight map")
        with safe_open(str(model_dir / shard), framework="pt",
                       device="cpu") as sf:
            tensor = sf.get_tensor(name)
        set_module_tensor_to_device(model, name, device, value=tensor)


def load_model_and_tokenizer(args):
    project_root = str(Path(__file__).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from accelerate import dispatch_model, init_empty_weights
    from model import LLaDAConfig, LLaDAModelLM
    from transformers import AutoTokenizer

    model_dir = args.model_dir
    config = LLaDAConfig.from_pretrained(
        str(model_dir), local_files_only=True)
    config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), trust_remote_code=True, local_files_only=True)
    with init_empty_weights():
        model = LLaDAModelLM(config, init_params=False)
    index = json.loads(
        (model_dir / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    device = torch.device(args.execution_device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            f"execution device {args.execution_device} requires an "
            f"available CUDA device")
    device_map = build_streaming_device_map(config.n_layers,
                                            args.execution_device)
    offload_index, resident_names = build_safetensor_offload_index(
        model_dir, weight_map, ("model.transformer.ln_f",))

    covered = set(offload_index) | set(resident_names)
    if covered != set(weight_map):
        raise ValueError(
            "offload index + resident names do not cover checkpoint keys")

    model_params = set(dict(model.named_parameters()))
    ckpt_keys = set(weight_map)
    missing = sorted(model_params - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_params)
    if missing or unexpected:
        raise ValueError(
            f"model/checkpoint parameter mismatch: "
            f"missing_in_checkpoint={missing[:5]} "
            f"unexpected_in_checkpoint={unexpected[:5]}")

    load_resident_parameters(model, model_dir, weight_map, resident_names,
                             device)
    device_index = (device.index if device.index is not None
                    else torch.cuda.current_device())
    model = dispatch_model(
        model,
        device_map=device_map,
        main_device=device_index,
        offload_dir=str(args.offload_dir),
        offload_index=offload_index,
        offload_buffers=False,
        force_hooks=True,
    )
    model.eval()
    model._pilot_offload_index_entries = len(offload_index)
    model._pilot_resident_names = resident_names
    return model, tokenizer, device


def run_forward(model, ids) -> tuple[torch.Tensor, float, float]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = model(ids).logits
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak = (torch.cuda.max_memory_allocated() / 2**20
            if torch.cuda.is_available() else 0.0)
    return logits, dt, peak


def max_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)



def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=Path(DEFAULT_MODEL_DIR))
    p.add_argument("--scores", type=Path, default=None,
                   help="trusted local pickle: {raw:{layer:{t:1-D Tensor}}}")
    p.add_argument("--plan-file", type=Path, required=True,
                   help="compact prepared plan JSON")
    p.add_argument("--prepare-only", action="store_true",
                   help="compute plan JSON and exit without loading model")
    p.add_argument("--blocks", type=int, nargs="+", default=[17])
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--text-file", type=Path, default=None)
    p.add_argument("--mask-ratio", type=float, default=0.5)
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--candidates", nargs="+", default=list(CANDIDATE_NAMES),
                   help="subset of candidates present in the prepared plan")
    p.add_argument("--energy-chunk-rows", type=int, default=128)
    p.add_argument("--execution-device", default="cuda:0")
    p.add_argument("--offload-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path,
                   default=Path("findings/results/mlp_causal_micro"))
    args = p.parse_args(argv)
    args.candidates = list(args.candidates)
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.seq_len < 2:
        raise ValueError("seq_len must be >= 2")
    if not 0 < args.mask_ratio <= 1:
        raise ValueError("mask_ratio must be in (0, 1]")
    for b in args.blocks:
        if not 0 <= b <= 31:
            raise ValueError(f"block {b} out of range [0, 31]")

    if args.prepare_only:
        if args.scores is None:
            raise ValueError("--prepare-only requires --scores")
        if args.energy_chunk_rows <= 0:
            raise ValueError("--energy-chunk-rows must be positive")
        args.plan_file.parent.mkdir(parents=True, exist_ok=True)
        print("[pilot] preparing plan (scores + energies)", flush=True)
        plan = prepare_plan(args)
        atomic_write_text(args.plan_file,
                          json.dumps(plan, indent=2) + "\n")
        print(f"[pilot] wrote plan to {args.plan_file}", flush=True)
        print(f"[pilot] prepare max_rss_mb {max_rss_mb():.1f}", flush=True)
        return

    if not args.plan_file.is_file():
        raise FileNotFoundError(
            f"plan file {args.plan_file} not found; run with --prepare-only "
            f"and --scores first")
    args.offload_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plan = json.loads(args.plan_file.read_text())
    validate_plan(plan, args.model_dir, args.blocks)
    block_data = plan["blocks"]
    missing_candidates = {
        str(block): [
            candidate for candidate in args.candidates
            if candidate not in block_data[str(block)]["candidates"]
        ]
        for block in args.blocks
    }
    missing_candidates = {
        block: names for block, names in missing_candidates.items() if names
    }
    if missing_candidates:
        raise ValueError(f"plan is missing requested candidates: {missing_candidates}")
    if args.scores is not None:
        print("[pilot] --scores ignored in run mode; using prepared plan",
              flush=True)
    print(f"[pilot] using prepared plan {args.plan_file}", flush=True)

    if args.text_file is None:
        input_text = NEUTRAL_PARAGRAPH
        input_source = "built_in_neutral_paragraph"
    else:
        if not args.text_file.is_file():
            raise FileNotFoundError(f"input text file {args.text_file} not found")
        input_text = args.text_file.read_text()
        input_source = str(args.text_file.resolve())
    input_sha256 = hashlib.sha256(input_text.encode()).hexdigest()

    print("[pilot] loading model + tokenizer "
          "(checkpoint-native BF16 SSD streaming)", flush=True)
    t_load0 = time.perf_counter()
    model, tok, execution_device = load_model_and_tokenizer(args)
    model_load_seconds = time.perf_counter() - t_load0
    model_load_max_rss_mb = max_rss_mb()
    print(f"[pilot] model loaded in {model_load_seconds:.2f}s, "
          f"high-water RSS {model_load_max_rss_mb:.1f} MB", flush=True)
    mask_token_id = getattr(model.config, "mask_token_id", None)
    if mask_token_id is None:
        raise ValueError("model.config.mask_token_id missing")

    ids = build_input_ids(tok, args.seq_len, input_text)
    corrupted, mask_positions = corrupt_ids(
        ids, args.mask_ratio, mask_token_id, args.seed)
    targets = ids[0, mask_positions]
    corrupted = corrupted.to(execution_device)

    mods = dict(model.named_modules())
    forward_stats = {}
    candidates_json = {str(b): block_data[str(b)]["candidates"]
                       for b in args.blocks}
    interventions = []
    csv_rows = []

    logits, dt, peak = run_forward(model, corrupted)
    forward_stats["dense"] = {"seconds": dt, "peak_gpu_allocated_mb": peak}
    dense_sel = logits[0, mask_positions].detach().float().cpu()
    del logits
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[pilot] dense forward done in {dt:.2f}s", flush=True)
    dense_metrics = compare_logits(dense_sel, dense_sel, targets,
                                   args.mask_ratio)

    for b in args.blocks:
        cands = block_data[str(b)]["candidates"]
        for name in args.candidates:
            meta = cands[name]
            idx = torch.tensor(meta["indices"], dtype=torch.long)
            modules = []
            for suffix in COUPLED_SUFFIXES:
                mname = _layer_key(b, suffix)
                m = mods.get(mname)
                if m is None:
                    raise KeyError(f"module {mname} not found in model")
                modules.append(m)

            def make_hook(idx=idx):
                def hook(module, inp, out):
                    if not isinstance(out, torch.Tensor):
                        raise TypeError(
                            f"hook expected Tensor output, got {type(out)}")
                    return zero_channels(out, idx.to(out.device))
                return hook

            handles = [m.register_forward_hook(make_hook()) for m in modules]
            logits = None
            try:
                logits, dt, peak = run_forward(model, corrupted)
            finally:
                for h in handles:
                    h.remove()
            forward_stats[f"block{b}_{name}"] = {
                "seconds": dt, "peak_gpu_allocated_mb": peak}
            abl_sel = logits[0, mask_positions].detach().float().cpu()
            del logits
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[pilot] block {b} candidate {name} forward {dt:.2f}s",
                  flush=True)

            met = compare_logits(dense_sel, abl_sel, targets, args.mask_ratio)
            del abl_sel
            row = {
                "block": b, "candidate": name,
                "channel_count": int(idx.numel()),
                "predicted_damage_sum": meta["predicted_damage_sum"],
                "predicted_damage_fraction":
                    meta["predicted_damage_fraction"],
                "magnitude_energy_sum": meta["magnitude_energy_sum"],
                "magnitude_energy_fraction":
                    meta["magnitude_energy_fraction"],
                **met,
                "forward_seconds": dt,
            }
            interventions.append(row)
            csv_rows.append(row)

    logits, dt, peak = run_forward(model, corrupted)
    forward_stats["dense_replay"] = {"seconds": dt,
                                     "peak_gpu_allocated_mb": peak}
    replay_sel = logits[0, mask_positions].detach().float().cpu()
    del logits
    gc.collect()
    torch.cuda.empty_cache()
    replay_delta = (dense_sel - replay_sel).abs().max().item()
    print(f"[pilot] dense replay {dt:.2f}s, max abs delta {replay_delta:.3e}",
          flush=True)

    index_total_size = plan["checkpoint_index_total_size"]
    index_path = args.model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        with open(index_path) as fh:
            local_total = json.load(fh)["metadata"]["total_size"]
        if local_total != index_total_size:
            raise ValueError(
                f"plan checkpoint_index_total_size {index_total_size} "
                f"!= local index {local_total}")

    cfg = model.config
    summary = {
        "model_dir": str(args.model_dir),
        "checkpoint_index_total_size": index_total_size,
        "plan_file": str(args.plan_file),
        "plan_format_version": plan["format_version"],
        "plan_preparation": plan["preparation"],
        "score_file_size": plan["score_file_size"],
        "preparation_process_separate": True,
        "hf_device_map": {str(k): str(v) for k, v in
                          getattr(model, "hf_device_map", {}).items()},
        "model_config": {
            "architectures": getattr(cfg, "architectures", None),
            "d_model": getattr(cfg, "d_model", None),
            "mlp_hidden_size": getattr(cfg, "mlp_hidden_size", None),
            "n_heads": getattr(cfg, "n_heads", None),
            "n_layers": getattr(cfg, "n_layers", None),
            "mask_token_id": mask_token_id,
        },
        "loading": {
            "mode": "checkpoint_native_bf16_streaming",
            "execution_device": args.execution_device,
            "model_load_seconds": model_load_seconds,
            "model_load_max_rss_mb": model_load_max_rss_mb,
            "offload_index_entries":
                getattr(model, "_pilot_offload_index_entries", None),
            "resident_parameter_names":
                getattr(model, "_pilot_resident_names", None),
            "checkpoint_shards_reused": True,
        },
        "allocator_conf": os.environ.get("PYTORCH_ALLOC_CONF"),
        "config": {k: (str(v) if isinstance(v, Path) else v)
                   for k, v in vars(args).items()},
        "selected_candidates": list(args.candidates),
        "input_text": {
            "source": input_source,
            "sha256": input_sha256,
            "characters": len(input_text),
            "add_special_tokens": False,
        },
        "seq_len": args.seq_len,
        "mask_ratio": args.mask_ratio,
        "n_masked": int(mask_positions.numel()),
        "mask_positions": mask_positions.tolist(),
        "mask_token_id": mask_token_id,
        "dense_metrics_identity": dense_metrics,
        "dense_replay_max_abs_delta": replay_delta,
        "forward_stats": forward_stats,
        "process_max_rss_mb": max_rss_mb(),
        "interventions": interventions,
    }

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(csv_rows)
    atomic_write_text(args.out_dir / "interventions.csv", buf.getvalue())
    atomic_write_text(args.out_dir / "summary.json",
                      json.dumps(summary, indent=2))
    atomic_write_text(args.out_dir / "candidates.json",
                      json.dumps(candidates_json, indent=2))
    print(f"[pilot] wrote outputs to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
