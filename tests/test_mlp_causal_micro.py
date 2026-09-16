import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "findings" / "scripts"))

import prepare_consensus_mlp_plan as c
import run_mlp_causal_micro as m


def test_percentile_ranks_unique():
    v = torch.tensor([30.0, 10.0, 20.0, 40.0])
    r = m.percentile_ranks(v)
    assert torch.allclose(r, torch.tensor([2 / 3, 0.0, 1 / 3, 1.0],
                                          dtype=torch.float64))


def test_select_rank_band_low_high_mid():
    v = torch.arange(10, dtype=torch.float64)
    assert m.select_rank_band(v, 3, "low").tolist() == [0, 1, 2]
    assert m.select_rank_band(v, 3, "high").tolist() == [7, 8, 9]
    assert m.select_rank_band(v, 3, "mid").tolist() == [4, 5, 6]


def test_build_candidates_exact():
    n = 16
    mean = torch.arange(n, dtype=torch.float64)
    robust = torch.flip(mean, [0])
    energy = mean.clone()
    c = m.build_candidates(mean, robust, energy, count=4, seed=7)
    assert c["fisher_low"].tolist() == [0, 1, 2, 3]
    assert c["fisher_high"].tolist() == [12, 13, 14, 15]
    assert c["fisher_mid"].tolist() == [6, 7, 8, 9]
    assert c["robust_low"].tolist() == [12, 13, 14, 15]
    assert c["magnitude_low"].tolist() == [0, 1, 2, 3]
    assert len(c["random"]) == 4 and c["random"].max() < n
    c2 = m.build_candidates(mean, robust, energy, count=4, seed=7)
    assert c["random"].tolist() == c2["random"].tolist()


def test_zero_channels_clones_and_zeroes():
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    idx = torch.tensor([1, 3])
    y = m.zero_channels(x, idx)
    assert y.data_ptr() != x.data_ptr()
    assert torch.equal(x, torch.arange(12, dtype=torch.float32).reshape(3, 4))
    assert torch.all(y[:, idx] == 0)
    assert torch.all(y[:, torch.tensor([0, 2])] == x[:, torch.tensor([0, 2])])


def test_coupled_hooks_zero_both_projections():
    ff = torch.nn.Linear(4, 6, bias=False)
    up = torch.nn.Linear(4, 6, bias=False)
    idx = torch.tensor([0, 4])

    def hook(mod, inp, out):
        return m.zero_channels(out, idx)

    h1 = ff.register_forward_hook(hook)
    h2 = up.register_forward_hook(hook)
    try:
        x = torch.randn(2, 4)
        assert torch.all(ff(x)[:, idx] == 0)
        assert torch.all(up(x)[:, idx] == 0)
    finally:
        h1.remove()
        h2.remove()
    x = torch.randn(2, 4)
    assert not torch.all(ff(x)[:, idx] == 0)


def test_compare_logits_identity():
    torch.manual_seed(0)
    logits = torch.randn(8, 50)
    targets = torch.randint(0, 50, (8,))
    met = m.compare_logits(logits, logits, targets, mask_ratio=0.5)
    assert met["kl_dense_to_ablated"] == pytest.approx(0.0, abs=1e-7)
    assert met["js_divergence"] == pytest.approx(0.0, abs=1e-7)
    assert met["target_nll_delta"] == pytest.approx(0.0, abs=1e-7)
    assert met["top1_flip_rate"] == 0.0
    assert met["topk_jaccard"] == 1.0
    assert met["top_k"] == 5
    assert met["max_abs_logit_delta"] == 0.0
    assert met["dense_target_nll"] == met["ablated_target_nll"]


def test_compare_logits_finite_and_diffusion_delta():
    torch.manual_seed(0)
    dense = torch.randn(8, 50)
    ablated = dense + 0.1 * torch.randn(8, 50)
    targets = torch.randint(0, 50, (8,))
    met = m.compare_logits(dense, ablated, targets, mask_ratio=0.5)
    for v in met.values():
        assert v == v and abs(v) != float("inf")
    assert met["diffusion_objective_delta"] == pytest.approx(
        met["target_nll_delta"] / 0.5)


def test_corrupt_ids_determinism_and_count():
    ids = torch.arange(64).unsqueeze(0)
    c1, p1 = m.corrupt_ids(ids, 0.5, 126336, 1234)
    c2, p2 = m.corrupt_ids(ids, 0.5, 126336, 1234)
    assert torch.equal(c1, c2) and torch.equal(p1, p2)
    assert p1.numel() == 32
    assert torch.all(c1[0, p1] == 126336)
    untouched = [i for i in range(64) if i not in p1.tolist()]
    assert torch.all(c1[0, untouched] == ids[0, untouched])
    c3, _ = m.corrupt_ids(ids, 0.5, 126336, 999)
    assert not torch.equal(c3, c1)


def test_invalid_arguments():
    v = torch.arange(5, dtype=torch.float64)
    with pytest.raises(ValueError):
        m.select_rank_band(v, 0, "low")
    with pytest.raises(ValueError):
        m.select_rank_band(v, 5, "low")
    with pytest.raises(ValueError):
        m.select_rank_band(v, 2, "bogus")
    with pytest.raises(ValueError):
        m.build_candidates(v, v, v, 0, 0)
    logits = torch.randn(4, 10)
    with pytest.raises(ValueError):
        m.compare_logits(logits, logits, torch.zeros(4, dtype=torch.long), 0.0)
    with pytest.raises(ValueError):
        m.corrupt_ids(torch.arange(8).unsqueeze(0), 1.5, 0, 0)
    with pytest.raises(ValueError):
        m.build_input_ids(None, 1)
    with pytest.raises(ValueError):
        m.corrupt_ids(torch.arange(8).unsqueeze(0), 0.01, 0, 0)


def test_load_timestep_damage_nested_schema(tmp_path):
    import pickle
    block = 3
    raw = {}
    expected = None
    for suffix, base in (("ff_proj", 1.0), ("up_proj", 10.0),
                         ("ff_out", 100.0)):
        d = {0: torch.full((5,), base), 2: torch.full((5,), base * 2)}
        raw[f"model.transformer.blocks.{block}.{suffix}"] = d
    expected = torch.stack([
        torch.full((5,), 111.0), torch.full((5,), 222.0),
    ])
    path = tmp_path / "scores.pkl"
    with open(path, "wb") as fh:
        pickle.dump({"raw": raw, "timesteps": [0, 2]}, fh)
    out = m.load_timestep_damage(path, block)
    assert out.shape == (2, 5)
    assert torch.equal(out, expected)

    raw[f"model.transformer.blocks.{block}.ff_out"] = {
        0: torch.zeros(5), 7: torch.zeros(5)}
    with open(path, "wb") as fh:
        pickle.dump({"raw": raw, "timesteps": [0, 2]}, fh)
    with pytest.raises(ValueError):
        m.load_timestep_damage(path, block)


def test_load_timestep_damage_int_equivalent_keys(tmp_path):
    import pickle
    block = 5
    raw = {}
    for suffix, keys in (("ff_proj", (0, 2)),
                         ("up_proj", ("0", "2")),
                         ("ff_out", (0, "2"))):
        d = {k: torch.ones(4) for k in keys}
        raw[f"model.transformer.blocks.{block}.{suffix}"] = d
    path = tmp_path / "scores.pkl"
    with open(path, "wb") as fh:
        pickle.dump({"raw": raw, "timesteps": [0, 2]}, fh)
    out = m.load_timestep_damage(path, block)
    assert out.shape == (2, 4)
    assert torch.equal(out, torch.full((2, 4), 3.0))


def test_canonical_timestep_keys_errors():
    with pytest.raises(ValueError, match="duplicate"):
        m.canonical_timestep_keys({0: 1, "0": 2}, "layer")
    with pytest.raises(ValueError, match="non-integer"):
        m.canonical_timestep_keys({"abc": 1}, "layer")


def _mini_candidates(n=8, count=3):
    return {name: torch.arange(count) + i
            for i, name in enumerate(m.CANDIDATE_NAMES)}


def test_candidate_metadata_fields():
    n = 8
    mean = torch.arange(1, n + 1, dtype=torch.float64)
    energy = torch.ones(n, dtype=torch.float64)
    cands = _mini_candidates(n)
    meta = m.candidate_metadata(mean, energy, cands)
    assert set(meta) == set(m.CANDIDATE_NAMES)
    e = meta["fisher_low"]
    assert e["indices"] == [0, 1, 2]
    assert e["predicted_damage_sum"] == pytest.approx(6.0)
    assert e["predicted_damage_fraction"] == pytest.approx(6.0 / 36.0)
    assert e["magnitude_energy_sum"] == pytest.approx(3.0)
    assert e["magnitude_energy_fraction"] == pytest.approx(3.0 / 8.0)
    assert e["overlaps"]["fisher_mid"] == 2
    assert e["overlaps"]["random"] == 0


def _valid_plan(model_dir, group_size=3, channels=8):
    return {
        "format_version": 1,
        "model_dir": str(model_dir.resolve()),
        "scores": "/tmp/s.pkl",
        "score_file_size": 10,
        "checkpoint_index_total_size": 5,
        "preparation": {"blocks": [17], "group_size": group_size,
                        "seed": 1, "energy_chunk_rows": 128,
                        "robust_score": "x"},
        "blocks": {"17": {"timesteps": 2, "channels": channels,
                         "candidates": {
                             n: {"indices": list(range(group_size)),
                                 "overlaps": {},
                                 "predicted_damage_sum": 1.0,
                                 "predicted_damage_fraction": 0.1,
                                 "magnitude_energy_sum": 1.0,
                                 "magnitude_energy_fraction": 0.1}
                             for n in m.CANDIDATE_NAMES}}},
    }


def test_validate_plan_valid(tmp_path):
    m.validate_plan(_valid_plan(tmp_path), tmp_path, [17])


@pytest.mark.parametrize("mutate", [
    lambda p: p.update(format_version=2),
    lambda p: p.update(model_dir="/nonexistent/other"),
    lambda p: p["blocks"].pop("17"),
    lambda p: p["blocks"]["17"]["candidates"]["fisher_low"]
              .update(indices=[0, 0, 1]),
    lambda p: p["blocks"]["17"]["candidates"]["fisher_low"]
              .update(indices=[0, 1, 99]),
    lambda p: p["blocks"]["17"]["candidates"]["fisher_low"]
              .update(indices=[0, 1]),
    lambda p: p["blocks"]["17"]["candidates"].pop("random"),
])
def test_validate_plan_invalid(tmp_path, mutate):
    plan = _valid_plan(tmp_path)
    mutate(plan)
    with pytest.raises(ValueError):
        m.validate_plan(plan, tmp_path, [17])


def test_main_prepare_only(tmp_path, monkeypatch):
    plan_file = tmp_path / "plans" / "plan.json"
    fake_plan = {"format_version": 1}

    def fake_prepare(args):
        return fake_plan

    def boom(args):
        raise AssertionError("load_model_and_tokenizer must not be called")

    monkeypatch.setattr(m, "prepare_plan", fake_prepare)
    monkeypatch.setattr(m, "load_model_and_tokenizer", boom)
    scores = tmp_path / "scores.pkl"
    scores.write_bytes(b"x")
    m.main([
        "--prepare-only",
        "--plan-file", str(plan_file),
        "--scores", str(scores),
        "--model-dir", str(tmp_path),
        "--offload-dir", str(tmp_path / "offload"),
        "--out-dir", str(tmp_path / "out"),
    ])
    import json
    assert json.loads(plan_file.read_text()) == fake_plan
    assert not (tmp_path / "offload").exists()
    assert not (tmp_path / "out").exists()


def test_main_prepare_only_requires_scores(tmp_path):
    with pytest.raises(ValueError, match="--scores"):
        m.main([
            "--prepare-only",
            "--plan-file", str(tmp_path / "p.json"),
            "--offload-dir", str(tmp_path / "offload"),
        ])


def test_build_streaming_device_map_exact():
    dm = m.build_streaming_device_map(2, "cuda:0")
    assert dm == {
        "model.transformer.wte": "disk",
        "model.transformer.blocks.0": "disk",
        "model.transformer.blocks.1": "disk",
        "model.transformer.ln_f": "cuda:0",
        "model.transformer.ff_out": "disk",
    }
    with pytest.raises(ValueError):
        m.build_streaming_device_map(0, "cuda:0")
    for bad in ("cpu", "disk", "meta"):
        with pytest.raises(ValueError):
            m.build_streaming_device_map(2, bad)


def test_build_safetensor_offload_index(tmp_path):
    (tmp_path / "s1.safetensors").write_bytes(b"")
    (tmp_path / "s2.safetensors").write_bytes(b"")
    wmap = {
        "model.transformer.ln_f.weight": "s1.safetensors",
        "model.transformer.blocks.0.ff_proj.weight": "s2.safetensors",
    }
    idx, resident = m.build_safetensor_offload_index(
        tmp_path, wmap, ("model.transformer.ln_f",))
    assert resident == ["model.transformer.ln_f.weight"]
    assert set(idx) == {"model.transformer.blocks.0.ff_proj.weight"}
    e = idx["model.transformer.blocks.0.ff_proj.weight"]
    assert e["weight_name"] == "model.transformer.blocks.0.ff_proj.weight"
    assert Path(e["safetensors_file"]).is_absolute()
    assert Path(e["safetensors_file"]).is_file()
    with pytest.raises(FileNotFoundError):
        m.build_safetensor_offload_index(
            tmp_path, {"a.b.weight": "missing.safetensors"}, ("zz",))


def test_load_resident_parameters_meta(tmp_path):
    from safetensors.torch import save_file
    w = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    save_file({"mod.w": w, "mod.w2": torch.ones(4)},
              str(tmp_path / "s.safetensors"))
    wmap = {"mod.w": "s.safetensors", "mod.w2": "s.safetensors"}
    toy = torch.nn.Module()
    toy.mod = torch.nn.Module()
    toy.mod.w = torch.nn.Parameter(
        torch.empty(2, 3, device="meta"), requires_grad=False)
    toy.mod.w2 = torch.nn.Parameter(
        torch.empty(4, device="meta"), requires_grad=False)
    m.load_resident_parameters(toy, tmp_path, wmap, ["mod.w"],
                               torch.device("cpu"))
    assert toy.mod.w.device.type == "cpu"
    assert torch.equal(toy.mod.w.data, w)
    assert toy.mod.w2.device.type == "meta"


@pytest.mark.parametrize("flag", ["--load-mode", "--max-gpu-memory",
                                  "--max-cpu-memory"])
def test_removed_cli_flags_rejected(tmp_path, flag):
    with pytest.raises(SystemExit):
        m.parse_args([
            "--plan-file", str(tmp_path / "p.json"),
            "--offload-dir", str(tmp_path / "off"),
            flag, "x",
        ])


def test_execution_device_default(tmp_path):
    args = m.parse_args([
        "--plan-file", str(tmp_path / "p.json"),
        "--offload-dir", str(tmp_path / "off"),
    ])
    assert args.execution_device == "cuda:0"


def test_sliced_axis_energy_chunked(tmp_path):
    from safetensors.torch import save_file
    w = torch.randn(10, 6)
    save_file({"w": w}, str(tmp_path / "w.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"metadata":{"total_size":0},"weight_map":{"w":"w.safetensors"}}')
    import json
    wmap = json.loads(
        (tmp_path / "model.safetensors.index.json").read_text())["weight_map"]
    row_e = m.sliced_axis_energy(tmp_path, wmap, "w", 1, chunk_rows=4)
    col_e = m.sliced_axis_energy(tmp_path, wmap, "w", 0, chunk_rows=4)
    wd = w.double()
    assert torch.allclose(row_e, (wd ** 2).sum(dim=1), atol=1e-4)
    assert torch.allclose(col_e, (wd ** 2).sum(dim=0), atol=1e-4)
    with pytest.raises(ValueError):
        m.sliced_axis_energy(tmp_path, wmap, "w", 1, chunk_rows=0)


def test_build_input_ids_custom_text():
    class Tokenizer:
        def __call__(self, text, add_special_tokens):
            assert text == "abc"
            assert add_special_tokens is False
            return {"input_ids": [3, 7]}

    ids = m.build_input_ids(Tokenizer(), 5, "abc")
    assert ids.tolist() == [[3, 7, 3, 7, 3]]
    with pytest.raises(ValueError, match="must not be empty"):
        m.build_input_ids(Tokenizer(), 5, "  ")


def test_text_file_cli(tmp_path):
    text_file = tmp_path / "sample.txt"
    args = m.parse_args([
        "--plan-file", str(tmp_path / "p.json"),
        "--offload-dir", str(tmp_path / "off"),
        "--text-file", str(text_file),
    ])
    assert args.text_file == text_file


def test_stable_bottom_mask():
    values = torch.tensor([3.0, 1.0, 1.0, 2.0])
    assert c.stable_bottom_mask(values, 2).tolist() == [False, True, True, False]
    with pytest.raises(ValueError):
        c.stable_bottom_mask(values, 4)


def test_load_joint_capture(tmp_path):
    import pickle

    raw = {}
    aggregated = {}
    for suffix, scale in (("ff_proj", 1.0), ("up_proj", 10.0),
                          ("ff_out", 100.0)):
        name = f"model.transformer.blocks.17.{suffix}"
        raw[name] = {
            2: torch.full((4,), 2 * scale),
            1: torch.full((4,), scale),
        }
        aggregated[name] = torch.full((4,), 3 * scale)
    path = tmp_path / "scores.pkl"
    with path.open("wb") as handle:
        pickle.dump({
            "raw": raw,
            "aggregated": aggregated,
            "timesteps": [1, 2],
            "layer_order": list(raw),
        }, handle)
    capture = c.load_joint_capture(path, "test", 17)
    assert capture["timesteps"] == [1, 2]
    assert capture["raw_joint"].shape == (2, 4)
    assert torch.equal(capture["raw_joint"][0], torch.full((4,), 111.0))
    assert torch.equal(capture["aggregate_joint"], torch.full((4,), 333.0))


def test_build_consensus_plan(tmp_path, monkeypatch):
    from types import SimpleNamespace

    channels = 20
    capture_paths = []
    for label, offset in (("a", 0.0), ("b", 0.1), ("primary", 0.2)):
        path = tmp_path / f"{label}.pt"
        raw = torch.stack([
            torch.arange(channels, dtype=torch.float64) + offset + step
            for step in (0.0, 0.01, 0.02)
        ])
        torch.save({
            "format_version": 1,
            "label": label,
            "source": f"/{label}.pkl",
            "source_size": 1,
            "block": 17,
            "timesteps": [1, 2, 3],
            "channels": channels,
            "raw_joint": raw,
            "aggregate_joint": raw.sum(0),
        }, path)
        capture_paths.append(path)
    candidates = {}
    for index, name in enumerate(m.CANDIDATE_NAMES):
        indices = [0, 1] if name == "fisher_low" else [2 + index, 3 + index]
        candidates[name] = {
            "indices": indices,
            "overlaps": {},
            "predicted_damage_sum": 0.0,
            "predicted_damage_fraction": 0.0,
            "magnitude_energy_sum": 0.0,
            "magnitude_energy_fraction": 0.0,
        }
    base_plan = tmp_path / "base.json"
    base_plan.write_text(json.dumps({
        "format_version": 1,
        "model_dir": str(tmp_path),
        "scores": "/primary.pkl",
        "score_file_size": 1,
        "checkpoint_index_total_size": 1,
        "preparation": {"group_size": 2},
        "blocks": {"17": {"channels": channels, "candidates": candidates}},
    }))
    monkeypatch.setattr(
        c, "group_magnitude_energy",
        lambda model_dir, block, chunk_rows: torch.arange(
            1, channels + 1, dtype=torch.float64
        ),
    )
    args = SimpleNamespace(
        capture=capture_paths,
        primary_label="primary",
        block=17,
        screen_fraction=0.2,
        temporal_frequency=0.9,
        risk_lambda=0.25,
        group_size=2,
        base_plan=base_plan,
        model_dir=tmp_path,
        energy_chunk_rows=4,
    )
    plan, diagnostics = c.build_consensus_plan(args)
    consensus = plan["blocks"]["17"]["candidates"]["consensus_fisher"]
    assert consensus["indices"] == [0, 1]
    assert consensus["overlaps"]["fisher_low"] == 2
    assert diagnostics["eligible_count"] == 4
    assert diagnostics["selected_count"] == 2


def test_extra_plan_candidate_cli(tmp_path):
    args = m.parse_args([
        "--plan-file", str(tmp_path / "p.json"),
        "--offload-dir", str(tmp_path / "off"),
        "--candidates", "consensus_fisher",
    ])
    assert args.candidates == ["consensus_fisher"]
