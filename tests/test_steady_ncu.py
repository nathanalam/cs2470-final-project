"""steady_ncu: Nsight Compute counters at the steady-state batch (the benchmark with a fake batched model, the
ncu sampling flags it uses, and `ncu.summarize_steady`). No torch, no GPU."""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import pytest

from s1 import config, ncu, registry, runner, steady_state
from s1.benchmarks import batch_sweep, jeval, steady_ncu
from s1.config import RunSpec
from tests.test_batch_sweep import FakeBatched
from tests.test_roofline import _no_gpu, row

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("ncu_steady_*.toml"))


# ---- ncu sampling: a window in the middle of a forward, with the tensor-pipe metric ----


def test_launch_skip_and_lean_pipe_settings():
    s = ncu.sampling({"ncu_launch_count": 600, "ncu_launch_skip": 300, "ncu_metrics": "lean_pipe"})
    assert s == ncu.Sampling(launch_count=600, lean=True, launch_skip=300, pipe=True)
    assert s.sampled and s.metrics == "lean_pipe"
    assert ncu.Sampling(launch_skip=1).sampled  # a skipped prefix also undercounts totals
    assert ncu.sampling({"ncu_metrics": "lean"}).metrics == "lean"
    with pytest.raises(ValueError, match=">= 0"):
        ncu.sampling({"ncu_launch_skip": -5})


def test_args_with_launch_skip_and_pipe_metric():
    a = list(ncu.args("none", ncu.Sampling(launch_count=600, launch_skip=300, lean=True, pipe=True)))
    metrics = a[a.index("--metrics") + 1].split(",")
    assert metrics == list(ncu.METRICS_PIPE) and ncu.PIPE_PCT in metrics
    assert not any("sass" in m for m in metrics)  # no instrumented SASS counts: replay stays cheap
    assert a[a.index("--launch-skip") + 1] == "300" and a[a.index("--launch-count") + 1] == "600"
    assert "--launch-skip" not in ncu.args("none", ncu.Sampling(launch_count=5))


def test_parse_named_keeps_the_pipe_metric():
    header = ["ID", "Kernel Name", ncu.TIME, ncu.PIPE_PCT]
    text = "\n".join(
        ",".join(f'"{v}"' for v in r) for r in (header, ["", "", "ns", "%"], ["0", "gemm", "10", "42.5"])
    )
    ((name, k),) = ncu.parse_named(text)
    assert name == "gemm" and k[ncu.PIPE_PCT] == 42.5


# ---- summarize_steady ----


def _kernel(name, ns, flop, dram, sm, dram_pct, pipe=None):  # noqa: PLR0917
    k = {
        ncu.TIME: ns,
        ncu.TENSOR[0]: flop,
        "dram__bytes_read.sum": dram,
        ncu.SM_PCT: sm,
        ncu.DRAM_PCT: dram_pct,
    }
    return (name, k if pipe is None else k | {ncu.PIPE_PCT: pipe})


H100 = {"steady_ncu_peak_tflops": 989.0, "steady_ncu_peak_gbs": 3350.0}


def test_summarize_steady_intensity_speed_of_light_and_ridge():
    kernels = [
        _kernel("nvjet_hsh_gemm", 3000.0, 1.5e9, 3e6, 80.0, 20.0, pipe=70.0),  # 500 TFLOP/s, 500 FLOP/B
        _kernel("vectorized_elementwise_kernel", 1000.0, 0.0, 2e6, 10.0, 60.0, pipe=0.0),
    ]
    m = ncu.summarize_steady(kernels, H100, sampled=True)
    assert next(iter(m)) == "steady_ncu_intensity"  # the headline
    assert m["steady_ncu_intensity"] == pytest.approx(1.5e9 / 5e6)  # 300 FLOP/B over the whole window
    assert m["steady_ncu_tflops"] == pytest.approx(1.5e9 / 4000 / 1e3)  # 375 TFLOP/s
    assert m["steady_ncu_dram_gbs"] == pytest.approx(5e6 / 4000)  # 1250 GB/s
    assert m["steady_ncu_sm_pct"] == pytest.approx((80 * 3 + 10) / 4)  # time-weighted
    assert m["steady_ncu_dram_pct"] == pytest.approx((20 * 3 + 60) / 4)
    assert m["steady_ncu_tensor_pct"] == pytest.approx(70 * 3 / 4)
    assert m["steady_ncu_sm_bound_share"] == pytest.approx(0.75)
    assert m["steady_ncu_ridge"] == pytest.approx(989e3 / 3350)
    assert m["steady_ncu_intensity_over_ridge"] == pytest.approx(300 / (989e3 / 3350))
    assert m["steady_ncu_flop_peak_pct"] == pytest.approx(100 * 375 / 989)
    assert m["steady_ncu_bw_peak_pct"] == pytest.approx(100 * 1250 / 3350)
    assert m["steady_ncu_gemm_share"] == pytest.approx(0.75) and m["steady_ncu_gemm_tensor_pct"] == 70
    assert m["steady_ncu_sampled"] == 1.0 and m["steady_ncu_kernels"] == 2


def test_summarize_steady_without_pipe_metric_or_peaks():
    m = ncu.summarize_steady([("spin", {ncu.TIME: 5.0}), _kernel("gemm", 10.0, 1e4, 10.0, 50.0, 5.0)], {})
    assert "steady_ncu_tensor_pct" not in m and "steady_ncu_gemm_tensor_pct" not in m  # absent, never nan
    assert m["steady_ncu_kernels"] == 1  # the marker is not a forward kernel
    assert math.isnan(m["steady_ncu_ridge"]) and "steady_ncu_sampled" not in m
    with pytest.raises(ValueError, match="no profiled kernels"):
        ncu.summarize_steady([], {})


# ---- the benchmark with a fake batched model ----


def _run(tmp_path, monkeypatch, model, sizes=(4,), **params):
    rows = [row(i, state_words=300 + i) for i in range(40)]
    monkeypatch.setattr(jeval, "load_rows", lambda: rows)
    registry.MODELS["fake-batched"] = lambda settings: model
    try:
        spec = RunSpec(
            benchmarks=["steady_ncu"],
            invariants={"gpu": "NVIDIA H100 80GB HBM3"},
            params={"model": "fake-batched", **params},
            grid={batch_sweep.LENGTHS: [16, 64], batch_sweep.SIZES: list(sizes)},
        )
        return runner.run(spec, results_dir=tmp_path, log=lambda _: None, gpu_sampler=_no_gpu)
    finally:
        registry.MODELS.pop("fake-batched")


def test_benchmark_warms_times_then_profiles_the_steady_batch(tmp_path, monkeypatch):
    model = FakeBatched()
    rec = _run(tmp_path, monkeypatch, model, steady_ncu_state_tokens=64, steady_ncu_batches=2, batch_warmup=3)
    m = rec.results["steady_ncu"]
    assert m["steady_ncu_state_tokens"] == 64 and m["steady_ncu_batch"] == 4 and m["steady_ncu_batches"] == 2
    assert model.calls == 2 * (3 + 1 + 1)  # warm-up passes, one timed pass, one profiled pass
    assert model.profiled == [True, False] and model.warmups == 1
    assert m["steady_ncu_model_intensity"] == pytest.approx(
        m["steady_ncu_model_gflop"] * 1e3 / m["steady_ncu_model_mb"]
    )
    assert (m["steady_ncu_peak_tflops"], m["steady_ncu_peak_gbs"]) == (989.0, 3350.0)


def test_benchmark_defaults_to_the_shortest_length_and_one_batch(tmp_path, monkeypatch):
    m = _run(tmp_path, monkeypatch, FakeBatched()).results["steady_ncu"]
    assert m["steady_ncu_state_tokens"] == 16 and m["steady_ncu_batches"] == 1


def test_benchmark_refuses_several_sizes_and_unknown_lengths(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="one batch per length"):
        _run(tmp_path, monkeypatch, FakeBatched(), sizes=(2, 4))
    with pytest.raises(ValueError, match="not in"):
        _run(tmp_path, monkeypatch, FakeBatched(), steady_ncu_state_tokens=32)


def test_steady_pick_is_the_batch_profiled():
    settings = {steady_state.SIZES_AT: "128:4,1024:16", "steady_bracket": False}
    assert steady_ncu.steady_batch(settings, 1024, [16]) == 16
    with pytest.raises(ValueError, match="bracket"):
        steady_ncu.steady_batch(settings | {"steady_bracket": True}, 1024, [8, 16, 32])


# ---- the configs ----


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_configs_profile_one_length_per_run_at_the_steady_batch(path):
    raw = tomllib.loads(path.read_text())
    assert raw["benchmarks"] == ["steady_ncu"]
    assert raw["grid"]["batch_sizes"] == ["steady"]
    assert raw["invariants"]["gpu_metrics"] == "detailed"
    for spec in config.load(path):
        settings = spec.invariants | spec.params
        assert int(settings["steady_ncu_state_tokens"]) in [int(v) for v in spec.grid["batch_state_tokens"]]
        s = ncu.sampling(settings)
        assert s.sampled and s.metrics == "lean_pipe" and s.launch_count <= 800  # bounded replay cost


def test_there_are_steady_configs():
    assert CONFIGS


GPU_NAMES = {"H100": "NVIDIA H100 80GB HBM3", "L4": "NVIDIA L4"}


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_config_pair_has_a_table_batch(path):
    """B* resolves from the table (no formula) for every model x GPU x length the config runs."""
    gpus = tomllib.loads(path.read_text())["launch"]["gpu"]
    for spec in config.load(path):
        for gpu in gpus:
            params, grid = dict(spec.params), {k: list(v) for k, v in spec.grid.items()}
            res = steady_state.resolve(
                RunSpec(spec.invariants, params, spec.benchmarks, grid), GPU_NAMES[gpu]
            )
            res.apply(params, grid)
            at = steady_state.parse_sizes_at(str(params[steady_state.SIZES_AT]))
            assert int(params["steady_ncu_state_tokens"]) in at and params["steady_source"] == "table"
