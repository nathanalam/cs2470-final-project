"""The batch benchmark (batch-size sweep, CPU share of latency), the nsys report parser, and the torch-free
parts of the Laya batch path. No torch."""

from __future__ import annotations

import math
import sqlite3
import threading
from typing import override

import pytest

from s1 import nsys, profiling, registry, runner
from s1.benchmarks import batch_sweep, jeval
from s1.config import RunSpec
from s1.launch import modal_app
from s1.launch.base import Resources
from s1.models.backends import laya
from tests.conftest import EchoModel
from tests.test_flops import QWEN3_8B
from tests.test_roofline import _no_gpu, row

# ---- nsys stats CSV (columns as nsys 2026.3 writes them) ----

API_CSV = """\
NOTICE: Existing SQLite export found
"Time (%)","Total Time (ns)","Num Calls","Avg (ns)","Med (ns)","Min (ns)","Max (ns)","StdDev (ns)","Name"
"60.0","6000000","1200","5000.0","4800.0","3000","20000","900.0","cudaLaunchKernel"
"25.0","2500000","10","250000.0","250000.0","200000","300000","1000.0","cudaStreamSynchronize"
"10.0","1000000","20","50000.0","50000.0","40000","60000","100.0","cudaMemcpyAsync"
"5.0","500000","10","50000.0","50000.0","40000","60000","100.0","cudaGraphLaunch_v10000"
"""
KERN_CSV = """\
"Time (%)","Total Time (ns)","Instances","Avg (ns)","Med (ns)","Min (ns)","Max (ns)","StdDev (ns)","Name"
"70.0","3500000","500","7000.0","7000.0","5000","9000","100.0","ampere_bf16_s16816gemm_bf16_128x64"
"30.0","1500000","700","2142.9","2000.0","1000","4000","100.0","vectorized_elementwise_kernel"
"""


def test_nsys_parse_skips_notices_and_reads_counts():
    api = nsys.parse(API_CSV)
    assert api[0] == ("cudaLaunchKernel", 6e6, 1200)
    assert len(api) == 4
    assert nsys.parse(KERN_CSV)[1] == ("vectorized_elementwise_kernel", 1.5e6, 700)
    assert nsys.parse("SKIPPED: no CUDA kernel data\n") == []


def test_nsys_summarize_splits_wall_time_per_decision():
    run = {"batch_nsys_n": 10.0, "batch_nsys_wall_ms": 20.0}
    m = nsys.summarize(nsys.parse(API_CSV), nsys.parse(KERN_CSV), run)
    assert next(iter(m)) == "batch_nsys_cpu_share"
    assert m["batch_nsys_kernel_ms"] == pytest.approx(0.5)  # 5 ms of kernels / 10 decisions
    assert m["batch_nsys_gpu_share"] == pytest.approx(0.25)  # 5 of 20 ms
    assert m["batch_nsys_cpu_share"] == pytest.approx(0.75)
    assert m["batch_nsys_kernels"] == 120
    assert m["batch_nsys_launches"] == 121  # cudaLaunchKernel + cudaGraphLaunch, not memcpy
    assert m["batch_nsys_launch_api_ms"] == pytest.approx(0.65)
    assert m["batch_nsys_sync_ms"] == pytest.approx(0.25)
    assert m["batch_nsys_wall_ms_per_decision"] == 2.0
    with pytest.raises(ValueError, match="no nsys region"):
        nsys.summarize([], [], {})
    assert nsys.top_kernels(nsys.parse(KERN_CSV), top=1) == "70.0% x500 ampere_bf16_s16816gemm_bf16_128x64"


def _graph_db(path, graphs, runtime):
    db = sqlite3.connect(path)
    db.execute(f"CREATE TABLE {nsys.GRAPH_TABLE} (start INTEGER, end INTEGER, graphId INTEGER)")
    db.execute(f"CREATE TABLE {nsys.RUNTIME_TABLE} (start INTEGER, end INTEGER)")
    db.executemany(f"INSERT INTO {nsys.GRAPH_TABLE} VALUES (?, ?, 1)", graphs)
    db.executemany(f"INSERT INTO {nsys.RUNTIME_TABLE} VALUES (?, ?)", runtime)
    db.commit()
    db.close()


def test_nsys_graph_trace_counts_only_replays_inside_the_range(tmp_path):
    f = tmp_path / "r.sqlite"
    # one replay before the capture range (negative time, as nsys reports earlier ones), two inside
    _graph_db(
        f, [(-500, -100), (1_000, 3_000_000), (4_000_000, 6_000_000)], [(900, 1_100), (5_000, 6_000_100)]
    )
    assert nsys.graph_trace(f) == (2, 4_999_000.0)
    empty = tmp_path / "none.sqlite"
    sqlite3.connect(empty).close()
    assert nsys.graph_trace(empty) == (0, 0.0)


def test_nsys_summarize_adds_graph_time_to_kernel_time():
    run = {"batch_nsys_n": 10.0, "batch_nsys_wall_ms": 20.0}
    m = nsys.summarize(nsys.parse(API_CSV), nsys.parse(KERN_CSV), run, graphs=(20, 10e6))
    assert m["batch_nsys_graph_ms"] == pytest.approx(1.0)  # 10 ms of graphs / 10 decisions
    assert m["batch_nsys_graph_launches"] == 2
    assert m["batch_nsys_kernel_ms"] == pytest.approx(1.5)  # 0.5 eager + 1.0 graphs
    assert m["batch_nsys_gpu_share"] == pytest.approx(0.75)
    assert m["batch_nsys_kernels"] == 120  # eager kernels only
    plain = nsys.summarize(nsys.parse(API_CSV), nsys.parse(KERN_CSV), run)
    assert plain["batch_nsys_graph_ms"] == 0 and plain["batch_nsys_kernel_ms"] == pytest.approx(0.5)


def test_nsys_command_lines():
    args = nsys.profile_args("logs/nsys-1-cfg-0")
    assert args[0] == "profile"
    assert "--capture-range=cudaProfilerApi" in args
    assert "--sample=process-tree" in args
    assert "--cuda-graph-trace=node" in args  # else a CUDA graph's kernels are missing from kern_sum
    assert args[-2:] == ("-o", "logs/nsys-1-cfg-0")
    assert "--cpuctxsw=none" in nsys.profile_args("x", "none")
    with pytest.raises(ValueError, match="sample"):
        nsys.profile_args("x", "cpu")
    stats = nsys.stats_args("r.nsys-rep", "r")
    assert stats[0] == "stats" and stats[-1] == "r.nsys-rep"
    assert [stats[i + 1] for i, a in enumerate(stats) if a == "--report"] == list(nsys.REPORTS)


def test_launch_and_sync_names():
    for name in ("cudaLaunchKernel", "cuLaunchKernelEx", "cudaLaunchKernelExC_v11060", "cudaGraphLaunch"):
        assert nsys.is_launch(name)
    assert not nsys.is_launch("cudaMemcpyAsync")
    assert nsys.is_sync("cudaStreamSynchronize") and nsys.is_sync("cudaEventSynchronize")
    assert not nsys.is_sync("cudaLaunchKernel")


def test_modal_plan_passes_results_dir_to_nsys(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('benchmarks = ["batch"]\n[params]\nmodel = "laya.english"\n')
    res = Resources(orchestrator="modal", gpu="L4", gpus=1, cpus=8, mem="28G", time="00:30:00")
    p = modal_app.plan(cfg, res, ["nsys", str(cfg), "--decisions", "16"])
    assert p.s1_args[0] == "nsys"
    assert "--results-dir" in p.s1_args
    assert "--set" not in p.s1_args  # s1 nsys takes no --set


# ---- the benchmark's pure parts ----


def test_batches_wrap_the_pool_without_repeating_rows_inside_a_batch():
    pool = [row(i) for i in range(8)]
    plan = batch_sweep.batches(pool, 4, {"batch_min_decisions": 32, "batch_min_batches": 2})
    assert len(plan) == 8  # ceil(32 / 4)
    assert [r.id for r in plan[0]] == ["r0", "r1", "r2", "r3"]
    assert [r.id for r in plan[2]] == ["r0", "r1", "r2", "r3"]  # wraps
    assert all(len({r.id for r in b}) == 4 for b in plan)
    assert len(batch_sweep.batches(pool, 8, {"batch_min_decisions": 8, "batch_min_batches": 3})) == 3
    with pytest.raises(ValueError, match="over the pool"):
        batch_sweep.batches(pool, 16, {})


def test_trace_split_counts_kernels_and_launch_time():
    events = [
        ("gemm", "kernel", 30.0),
        ("elementwise", "kernel", 10.0),
        ("Memcpy DtoH", "copy", 5.0),
        ("cudaLaunchKernel", "api", 4.0),
        ("cudaLaunchKernel", "api", 4.0),
        ("cudaStreamSynchronize", "api", 50.0),
    ]
    t = batch_sweep.trace_split(events)
    assert t == batch_sweep.Trace(kernel_us=40.0, kernels=2, launch_us=8.0, sync_us=50.0)


def _timed(wall, gpu_ms, rows, tokens, decisions):
    from s1 import flops  # noqa: PLC0415

    arch = flops.arch(QWEN3_8B)
    cost = flops.cost(arch, flops.Forward(rows=rows, tokens=tokens, kept=1, ms=gpu_ms))
    return batch_sweep.Timed(wall, cost, 1, rows * tokens - rows, decisions)


def test_point_metrics_and_cpu_share():
    timed = [_timed(10.0, 4.0, 4, 100, 4), _timed(12.0, 4.0, 4, 100, 4)]
    trace = batch_sweep.Trace(kernel_us=6000.0, kernels=400, launch_us=1000.0, sync_us=0.0)
    m = batch_sweep.point("p_", timed, 4, trace, 2)
    assert m["p_wall_ms"] == 11.0
    assert m["p_ms_per_decision"] == 2.75
    assert m["p_decisions_per_s"] == pytest.approx(8 / 0.022)
    assert m["p_gpu_busy"] == pytest.approx(4 / 11)
    assert m["p_tflops_wall"] == pytest.approx(m["p_tflops"] * 4 / 11)
    assert m["p_padding"] == pytest.approx(0.01)
    assert m["p_kernel_ms"] == 3.0  # 6 ms over 2 traced batches
    assert m["p_kernel_busy"] == pytest.approx(3 / 11)
    assert m["p_cpu_share"] == pytest.approx(8 / 11)
    assert m["p_kernels_per_forward"] == 200
    assert "p_cpu_share" not in batch_sweep.point("p_", timed, 4, None, 0)


def test_headline_uses_the_shortest_length_and_largest_batch_that_ran():
    m = {
        "batch_s128_b1_tflops_wall": 1.0,
        "batch_s128_b1_cpu_share": 0.8,
        "batch_s128_b8_tflops_wall": 6.0,
        "batch_s128_b64_oom": 1.0,
        "batch_s1024_b1_tflops_wall": 3.0,
    }
    h = batch_sweep.headline(m, [1024, 128], [1, 8, 64])
    assert list(h)[:2] == ["batch_b1_cpu_share", "batch_tflops_gain"]
    assert h["batch_b1_cpu_share"] == 0.8
    assert h["batch_tflops_gain"] == 6.0
    assert h["batch_max_size_ran"] == 8
    assert h["batch_b1_tflops_wall"] == 1.0
    assert math.isnan(batch_sweep.headline({}, [128], [1])["batch_tflops_gain"])


# ---- end to end with a fake batched model ----


class FakeBatched:
    """Every batch 'runs' one forward of rows x longest state; the scores are on the host at once."""

    def __init__(self, oom_at: int = 0):
        self.pending: list[dict[str, object]] = []
        self.oom_at, self.calls, self.warmups, self.profiled = oom_at, 0, 0, []

    def profile_info(self):
        return {"config": QWEN3_8B, "head_bytes": 2, "ceilings": {}}

    def take_forwards(self):
        out, self.pending = self.pending, []
        return out

    def decide_batch(self, requests):
        if self.oom_at and len(requests) >= self.oom_at:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        self.calls += 1
        width = max(len(s.split()) for s, _ in requests)
        self.pending.append(
            {"rows": len(requests), "tokens": width, "past": 0, "kept": 1, "cached": False, "ms": 1.0}
        )
        return {"decisions": len(requests), "real_tokens": sum(len(s.split()) for s, _ in requests)}

    def after_warmup(self):
        self.warmups += 1

    def profiler(self, on):
        self.profiled.append(on)


def _run(tmp_path, monkeypatch, model, **params):
    rows = [row(i, state_words=300 + i) for i in range(20)]
    monkeypatch.setattr(jeval, "load_rows", lambda: rows)
    monkeypatch.setattr(profiling, "trace_activity", lambda fn: (fn(), [("k", "kernel", 500.0)])[1])
    registry.MODELS["fake-batched"] = lambda settings: model
    try:
        spec = RunSpec(
            benchmarks=["batch"],
            invariants={"gpu": "NVIDIA L4"},
            params={"model": "fake-batched", "batch_pool": 8, "batch_min_decisions": 8, **params},
            grid={batch_sweep.LENGTHS: [16, 64], batch_sweep.SIZES: [1, 2, 8]},
        )
        return runner.run(spec, results_dir=tmp_path, log=lambda _: None, gpu_sampler=_no_gpu)
    finally:
        registry.MODELS.pop("fake-batched")


def test_benchmark_end_to_end_through_runner(tmp_path, monkeypatch):
    model = FakeBatched()
    rec = _run(tmp_path, monkeypatch, model)
    m = rec.results["batch"]
    assert next(iter(m)) == "batch_b1_cpu_share"
    assert m["batch_s16_b1_batches"] == 8 and m["batch_s16_b8_batches"] == 4  # min_batches = 4
    assert m["batch_s64_b8_tokens"] == 8 * 64
    assert m["batch_s16_b1_kernel_ms"] == pytest.approx(0.25)  # 0.5 ms traced over 2 batches
    assert m["batch_s16_b8_intensity"] > m["batch_s16_b1_intensity"]  # weights shared by more rows
    assert m["batch_tflops_gain"] > 1
    assert model.warmups == 6  # once per point
    assert rec.grid == {batch_sweep.LENGTHS: [16, 64], batch_sweep.SIZES: [1, 2, 8]}


def test_out_of_memory_point_is_recorded_and_the_sweep_goes_on(tmp_path, monkeypatch):
    rec = _run(tmp_path, monkeypatch, FakeBatched(oom_at=8))
    m = rec.results["batch"]
    assert m["batch_s16_b8_oom"] == 1 and m["batch_s64_b8_oom"] == 1
    assert "batch_s16_b8_wall_ms" not in m
    assert m["batch_s64_b2_wall_ms"] > 0
    assert m["batch_max_size_ran"] == 2
    assert "out of memory" in str(rec.meta["batch_s16_b8_oom"])


def test_other_errors_are_not_swallowed(tmp_path, monkeypatch):
    class Broken(FakeBatched):
        @override
        def decide_batch(self, requests):
            raise ValueError("bad question")

    with pytest.raises(ValueError, match="bad question"):
        _run(tmp_path, monkeypatch, Broken())


def test_nsys_mode_runs_only_the_profiled_region(tmp_path, monkeypatch):
    model = FakeBatched()
    rec = _run(tmp_path, monkeypatch, model, batch_nsys=5, batch_warmup=3)
    m = rec.results["batch"]
    assert m["batch_nsys_n"] == 5 and m["batch_nsys_state_tokens"] == 16
    assert m["batch_nsys_wall_ms"] >= 0
    assert model.calls == 8  # 3 warm-up + 5 profiled, no sweep
    assert model.profiled == [True, False]
    assert model.warmups == 1  # after_warmup runs before the region (kev's pending graph captures)


def test_nsys_region_at_a_chosen_grid_length(tmp_path, monkeypatch):
    widths: list[int] = []

    class Widths(FakeBatched):
        @override
        def decide_batch(self, requests):
            widths.extend(len(s.split()) for s, _ in requests)
            return super().decide_batch(requests)

    rec = _run(tmp_path, monkeypatch, Widths(), batch_nsys=2, batch_warmup=1, batch_nsys_state_tokens=64)
    assert rec.results["batch"]["batch_nsys_state_tokens"] == 64
    assert widths and max(widths) <= 64 and min(widths) > 16  # every request cut to 64 words, not 16
    with pytest.raises(ValueError, match="not in"):
        _run(tmp_path, monkeypatch, FakeBatched(), batch_nsys=2, batch_nsys_state_tokens=32)


class FakePrepared(FakeBatched):
    """decide_batch split into a host half and a device half, as semif's."""

    def __init__(self):
        super().__init__()
        self.prepared = 0
        self.log: list[str] = []

    def prepare_batch(self, requests):
        self.prepared += 1
        self.log.append("prep")
        return list(requests)

    def run_batch(self, prepared):
        self.log.append("run")
        return super().decide_batch(prepared)


def test_pretokenized_prepares_every_batch_before_the_point_runs(tmp_path, monkeypatch):
    model = FakePrepared()
    rec = _run(tmp_path, monkeypatch, model, batch_host_prep="pretokenized")
    m = rec.results["batch"]
    assert m["batch_s16_b1_prep_ms"] >= 0 and m["batch_s64_b8_prep_ms"] >= 0
    assert model.prepared == 8 + 4 + 4 + 8 + 4 + 4  # one per batch of each point, never re-prepared
    # each point: all its batches prepared, then warm-up, timed and traced runs (8 + 8 + 2 for B = 1)
    assert model.log[:26] == ["prep"] * 8 + ["run"] * 18
    assert m["batch_s16_b8_decisions_per_s"] > 0


def test_inline_is_the_default_and_records_no_prep_time(tmp_path, monkeypatch):
    model = FakePrepared()
    m = _run(tmp_path, monkeypatch, model).results["batch"]
    assert model.prepared == 0 and "batch_s16_b1_prep_ms" not in m


def test_pretokenized_needs_the_split_methods(tmp_path, monkeypatch):
    with pytest.raises(TypeError, match="prepare_batch"):
        _run(tmp_path, monkeypatch, FakeBatched(), batch_host_prep="pretokenized")
    with pytest.raises(TypeError, match="overlapped needs"):
        _run(tmp_path, monkeypatch, FakeBatched(), batch_host_prep="overlapped")
    with pytest.raises(ValueError, match="batch_host_prep"):
        _run(tmp_path, monkeypatch, FakePrepared(), batch_host_prep="streamed")


class FakePinned(FakePrepared):
    def __init__(self):
        super().__init__()
        self.pinned = 0
        self.threads: set[str] = set()

    @override
    def prepare_batch(self, requests):
        self.threads.add(threading.current_thread().name)
        return super().prepare_batch(requests)

    def pin_batch(self, prepared):
        self.pinned += 1
        return prepared


def test_overlapped_prepares_on_a_thread_and_keeps_prep_in_the_wall(tmp_path, monkeypatch):
    model = FakePinned()
    m = _run(tmp_path, monkeypatch, model, batch_host_prep="overlapped").results["batch"]
    assert model.threads and all(t.startswith("batch-prep") for t in model.threads)
    assert model.pinned == model.prepared
    assert "batch_s16_b1_prep_ms" not in m  # prep is inside wall_ms, not taken out of it
    assert m["batch_s16_b1_prep_wait_ms"] >= 0 and m["batch_s64_b8_prep_wait_ms"] >= 0
    assert m["batch_s16_b8_decisions_per_s"] > 0


def test_overlap_prefetches_the_next_batch_and_wraps():
    order: list[str] = []
    ov = batch_sweep.Overlap(
        [[("a", {})], [("b", {})], [("c", {})]],
        prepare=lambda r: (order.append(f"prep {r[0][0]}"), r[0][0])[1],
        run=lambda p: (order.append(f"run {p}"), {"decisions": 1})[1],
    )
    try:
        for i in (0, 1, 2, 0):
            ov.call(i)
    finally:
        ov.close()
    runs = [o for o in order if o.startswith("run")]
    assert runs == ["run a", "run b", "run c", "run a"]
    assert order.count("prep a") == 2 and order.count("prep b") == 1  # wrapped prefetch of a, b never twice
    assert len(ov.waits_ms) == 4


# ---- batch_check: batched answers vs batch-1 answers ----


class FakeAnswering(FakeBatched):
    """decide answers as EchoModel; answer_batch the same, shifted by `drift` x (position in the batch), so a
    drift of 0 is a correct batched path and a large one a padding bug that hits every row but the first."""

    def __init__(self, drift: float = 0.0, oom_at: int = 0):
        super().__init__()
        self.drift, self.check_oom_at, self.batch_lens = drift, oom_at, []

    def decide(self, state, questions):
        self.pending.append({"rows": 1, "tokens": 1, "past": 0, "kept": 1, "cached": False, "ms": 1.0})
        return EchoModel().decide(state, questions)

    def answer_batch(self, requests):
        if self.check_oom_at and len(requests) >= self.check_oom_at:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        self.batch_lens.append(len(requests))
        self.decide_batch(requests)
        out = []
        for i, (s, q) in enumerate(requests):
            ((key, a),) = EchoModel().decide(s, q).items()
            d = self.drift * i
            if a["type"] == "noul":
                a = {**a, "noul": a["noul"] - d}
            else:
                probs = list(a["probabilities"])
                a = {**a, "probabilities": {o: p - d if o == probs[0] else p + d / (len(probs) - 1)
                                            for o, p in a["probabilities"].items()}}  # fmt: skip
            out.append({key: a})
        return out


def _answers(*probs):
    return [{"q": {"type": "choice", "choice": "a", "probabilities": dict(zip("abc", p, strict=True))}}
            for p in probs]  # fmt: skip


def test_compare_answers_max_mean_and_flips():
    same = batch_sweep.compare_answers("x_", _answers((0.6, 0.3, 0.1)), _answers((0.6, 0.3, 0.1)))
    assert same == {"x_max_diff": 0, "x_mean_diff": 0, "x_flip_share": 0, "x_flips": 0, "x_n": 1}
    m = batch_sweep.compare_answers(
        "x_", _answers((0.6, 0.3, 0.1), (0.5, 0.4, 0.1)), _answers((0.58, 0.32, 0.1), (0.4, 0.5, 0.1))
    )
    assert m["x_max_diff"] == pytest.approx(0.1)
    assert m["x_mean_diff"] == pytest.approx((0.02 + 0.02 + 0 + 0.1 + 0.1 + 0) / 6)
    assert m["x_flips"] == 1 and m["x_flip_share"] == 0.5 and m["x_n"] == 2
    noul = [{"q": {"type": "noul", "noul": 0.55}}]
    assert batch_sweep.compare_answers("x_", noul, [{"q": {"type": "noul", "noul": 0.45}}])["x_flips"] == 1
    with pytest.raises(ValueError, match="keys differ"):
        batch_sweep.compare_answers("x_", noul, [{"other": {"type": "noul", "noul": 0.5}}])
    with pytest.raises(TypeError, match="without probabilities"):
        batch_sweep.answer_probs({"type": "choice", "choice": "a"})


def test_answered_in_batches_fills_the_last_batch_and_keeps_order():
    model = FakeAnswering()
    reqs = batch_sweep.requests([row(i, state_words=3 + i) for i in range(5)])
    got = batch_sweep.answered_in_batches(model, reqs, 2)
    assert model.batch_lens == [2, 2, 2]  # 5 rows: the last batch is row 4 plus row 0 again
    assert got == [model.decide(s, q) for s, q in reqs]
    with pytest.raises(TypeError, match="answer_batch"):
        batch_sweep.answered_in_batches(FakeBatched(), reqs, 2)


def test_check_size_override_then_steady_pick_then_largest():
    assert batch_sweep.check_size({"batch_check_size": 3}, 128, [1, 8]) == 3
    assert batch_sweep.check_size({"batch_sizes_at": "128:4,1024:2"}, 1024, [1]) == 2
    assert batch_sweep.check_size({}, 128, [1, 2, 8]) == 8


def test_batch_check_passes_when_batched_answers_match(tmp_path, monkeypatch):
    model = FakeAnswering()
    m = _run(tmp_path, monkeypatch, model, batch_check=True, batch_check_rows=6).results["batch"]
    assert next(iter(m)) == "batch_b1_cpu_share"  # the headline stays first
    assert m["batch_check_pass"] == 1 and m["batch_check_max_diff"] == 0 and m["batch_check_flips"] == 0
    assert m["batch_check_n"] == 12 and m["batch_check_s16_n"] == 6  # 6 rows x 2 lengths
    assert m["batch_check_s16_batch"] == 8  # the grid's largest size (no steady pick here)
    assert m["batch_s16_b8_wall_ms"] > 0  # the sweep still ran


def test_batch_check_fails_and_counts_flips_on_a_padding_bug(tmp_path, monkeypatch):
    m = _run(tmp_path, monkeypatch, FakeAnswering(drift=0.2), batch_check=True, batch_check_rows=6,
             batch_check_size=4).results["batch"]  # fmt: skip
    assert m["batch_check_pass"] == 0
    assert m["batch_check_s16_batch"] == 4
    assert m["batch_check_max_diff"] == pytest.approx(0.6)  # row 3 of a batch of 4
    assert 0 < m["batch_check_flips"] < m["batch_check_n"]  # rows 2, 3 of a batch flip; row 0 never does


def test_batch_check_halves_a_batch_that_runs_out_of_memory(tmp_path, monkeypatch):
    m = _run(tmp_path, monkeypatch, FakeAnswering(oom_at=4), batch_check=True, batch_check_rows=6,
             batch_check_size=8).results["batch"]  # fmt: skip
    assert m["batch_check_s16_batch"] == 2 and m["batch_check_pass"] == 1


def test_pads_follow_the_batches_answered_in_batches_forms():
    # batches of 2: [10, 7], [4, 9], [6, 10 (row 0 again)]
    assert batch_sweep.pads([10, 7, 4, 9, 6], 2) == [0, 3, 5, 0, 4]


def test_padding_split_separates_rows_that_were_the_longest_of_their_batch():
    rows = [(0.01, False), (0.2, True), (0.3, True), (0.02, False)]
    m = batch_sweep.padding_split("x_", rows, [0, 3, 5, 0])
    assert m["x_unpadded_n"] == 2 and m["x_unpadded_max_diff"] == 0.02 and m["x_unpadded_flips"] == 0
    assert m["x_padded_n"] == 2 and m["x_padded_max_diff"] == 0.3 and m["x_padded_flips"] == 2
    assert m["x_pad_corr"] > 0.9


class FakePadded(FakeAnswering):
    """Rows of prompt lengths 10, 11, 12, 10, ...; the batched answers drift with each row's padding (a
    position bug), so the longest row of a batch matches batch 1."""

    def __init__(self):
        super().__init__()
        self.lens: dict[int, int] = {}

    def prompt_tokens(self, state, questions):
        return [self.lens.setdefault(id(questions), 10 + len(self.lens) % 3)] * len(questions)

    @override
    def answer_batch(self, requests):
        own = [self.prompt_tokens(s, q)[0] for s, q in requests]
        out = []
        for (s, q), n in zip(requests, own, strict=True):
            ((key, a),) = EchoModel().decide(s, q).items()
            d = 0.01 * (max(own) - n)
            probs = list(a["probabilities"])
            a = {**a, "probabilities": {o: p - d if o == probs[0] else p + d / (len(probs) - 1)
                                        for o, p in a["probabilities"].items()}}  # fmt: skip
            out.append({key: a})
        self.batch_lens.append(len(requests))
        return out


def test_batch_check_splits_padded_rows_and_names_the_worst(tmp_path, monkeypatch):
    rec = _run(tmp_path, monkeypatch, FakePadded(), batch_check=True, batch_check_rows=6, batch_check_size=3)
    m = rec.results["batch"]
    assert m["batch_check_s16_unpadded_max_diff"] == 0  # the longest row of each batch matches batch 1
    assert m["batch_check_s16_unpadded_n"] == 2 and m["batch_check_s16_padded_n"] == 4
    assert m["batch_check_s16_padded_max_diff"] == pytest.approx(0.02)
    assert m["batch_check_s16_pad_corr"] == pytest.approx(1.0)
    assert "pad=" in str(rec.meta["batch_check_s64_worst"])


def test_batch_check_is_off_by_default(tmp_path, monkeypatch):
    model = FakeAnswering()
    m = _run(tmp_path, monkeypatch, model).results["batch"]
    assert model.batch_lens == [] and not any(k.startswith("batch_check") for k in m)


def test_benchmark_rejects_models_without_decide_batch():
    with pytest.raises(TypeError, match="decide_batch"):
        batch_sweep.run(object(), {})


# ---- Laya batch path (torch-free parts) ----


def test_padded_width():
    assert laya.padded_width(130, 64) == 192
    assert laya.padded_width(128, 64) == 128
    assert laya.padded_width(7, 1) == 7
    with pytest.raises(ValueError, match="laya_pad_multiple"):
        laya.padded_width(7, 0)


def test_laya_graph_key():
    class T:
        def __init__(self, *shape):
            self.shape = shape

    assert laya.graph_key([T(4, 192), T(4, 192), T(4, 3), T(4, 3), T(4)]) == (4, 192, 3)


def test_laya_modes():
    assert laya.MODES == ("eager", "graphs", "compile", "compile_graphs")


# ---- kernel-time roofline and GPU-metrics sampling (nsys_gpu_metrics) ----


def test_nsys_region_records_work_per_decision(tmp_path, monkeypatch):
    m = _run(tmp_path, monkeypatch, FakeBatched(), batch_nsys=4, batch_warmup=2).results["batch"]
    assert (
        m["batch_nsys_gflop"] > 0 and m["batch_nsys_mb"] > 0
    )  # cost model of the 4 profiled decisions, each


def test_nsys_summarize_kernel_time_roofline():
    run = {"batch_nsys_n": 10.0, "batch_nsys_wall_ms": 20.0, "batch_nsys_gflop": 5.0, "batch_nsys_mb": 100.0}
    m = nsys.summarize(nsys.parse(API_CSV), nsys.parse(KERN_CSV), run)
    assert m["batch_nsys_kernel_ms"] == pytest.approx(0.5)
    assert m["batch_nsys_kernel_tflops"] == pytest.approx(10.0)  # 5 GFLOP in 0.5 ms
    assert m["batch_nsys_kernel_gbs"] == pytest.approx(200.0)  # 100 MB in 0.5 ms
    bare = nsys.summarize(
        nsys.parse(API_CSV), nsys.parse(KERN_CSV), {"batch_nsys_n": 10.0, "batch_nsys_wall_ms": 20.0}
    )
    assert "batch_nsys_kernel_tflops" not in bare and "batch_nsys_kernel_gbs" not in bare


def test_nsys_gpu_metrics_flags_and_settings():
    assert not any(a.startswith("--gpu-metrics") for a in nsys.profile_args("x"))
    args = nsys.profile_args("x", "none", 20_000)
    assert "--gpu-metrics-devices=all" in args and "--gpu-metrics-frequency=20000" in args
    assert args.index("--gpu-metrics-devices=all") < args.index("--capture-range=cudaProfilerApi")
    with pytest.raises(ValueError, match=">= 0"):
        nsys.profile_args("x", "none", -1)
    assert nsys.gpu_metrics_hz({}) == 0
    assert nsys.gpu_metrics_hz({"nsys_gpu_metrics": False, "nsys_gpu_metrics_hz": 5}) == 0
    assert nsys.gpu_metrics_hz({"nsys_gpu_metrics": True}) == nsys.DEFAULT_GPU_METRICS_HZ
    assert nsys.gpu_metrics_hz({"nsys_gpu_metrics": "true", "nsys_gpu_metrics_hz": 2000}) == 2000
    with pytest.raises(ValueError, match="> 0"):
        nsys.gpu_metrics_hz({"nsys_gpu_metrics": True, "nsys_gpu_metrics_hz": 0})
    with pytest.raises(TypeError):
        nsys.gpu_metrics_hz({"nsys_gpu_metrics": True, "nsys_gpu_metrics_hz": True})


def test_nsys_slug():
    assert nsys.slug("DRAM Read Bandwidth [Throughput %]") == "dram_read_bandwidth_throughput"
    assert nsys.slug("SMs Active [Throughput %]") == "sms_active_throughput"


SMS, DRAM_R = "SMs Active [Throughput %]", "DRAM Read Bandwidth [Throughput %]"


def test_summarize_gpu_metrics_means_and_active_samples():
    series = {SMS: {1: 0.0, 2: 80.0, 3: 90.0, 4: 2.0}, DRAM_R: {1: 0.0, 2: 40.0, 3: 60.0, 4: 10.0}}
    m = nsys.summarize_gpu_metrics(series)
    assert m["batch_nsys_gm_samples"] == 4
    assert m["batch_nsys_gm_active_share"] == pytest.approx(0.5)  # 2 of 4 samples above ACTIVE_MIN
    assert m["batch_nsys_gm_dram_read_bandwidth_throughput"] == pytest.approx(27.5)
    assert m["batch_nsys_gm_dram_read_bandwidth_throughput_active"] == pytest.approx(50.0)
    assert m["batch_nsys_gm_sms_active_throughput_active"] == pytest.approx(85.0)
    assert nsys.summarize_gpu_metrics({}) == {}
    no_sm = nsys.summarize_gpu_metrics({DRAM_R: {1: 10.0, 2: 30.0}})  # no SMs Active metric: means only
    assert no_sm["batch_nsys_gm_dram_read_bandwidth_throughput"] == pytest.approx(20.0)
    assert not any(k.endswith("_active") or k.endswith("active_share") for k in no_sm)


def _gm_db(path, samples, runtime=((150, 450),)):
    db = sqlite3.connect(path)
    db.execute(
        f"CREATE TABLE {nsys.METRICS_TABLE} "
        "(rawTimestamp INTEGER, timestamp INTEGER, typeId INTEGER, metricId INTEGER, value INTEGER)"
    )
    db.execute(
        f"CREATE TABLE {nsys.METRIC_NAMES_TABLE} "
        "(typeId INTEGER, sourceId INTEGER, typeName TEXT, metricId INTEGER, metricName TEXT)"
    )
    db.execute(f"CREATE TABLE {nsys.RUNTIME_TABLE} (start INTEGER, end INTEGER)")
    db.executemany(
        f"INSERT INTO {nsys.METRIC_NAMES_TABLE} VALUES (?, 0, 'GH100', ?, ?)", [(7, 1, SMS), (7, 2, DRAM_R)]
    )
    db.executemany(
        f"INSERT INTO {nsys.METRICS_TABLE} VALUES (?, ?, 7, ?, ?)",
        [(ts, ts, mid, v) for ts, mid, v in samples],
    )
    db.executemany(f"INSERT INTO {nsys.RUNTIME_TABLE} VALUES (?, ?)", runtime)
    db.commit()
    db.close()


def test_nsys_gpu_metrics_reads_the_export_inside_the_range(tmp_path):
    f = tmp_path / "r.sqlite"
    # t=100 is before the capture range and t=500 after it: both dropped
    samples = [
        (100, 1, 99),
        (100, 2, 99),
        (200, 1, 80),
        (200, 2, 40),
        (300, 1, 0),
        (300, 2, 0),
        (400, 1, 90),
        (400, 2, 60),
        (500, 1, 99),
        (500, 2, 99),
    ]
    _gm_db(f, samples)
    m, names = nsys.gpu_metrics(f)
    assert names == f"{DRAM_R}; {SMS}"
    assert m["batch_nsys_gm_samples"] == 3
    assert m["batch_nsys_gm_dram_read_bandwidth_throughput"] == pytest.approx(100 / 3)
    assert m["batch_nsys_gm_dram_read_bandwidth_throughput_active"] == pytest.approx(50.0)
    empty = tmp_path / "none.sqlite"
    sqlite3.connect(empty).close()
    assert nsys.gpu_metrics(empty) == ({}, "")


def test_nsys_gpu_metrics_clocks_in_hz_read_as_mhz():
    assert nsys._unit("GPC Clock Frequency [MHz]", 1_798_059_784.8) == pytest.approx(1798.06, abs=0.01)
    assert nsys._unit("GPC Clock Frequency [MHz]", 1755.0) == 1755.0  # already MHz
    assert nsys._unit("DRAM Read Bandwidth [Throughput %]", 2e6) == 2e6  # other units untouched


def test_nsys_warmup_offset_profiles_rows_the_warmup_never_saw(tmp_path, monkeypatch):
    seen: list[int] = []
    build = batch_sweep.requests

    def tracking(rows):
        seen.extend(id(r) for r in rows)  # which pool row each batch-1 decision answers
        return build(rows)

    monkeypatch.setattr(batch_sweep, "requests", tracking)
    _run(tmp_path, monkeypatch, FakeBatched(), batch_nsys=3, batch_warmup=3, batch_nsys_warmup_offset=4)
    warm, profiled = seen[:3], seen[3:]
    assert len(profiled) == 3 and not set(warm) & set(profiled)  # cold shapes in the profiled region
    seen.clear()
    _run(tmp_path, monkeypatch, FakeBatched(), batch_nsys=3, batch_warmup=3)
    assert seen[:3] == seen[3:]  # default: the profiled rows were the warm-up rows
