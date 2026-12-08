"""The steady-state table (src/s1/steady_state.py): every entry recomputed from its records, the lookup and
its setup matching, the opt-in formula, and the runner / batch benchmark wiring."""

import math
import re
from pathlib import Path
from typing import override

import pytest

from s1 import registry, report_batch, report_steady, runner, steady_state
from s1.benchmarks import batch_sweep, jeval
from s1.config import RunSpec
from s1.models.catalog import CATALOG
from s1.record import RESULTS_DIR, RunRecord, Scalar, load_all
from s1.registry import Settings
from s1.steady_state import PLATEAU, REACHED, TABLE, SteadyStateError, gpu_key, lookup, resolve
from tests.test_batch_sweep import FakeBatched
from tests.test_roofline import _no_gpu, row

DOC = Path(__file__).resolve().parents[1] / "docs" / "steady_state_batch.md"
BACKENDS_DIR = Path(steady_state.__file__).parent / "models" / "backends"


def _load(run_id: str) -> RunRecord:
    return RunRecord.load(RESULTS_DIR / f"{run_id}.json")


def _spec(model: str, *, grid: dict[str, list[Scalar]] | None = None, **params: Scalar) -> RunSpec:
    return RunSpec(
        invariants={"gpu": "auto"},
        params={"model": model, **params},
        benchmarks=["batch"],
        grid=grid if grid is not None else {"batch_state_tokens": [128, 1024], "batch_sizes": ["steady"]},
    )


# ---------------------------------------------------------------- the table matches its evidence

BATCH = [e for e in TABLE if e.knob == "batch"]
CONC = [e for e in TABLE if e.knob == "concurrency"]


@pytest.mark.parametrize("e", BATCH, ids=lambda e: f"{e.model}-{e.gpu}-{dict(e.variant)}")
def test_batch_entry_recomputes_from_its_record(e):
    (run,) = e.runs
    rec = _load(run)
    assert str(rec.params["model"]) == e.model
    assert gpu_key(str(rec.invariants["gpu"])) == e.gpu
    for k, v in e.variant.items():  # the record ran the setup the entry claims
        assert str(rec.params.get(k, steady_state.VARIANT_DEFAULTS[k])) == str(v)
    s = report_batch.series_of(rec)
    assert s is not None
    for n, b in e.at.items():
        st = report_steady.steady(s.grid[n], n)
        assert st is not None
        if e.status[n] == REACHED:
            assert st.b_star == b, (n, st)
        else:
            assert e.status[n] == PLATEAU and st.b_star is None and st.plateau == b, (n, st)


@pytest.mark.parametrize("e", CONC, ids=lambda e: e.gpu)
def test_concurrency_entry_recomputes_from_its_records(e):
    curves = report_steady.openjev_curves([_load(r) for r in e.runs])
    (cv,) = curves
    assert gpu_key(cv.gpu) == e.gpu
    assert cv.steady is not None and cv.steady.concurrency == e.at[0]
    assert {p.run_id for p in cv.points} == set(e.runs)


def test_entries_name_real_models_that_can_batch():
    specs = {s.name: s for s in CATALOG}
    for e in TABLE:
        spec = specs[e.model]
        assert spec.backend is not None
        if e.knob == "concurrency":
            assert spec.backend in steady_state.SERVER_BATCHED
        else:
            src = (BACKENDS_DIR / f"{spec.backend}.py").read_text()
            assert "def decide_batch" in src, e.model
        assert e.gpu in steady_state.GPUS
        assert set(e.at) == set(e.status)


def test_no_batch_models_have_no_decide_batch():
    for prefix in steady_state.NO_BATCH:
        spec = next(s for s in CATALOG if s.name.startswith(prefix))
        assert "def decide_batch" not in (BACKENDS_DIR / f"{spec.backend}.py").read_text()


def test_every_recorded_gpu_has_a_key():
    names = {str(r.invariants.get("gpu")) for r in load_all()} - {"cpu", "None", "test", "auto"}
    for name in names:
        assert gpu_key(name) in steady_state.GPUS
    assert gpu_key("NVIDIA A100-SXM4-80GB") != gpu_key("NVIDIA A100 80GB PCIe")
    assert gpu_key("NVIDIA L40S") == "L40S" and gpu_key("NVIDIA L4") == "L4"
    assert gpu_key("NVIDIA A10G,NVIDIA A10G") == "A10G"
    with pytest.raises(SteadyStateError):
        gpu_key("NVIDIA L4,NVIDIA H100 80GB HBM3")
    with pytest.raises(SteadyStateError):
        gpu_key("cpu")


def test_doc_embeds_the_current_tables():
    text = DOC.read_text()
    assert steady_state.summary_table() in text and steady_state.markdown_table() in text
    assert steady_state.vl_markdown_table() in text
    assert steady_state.long_markdown_table() in text


# ---------------------------------------------------------------- lookup


def test_lookup_prefers_reached_and_respects_explicit_setup():
    e = lookup("lfm2-8b-a1b.zeroshot", "H100", {})
    assert e is not None and e.variant["batch_host_prep"] == "overlapped" and e.at == {128: 32, 1024: 16}
    pretok = lookup("lfm2-8b-a1b.zeroshot", "H100", {"batch_host_prep": "pretokenized"})
    assert pretok is not None and pretok.runs == ("20261119-230040-acb6fcff",)
    inline = lookup("lfm2-8b-a1b.zeroshot", "H100", {"batch_host_prep": "inline"})
    assert inline is not None and set(inline.status.values()) == {PLATEAU}
    assert lookup("lfm2-8b-a1b.zeroshot", "H100", {"semif_experts_implementation": "eager"}) is None
    assert lookup("qwen3-8b.zeroshot", "L40S", {}) is None
    graphs = lookup("laya.english", "L4", {"laya_mode": "graphs"})
    assert graphs is not None and graphs.at == {128: 4, 1024: 4}


def test_nearest_length_within_a_factor_of_two():
    e = lookup("qwen3-8b.zeroshot", "L4", {})
    assert e is not None
    assert steady_state.nearest(e, 64) == 128 and steady_state.nearest(e, 256) == 128
    assert steady_state.nearest(e, 512) == 1024 and steady_state.nearest(e, 2048) == 1024
    assert steady_state.nearest(e, 4096) is None and steady_state.nearest(e, 32) is None


def test_long_entries_are_picked_per_length():
    short = lookup("qwen3-8b.zeroshot", "H100", {})
    assert short is not None and set(short.at) == {128, 1024}  # no length: the short table only
    long = lookup("qwen3-8b.zeroshot", "H100", {}, length=16384)
    assert long is not None and long.at == {16384: 1} and long.runs == ("20261208-224624-e62dff70",)
    near = lookup("qwen3-8b.zeroshot", "H100", {}, length=12000)  # within 2x of 8192 and 16384
    assert near is not None and steady_state.nearest(near, 12000) in (8192, 16384)
    assert lookup("qwen3-8b.zeroshot", "H100", {}, length=65536) is None


# ---------------------------------------------------------------- resolve


def test_resolve_mixes_short_and_long_entries():
    grid: dict[str, list[Scalar]] = {"batch_state_tokens": [128, 16384], "batch_sizes": ["steady"]}
    out = resolve(_spec("qwen3-8b.zeroshot", grid=grid), "NVIDIA H100 80GB HBM3")
    assert out.params["batch_sizes_at"] == "128:4,16384:1" and out.grid == {"batch_sizes": [1, 4]}
    assert out.params["steady_runs"] == "20261109-211259-b63a8b3e,20261208-224624-e62dff70"
    assert out.params["steady_status"] == "128:reached,16384:reached"


def test_resolve_refuses_entries_measured_with_different_setups():
    # lfm2 on the L4: the 1024 entry ran inline prep, the 4096 entry overlapped
    grid: dict[str, list[Scalar]] = {"batch_state_tokens": [1024, 4096], "batch_sizes": ["steady"]}
    with pytest.raises(SteadyStateError, match="different batch_host_prep"):
        resolve(_spec("lfm2-8b-a1b.zeroshot", grid=grid), "NVIDIA L4")
    with pytest.raises(SteadyStateError, match="no measured steady-state batch"):
        resolve(_spec("lfm2-8b-a1b.zeroshot", grid=grid, batch_host_prep="inline"), "NVIDIA L4")


def test_resolve_table_pick_and_record_fields():
    out = resolve(_spec("lfm2-8b-a1b.zeroshot"), "NVIDIA H100 80GB HBM3")
    assert not out.pending
    assert out.grid == {"batch_sizes": [16, 32]}
    p = out.params
    assert p["batch_sizes_at"] == "128:32,1024:16" and p["steady_bracket"] is False
    assert p["batch_host_prep"] == "overlapped"  # the entry's setup is applied
    assert "semif_experts_implementation" not in p  # defaults are not written
    assert p["steady_source"] == "table" and p["steady_status"] == "128:reached,1024:reached"
    assert p["steady_runs"] == "20261122-175440-dc068906" and p["steady_gpu"] == "H100"
    assert p["steady_rule"] == steady_state.RULE and p["steady_policy"] == "table"


def test_resolve_bracket_runs_half_pick_and_double():
    grid: dict[str, list[Scalar]] = {"batch_state_tokens": [128], "batch_sizes": ["steady-bracket"]}
    out = resolve(_spec("qwen3-8b.zeroshot", grid=grid), "NVIDIA L4")
    assert out.grid == {"batch_sizes": [1, 2, 4]} and out.params["steady_bracket"] is True
    assert steady_state.sizes_for(out.params, 128, [1, 2, 4]) == [1, 2, 4]
    assert steady_state.sizes_for({}, 128, [1, 2]) == [1, 2]


def test_resolve_without_steady_changes_nothing():
    out = resolve(_spec("qwen3-8b.zeroshot", grid={"batch_sizes": [1, 2]}), "NVIDIA L4")
    assert out.params == {} and out.grid == {} and not out.pending


def test_missing_pair_fails_by_default_and_waits_for_the_model_when_opted_in():
    with pytest.raises(SteadyStateError, match=r"no measured steady-state batch.*L40S"):
        resolve(_spec("qwen3-8b.zeroshot"), "NVIDIA L40S")
    with pytest.raises(SteadyStateError, match="no measured"):  # an explicit setup no entry was measured with
        resolve(_spec("lfm2-8b-a1b.zeroshot", semif_experts_implementation="eager"), "NVIDIA H100 80GB HBM3")
    opted = resolve(_spec("qwen3-8b.zeroshot", steady_policy="table+formula"), "NVIDIA L40S")
    assert opted.pending and opted.params == {}


def test_table_wins_over_the_formula_even_when_opted_in():
    out = resolve(_spec("qwen3-8b.zeroshot", steady_policy="table+formula"), "NVIDIA L4", FakeBatched())
    assert out.params["batch_sizes_at"] == "128:2,1024:1" and out.params["steady_source"] == "table"


def test_formula_after_load_is_marked_predicted():
    spec = _spec("qwen3-8b.zeroshot", steady_policy="table+formula")
    out = resolve(spec, "NVIDIA L40S", FakeBatched())
    at = steady_state.parse_sizes_at(str(out.params["batch_sizes_at"]))
    assert at == {128: 8, 1024: 2}  # the design doc's L40S dense 8-9B default
    assert out.params["steady_source"] == "formula"
    assert out.params["steady_status"] == "128:predicted,1024:predicted"


def test_concurrency_only_for_server_batched_backends():
    spec = RunSpec({"gpu": "auto"}, {"model": "openjev", "jeval_concurrency": "steady"}, ["jeval"], {})
    out = resolve(spec, "NVIDIA B200")
    assert out.params["jeval_concurrency"] == 8 and out.params["steady_status"] == "0:reached"
    semif = RunSpec({}, {"model": "qwen3-8b.zeroshot", "jeval_concurrency": "steady"}, ["jeval"], {})
    with pytest.raises(SteadyStateError, match="server-batched"):
        resolve(semif, "NVIDIA L4")
    with pytest.raises(SteadyStateError, match="no measured steady-state concurrency"):
        resolve(spec, "NVIDIA L4")


@pytest.mark.parametrize(
    ("grid", "params", "match"),
    [
        ({"batch_state_tokens": [128], "batch_sizes": ["steady", 4]}, {}, "alone"),
        ({"batch_sizes": ["steady"]}, {}, "batch_state_tokens"),
        (
            {"batch_state_tokens": [128], "batch_sizes": ["steady"]},
            {"steady_policy": "guess"},
            "steady_policy",
        ),
        ({}, {"jeval_concurrency": "auto"}, "integer or"),
    ],
)
def test_malformed_requests(grid, params, match):
    with pytest.raises(SteadyStateError, match=match):
        resolve(_spec("qwen3-8b.zeroshot", grid=grid, **params), "NVIDIA L4")


def test_no_batch_models_refuse_steady():
    with pytest.raises(SteadyStateError, match="no batched path"):
        resolve(_spec("elephant-1"), "NVIDIA L4")
    with pytest.raises(SteadyStateError, match="no measured"):  # d1 batches (#18) but has no entry yet
        resolve(_spec("d1-3b.eager"), "NVIDIA L4")


# ---------------------------------------------------------------- formula


def test_formula_properties():
    for gpu in steady_state.GPUS:
        for active in (1.5e9, 3.5e9, 8e9, 27e9):
            picks = [
                steady_state.formula(gpu, n, active_params=active, weights_gb=10) for n in (64, 128, 1024)
            ]
            assert all(b >= 1 and b & (b - 1) == 0 for b in picks)
            assert picks == sorted(picks, reverse=True)
            small = steady_state.formula(gpu, 128, active_params=active / 4, weights_gb=10)
            assert small >= picks[1]
    assert steady_state.formula("L4", 1024, active_params=1.5e9, weights_gb=21) == 1  # memory cap
    assert steady_state.bracket(1) == [1, 2] and steady_state.bracket(8) == [4, 8, 16]


def test_formula_backtest_against_measured_series():
    """The opt-in formula reaches >= 70% of the throughput at the measured pick on every non-Laya entry
    (43 of 60 series are >= 95%). The design doc's back-test (31 of 36, worst 82%) predates the 2026-12-08
    rule, under which a pick must be within 5% of the fastest batch: smaller picks are faster, and the formula
    does not model the padded-batch penalty at long states (worst 72%, LFM2 on the H100 at 16,384 tokens).
    Picks beyond the largest batch that ran are clamped to it."""
    weights = {s.name: s.weights_gb or 0.0 for s in CATALOG}
    worst = math.inf
    for e in BATCH:
        if e.model.startswith("laya"):
            continue
        s = report_batch.series_of(_load(e.runs[0]))
        assert s is not None
        for n, ref in e.at.items():
            pts = s.grid[n]
            ran = max(b for b, m in pts.items() if m.get("oom", 0) == 0)
            active = pts[ref]["gflop"] / pts[ref]["tokens"] / 2 * 1e9
            b = min(steady_state.formula(e.gpu, n, active_params=active, weights_gb=weights[e.model]), ran)
            assert pts[b].get("oom", 0) == 0
            worst = min(worst, pts[b]["decisions_per_s"] / pts[ref]["decisions_per_s"])
    assert worst >= 0.7


# ---------------------------------------------------------------- runner and benchmark wiring


def _run(
    tmp_path, monkeypatch, model, *, gpu="NVIDIA L4", name="qwen3-8b.zeroshot", sizes="steady", **params
):
    rows = [row(i, state_words=300 + i) for i in range(20)]
    monkeypatch.setattr(jeval, "load_rows", lambda: rows)
    monkeypatch.setattr(runner, "detect_gpu", lambda: gpu)
    from s1 import profiling  # noqa: PLC0415

    monkeypatch.setattr(profiling, "trace_activity", lambda fn: (fn(), [("k", "kernel", 500.0)])[1])
    monkeypatch.setitem(registry.MODELS, name, lambda settings: model)
    spec = RunSpec(
        benchmarks=["batch"],
        invariants={"gpu": "auto"},
        params={"model": name, "batch_pool": 16, "batch_min_decisions": 8, **params},
        grid={batch_sweep.LENGTHS: [64, 128], batch_sweep.SIZES: [sizes]},
    )
    return runner.run(spec, results_dir=tmp_path, log=lambda _: None, gpu_sampler=_no_gpu)


def test_runner_runs_only_the_steady_point(tmp_path, monkeypatch):
    rec = _run(tmp_path, monkeypatch, FakeBatched())
    m = rec.results["batch"]
    assert rec.params["batch_sizes_at"] == "64:2,128:2" and rec.grid[batch_sweep.SIZES] == [2]
    assert rec.params["steady_runs"] == "20261109-231713-a38ec98c"
    assert {int(h[2]) for k in m if (h := re.match(r"batch_s(\d+)_b(\d+)_", k))} == {2}
    assert "batch_s64_b2_peak_mb" not in m  # no CUDA under the fake


def test_runner_fails_before_loading_the_model(tmp_path, monkeypatch):
    def boom(settings):
        raise AssertionError("model must not load")

    monkeypatch.setattr(runner, "detect_gpu", lambda: "NVIDIA L40S")
    monkeypatch.setitem(registry.MODELS, "qwen3-8b.zeroshot", boom)
    spec = RunSpec(
        {"gpu": "auto"},
        {"model": "qwen3-8b.zeroshot"},
        ["batch"],
        {batch_sweep.LENGTHS: [128], batch_sweep.SIZES: ["steady"]},
    )
    with pytest.raises(SteadyStateError, match="L40S"):
        runner.run(spec, results_dir=tmp_path, log=lambda _: None, gpu_sampler=_no_gpu)


def test_runner_formula_after_load(tmp_path, monkeypatch):
    rec = _run(tmp_path, monkeypatch, FakeBatched(), gpu="NVIDIA L40S", steady_policy="table+formula")
    at = steady_state.parse_sizes_at(str(rec.params["batch_sizes_at"]))
    assert rec.params["steady_source"] == "formula"
    assert all(f"batch_s{n}_b{b}_wall_ms" in rec.results["batch"] for n, b in at.items())


def test_steady_pick_that_runs_out_of_memory_is_halved(tmp_path, monkeypatch):
    rec = _run(tmp_path, monkeypatch, FakeBatched(oom_at=2))  # the L4 pick is 2 at both lengths
    m = rec.results["batch"]
    for n in (64, 128):
        assert m[f"batch_s{n}_b2_oom"] == 1 and m[f"batch_s{n}_steady_fallback"] == 1
        assert m[f"batch_s{n}_b1_wall_ms"] > 0
    assert "B=2 out of memory; ran B=1" in str(rec.meta["batch_s64_steady_fallback"])


def test_nothing_fits_records_zero(tmp_path, monkeypatch):
    m = _run(tmp_path, monkeypatch, FakeBatched(oom_at=1)).results["batch"]
    assert m["batch_s64_steady_fallback"] == 0 and m["batch_s64_b1_oom"] == 1


def test_bracket_and_explicit_sweeps_keep_the_oom_point(tmp_path, monkeypatch):
    m = _run(tmp_path, monkeypatch, FakeBatched(oom_at=4), sizes="steady-bracket").results["batch"]
    assert m["batch_s64_b4_oom"] == 1 and "batch_s64_steady_fallback" not in m
    assert m["batch_s64_b2_wall_ms"] > 0 and m["batch_s64_b1_wall_ms"] > 0
    assert not steady_state.halves_on_oom({})
    assert steady_state.fallback_sizes(16) == [8, 4, 2, 1] and steady_state.fallback_sizes(1) == []


# ---------------------------------------------------------------- vl_batch (d1-3B)

VL = [e for e in TABLE if e.knob == "vl_batch"]


@pytest.mark.parametrize("e", VL, ids=lambda e: f"{e.gpu}-{e.arm}")
def test_vl_entry_recomputes_from_its_record(e):
    from s1.benchmarks import vl_batch  # noqa: PLC0415

    (run,) = e.runs
    rec = _load(run)
    m = rec.results["vl_batch"]
    assert str(rec.params["model"]) == e.model and gpu_key(str(rec.invariants["gpu"])) == e.gpu
    sizes = [int(b) for b in rec.grid["vl_batch_sizes"]]
    for px, b in e.at.items():
        series = f"vl_batch_{e.arm}_p{px}_"
        assert vl_batch.steady_state(m, series, sizes) == b == m[f"{series}bstar"]
        assert (m[f"{series}bstar_busy"] == 1.0) == (e.status[px] == REACHED)
        if e.status[px] == REACHED:  # the same rule as report_steady.steady
            pts = {
                s: {
                    k.removeprefix(f"{series}b{s}_"): v
                    for k, v in m.items()
                    if k.startswith(f"{series}b{s}_")
                }
                for s in sizes
            }
            st = report_steady.steady(pts, px)
            assert st is not None and st.b_star == b


def _vl_spec(**params: Scalar) -> RunSpec:
    grid: dict[str, list[Scalar]] = {"vl_batch_image_px": [384, 1024], "vl_batch_sizes": ["steady"]}
    return RunSpec({"gpu": "auto"}, {"model": "d1-3b.eager", **params}, ["vl_batch"], grid)


def test_resolve_vl_batch_per_arm_and_px():
    out = resolve(_vl_spec(), "NVIDIA H100 80GB HBM3")
    p = out.params
    assert p["vl_batch_sizes_at"] == "image@384:64,image@1024:32,text@384:64,text@1024:4,none@0:64"
    assert out.grid == {"vl_batch_sizes": [4, 32, 64]}
    assert p["steady_status"] == (
        "image@384:plateau,image@1024:plateau,text@384:reached,text@1024:reached,none@0:reached"
    )
    assert p["steady_runs"] == "20261120-141037-d11b3b27" and p["steady_source"] == "table"
    s = dict(p)
    assert steady_state.vl_sizes_for(s, "text", 1024, [1, 2]) == [4]
    assert steady_state.vl_sizes_for(s, "none", 0, [1, 2]) == [64]
    assert steady_state.vl_sizes_for({}, "text", 1024, [1, 2]) == [1, 2]
    one = resolve(_vl_spec(vl_batch_arms="none"), "NVIDIA L4")
    assert one.params["vl_batch_sizes_at"] == "none@0:32"


def test_vl_batch_missing_px_or_gpu_fails():
    grid: dict[str, list[Scalar]] = {"vl_batch_image_px": [512], "vl_batch_sizes": ["steady"]}
    with pytest.raises(SteadyStateError, match="512 px"):
        resolve(RunSpec({}, {"model": "d1-3b.eager"}, ["vl_batch"], grid), "NVIDIA L4")
    with pytest.raises(SteadyStateError, match="no measured"):  # no formula for a vision tower
        resolve(_vl_spec(steady_policy="table+formula"), "NVIDIA B200")


def test_vl_batch_runs_the_steady_point_and_halves_on_oom(tmp_path, monkeypatch):
    from s1.benchmarks import imajev, vl_batch  # noqa: PLC0415
    from tests.test_multimodal import FakeVl, WordFit, record  # noqa: PLC0415

    item = imajev.parse(record("boolean", True, track="visual", images=[{"path": "a", "sha256": "0"}]))
    assert item is not None
    srcs = [vl_batch.Source(item, "word " * 400) for _ in range(8)]
    monkeypatch.setattr(imajev, "dataset_dir", lambda: tmp_path)
    monkeypatch.setattr(vl_batch, "sources", lambda settings, root, size: srcs)
    monkeypatch.setattr(vl_batch, "resized", lambda root, it, px: ["picture"])
    monkeypatch.setattr(vl_batch, "FileTokenCounter", WordFit)
    monkeypatch.setattr(vl_batch.batch_sweep, "trace_batches", lambda m, calls: None)

    class OomAt4(FakeVl):
        @override
        def run_batch(self, p):
            if p["n"] >= 4:
                raise RuntimeError("CUDA out of memory")
            return super().run_batch(p)

    settings: Settings = {
        "grid_vl_batch_image_px": "384",
        "grid_vl_batch_sizes": "2,4",
        "vl_batch_tokenizer_file": "tok.json",
        "vl_batch_min_decisions": 4,
        "vl_batch_min_batches": 1,
        "vl_batch_sizes_at": "image@384:2,text@384:4,none@0:2",
        "steady_bracket": False,
    }
    m = vl_batch.run(OomAt4(), settings)
    assert "vl_batch_image_p384_b2_ms_per_decision" in m and "vl_batch_image_p384_b4_oom" not in m
    assert m["vl_batch_text_p384_b4_oom"] == 1 and m["vl_batch_text_p384_steady_fallback"] == 2
    assert "vl_batch_text_p384_b2_ms_per_decision" in m
