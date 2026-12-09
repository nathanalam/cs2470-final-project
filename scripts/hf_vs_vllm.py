"""Experiment 5 tables: HF transformers eager vs vLLM for qwen3-8b (results/hf_vs_vllm_findings.md).

Reads every record whose meta.config is configs/hf_vs_vllm_{short,long}.toml (or the run ids given) and
prints markdown: per stack x GPU x length the steady-state batch (report_steady's rule: kernel_busy >= 0.95
and within 5% of the fastest batch, else the throughput plateau), decisions/s, TFLOP/s and its share of the
H100's measured 677 TFLOP/s bf16 matmul ceiling (the H200 has the same GH100 compute), and the H200/H100
ratio; then the answer comparison of the readout benchmark against eager batch 1.

TFLOP/s comes two ways. `tflops_wall` is the batch benchmark's: cost-model FLOPs of the tokens each forward
processed / wall time, so eager's left-padded batches count their padding. "Useful" TFLOP/s counts only the
real tokens: decisions/s x the cost model's GFLOP per decision on the vLLM record (vLLM packs prompts without
padding, so its forwards are exactly the real tokens; both stacks run the same rows).

    uv run python scripts/hf_vs_vllm.py [run_id ...]
"""

from __future__ import annotations

import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from s1 import report_batch as rb
from s1 import report_steady as rs
from s1.benchmarks import readout
from s1.record import Metrics, RunRecord, load_all

CEILING = 677.0  # measured H100 bf16 matmul TFLOP/s (results/length_findings.md); H200 same compute
CONFIGS = ("configs/hf_vs_vllm_short.toml", "configs/hf_vs_vllm_long.toml")
VLLM = "qwen3-8b.zeroshot-vllm"


def gpu_of(r: RunRecord) -> str:
    g = str(r.invariants.get("gpu", "?"))
    return "H200" if "H200" in g else "H100" if "H100" in g else g


def stack_of(r: RunRecord) -> str:
    return "vLLM" if r.params.get("model") == VLLM else "HF eager"


def records(ids: Sequence[str]) -> list[RunRecord]:
    recs = load_all(Path("results"))
    if ids:
        return [r for r in recs if r.run_id in ids]
    return [r for r in recs if str(r.meta.get("config", "")).endswith(CONFIGS)]


def grid(r: RunRecord) -> dict[int, dict[int, Metrics]]:
    s = rb.series_of(r)
    return s.grid if s is not None else {}


def useful_gflop(recs: Sequence[RunRecord], gpu: str, length: int) -> float:
    """GFLOP per decision of the real tokens: the vLLM record's cost-model GFLOP / decisions (all batches)."""
    for r in recs:
        if stack_of(r) == "vLLM" and gpu_of(r) == gpu and length in (g := grid(r)):
            vals = [m["gflop"] / b for b, m in g[length].items() if "gflop" in m]
            return statistics.fmean(vals) if vals else math.nan
    return math.nan


def fmt(v: float, digits: int = 1) -> str:
    return "-" if not math.isfinite(v) else f"{v:,.{digits}f}"


def throughput_table(recs: Sequence[RunRecord]) -> str:
    rows: list[str] = [
        "| Stack | GPU | State | B* (rule) | kernel_busy | Decisions/s | TFLOP/s (wall, incl. pad) "
        "| Useful TFLOP/s | % of 677 | Useful TFLOP/s in kernel time | Padding | Run |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    speed: dict[tuple[str, str, int], float] = {}
    for r in sorted(recs, key=lambda r: (stack_of(r), gpu_of(r), min(grid(r) or [0]))):
        for length, pts in sorted(grid(r).items()):
            st = rs.steady(pts, length)
            if st is None or st.at is None:
                continue
            m = pts[st.at]
            dps = st.speed
            useful = dps * useful_gflop(recs, gpu_of(r), length) / 1e3
            speed[(stack_of(r), gpu_of(r), length)] = dps
            rule = f"{st.at} ({'B*' if st.b_star is not None else 'plateau'})"
            busy = fmt(m.get("kernel_busy", math.nan), 2)
            in_kernels = useful / m.get("kernel_busy", math.nan)
            rows.append(
                f"| {stack_of(r)} | {gpu_of(r)} | {length} | {rule} | {busy} "
                f"| {fmt(dps)} | {fmt(m.get('tflops_wall', math.nan), 0)} | {fmt(useful, 0)} "
                f"| {fmt(100 * useful / CEILING, 0)}% "
                f"| {fmt(in_kernels, 0)} ({fmt(100 * in_kernels / CEILING, 0)}%) "
                f"| {fmt(100 * m.get('padding', math.nan), 0)}% "
                f"| {r.run_id} |"
            )
    rows += ["", "| Stack | State | H100 dec/s | H200 dec/s | H200/H100 |", "|---|---|---|---|---|"]
    for stack in ("HF eager", "vLLM"):
        for length in sorted({k[2] for k in speed}):
            a, b = speed.get((stack, "H100", length), math.nan), speed.get((stack, "H200", length), math.nan)
            rows.append(f"| {stack} | {length} | {fmt(a)} | {fmt(b)} | {fmt(b / a, 3)} |")
    rows += ["", "| GPU | State | vLLM / eager (decisions/s at each stack's B*) |", "|---|---|---|"]
    for gpu in ("H100", "H200"):
        for length in sorted({k[2] for k in speed}):
            a, b = speed.get(("HF eager", gpu, length), math.nan), speed.get(("vLLM", gpu, length), math.nan)
            rows.append(f"| {gpu} | {length} | {fmt(b / a, 2)}x |")
    return "\n".join(rows)


def curves(recs: Sequence[RunRecord]) -> str:
    """Decisions/s and kernel_busy at every batch size (the full sweeps)."""
    out: list[str] = []
    for r in sorted(recs, key=lambda r: (gpu_of(r), stack_of(r), min(grid(r) or [0]))):
        for length, pts in sorted(grid(r).items()):
            cells = [
                f"B{b}: {fmt(m.get('decisions_per_s', math.nan))} ({fmt(m.get('kernel_busy', math.nan), 2)})"
                if "oom" not in m
                else f"B{b}: OOM"
                for b, m in sorted(pts.items())
            ]
            out.append(f"| {stack_of(r)} | {gpu_of(r)} | {length} | {' · '.join(cells)} |")
    head = "| Stack | GPU | State | decisions/s (kernel_busy) per batch |\n|---|---|---|---|\n"
    return head + "\n".join(out)


def softmax(xs: Sequence[float]) -> list[float]:
    top = max(xs)
    es = [math.exp(x - top) for x in xs]
    s = sum(es)
    return [e / s for e in es]


def compare(
    ref: Sequence[Sequence[float]], other: Sequence[Sequence[float]]
) -> tuple[float, float, int, int]:
    """max |dp|, mean |dp| (per decision: the largest option shift), top-answer flips, n."""
    shifts: list[float] = []
    flips = 0
    for a, b in zip(ref, other, strict=True):
        pa, pb = softmax(a), softmax(b)
        shifts.append(max(abs(x - y) for x, y in zip(pa, pb, strict=True)))
        flips += pa.index(max(pa)) != pb.index(max(pb))
    return max(shifts), statistics.fmean(shifts), flips, len(shifts)


def readout_table(recs: Sequence[RunRecord]) -> str:
    rows = [
        "| GPU | State | Compared with eager B=1 | max abs dp | mean abs dp | top-answer flips |",
        "|---|---|---|---|---|---|",
    ]
    by: dict[tuple[str, str, int], RunRecord] = {
        (stack_of(r), gpu_of(r), length): r for r in recs for length in grid(r)
    }
    for gpu, length in sorted({(k[1], k[2]) for k in by}):
        eager = by.get(("HF eager", gpu, length))
        if eager is None:
            continue
        ref = readout.parse(eager.meta, length, 1)
        if not ref:
            continue
        cands: list[tuple[str, Mapping[str, object], int]] = []
        sizes = sorted(
            {int(k.split("_b")[1].split("_")[0]) for k in eager.meta if k.startswith(f"readout_s{length}_b")}
        )
        cands += [(f"eager B={b}", eager.meta, b) for b in sizes if b != 1]
        if (v := by.get(("vLLM", gpu, length))) is not None:
            cands += [(f"vLLM B={b}", v.meta, b) for b in sizes]
        for label, meta, b in cands:
            got = readout.parse(meta, length, b)
            if len(got) != len(ref):
                continue
            mx, mean, flips, n = compare(ref, got)
            rows.append(f"| {gpu} | {length} | {label} | {mx:.3f} | {mean:.4f} | {flips}/{n} |")
    return "\n".join(rows)


def main(argv: Sequence[str]) -> None:
    recs = records(argv)
    print(throughput_table(recs), "\n")
    print(curves(recs), "\n")
    print(readout_table(recs))


if __name__ == "__main__":
    main(sys.argv[1:])
