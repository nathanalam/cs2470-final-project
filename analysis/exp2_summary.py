"""Experiment 2 summary: eager vs graph replay at short states, H100 vs H200.

Reads results/*.json written by configs/exp2_d1_short_graph.toml (roofline) and
configs/exp2_laya_short_graph.toml (batch). Prints, per series, length and batch size, the mean GPU ms
over repeats on each GPU, the H200/H100 speed-up, and achieved GB/s as a share of the measured copy ceiling.
    uv run python analysis/exp2_summary.py [results-dir] > analysis/exp2_summary.txt
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

LENGTHS = (16, 32, 64, 128)
MODELS = ("d1-3b.eager", "d1-3b.compiled", "laya.english")
Record = dict[str, Any]
Key = tuple[str, int, int, str]


def records(results: Path) -> list[Record]:
    """The exp2 records: a roofline or batch run whose length grid is exactly 16/32/64/128."""
    out = []
    for f in sorted(results.glob("*.json")):
        (_, v), *_ = json.loads(f.read_text()).items()
        grid = v.get("grid", {})
        axis = grid.get("roofline_state_tokens") or grid.get("batch_state_tokens")
        if axis == list(LENGTHS) and v["params"].get("model") in MODELS:
            out.append(v)
    return out


def gpu_of(v: Record) -> str:
    name = str(v["invariants"].get("env_device") or v["invariants"].get("gpu", ""))
    return "H200" if "H200" in name else "H100" if "H100" in name else name


def main(results: Path) -> None:
    ms: dict[Key, list[float]] = defaultdict(list)
    gbs: dict[Key, list[float]] = defaultdict(list)
    cpus: dict[tuple[str, str], set[str]] = defaultdict(set)
    peak: dict[str, list[float]] = defaultdict(list)
    for v in records(results):
        r, gpu = v["results"], gpu_of(v)
        if "roofline" in r:
            m, series = r["roofline"], str(v["params"]["model"])
            peak[gpu].append(m["roofline_peak_bw_gbs"])
            points = [(n, 1, f"roofline_s{n}_", "bandwidth_gbs") for n in LENGTHS]
        else:
            m, series = r["batch"], "laya." + str(v["invariants"]["env_laya_mode"])
            points = [(n, b, f"batch_s{n}_b{b}_", "gbs") for n in LENGTHS for b in (1, 2)]
        cpus[(series, gpu)].add(str(v["meta"].get("cpu_model")))
        for n, b, k, g in points:
            ms[(series, n, b, gpu)].append(m[k + "gpu_ms"])
            gbs[(series, n, b, gpu)].append(m[k + g])
    ceil = {g: fmean(x) for g, x in peak.items()}
    print(f"measured copy ceilings (mean GB/s): {ceil}")
    print("host CPUs per (series, GPU):")
    for key, hosts in sorted(cpus.items()):
        print(f"  {key}: {sorted(hosts)}")
    head = "\nseries               L B |  H100 ms  H200 ms  H200/H100 |"
    print(head + " H100 GB/s (%ceil)  H200 GB/s (%ceil)  [n]")
    for series in sorted({k[0] for k in ms}):
        for n in LENGTHS:
            for b in (1, 2):
                a, c = ms.get((series, n, b, "H100"), []), ms.get((series, n, b, "H200"), [])
                if not a or not c:
                    continue
                ga, gc = fmean(gbs[(series, n, b, "H100")]), fmean(gbs[(series, n, b, "H200")])
                print(
                    f"{series:20s} {n:3d} {b} | {fmean(a):7.2f} {fmean(c):8.2f}  "
                    f"{fmean(a) / fmean(c):8.2f}x | "
                    f"{ga:7.0f} ({ga / ceil['H100']:5.1%})  {gc:7.0f} ({gc / ceil['H200']:5.1%})  "
                    f"[{len(a)},{len(c)}]"
                )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
