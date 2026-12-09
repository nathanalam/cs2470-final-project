"""Exp3 tables: agent_append mean decision latency (ms) per record, with host CPU, GPU and quantization.

usage: python3 scripts/exp3_table.py results/<id>.json ...   (stdlib only)"""

import json
import sys
from pathlib import Path
from typing import Any

POINTS = [(a, s) for s in (1, 8) for a in (32, 64, 128, 256)]


def load(path: str) -> dict[str, Any]:
    with Path(path).open() as fh:
        d: dict[str, Any] = json.load(fh)
    return d[next(iter(d))]


def main(paths: list[str]) -> None:
    print("record | gpu | quant | cpu | " + " | ".join(f"A{a}/S{s}" for a, s in POINTS))
    for p in paths:
        r = load(p)
        inv, meta, res = r["invariants"], r["meta"], r["results"]["agent_append"]
        lat = [res.get(f"agent_append_a{a}_s{s}_latency_ms") for a, s in POINTS]
        cpu = str(meta.get("cpu_model", "?")).split("family ")[-1]
        cells = " | ".join("-" if x is None else f"{x:.1f}" for x in lat)
        print(f"{Path(p).stem} | {inv['require_gpu']} | {inv['quantization']} | {cpu} | {cells}")


if __name__ == "__main__":
    main(sys.argv[1:])
