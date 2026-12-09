"""readout: the option-letter logits a model gives on the batch benchmark's rows, for cross-run comparison.

Experiment 5 asks whether two serving stacks (HF eager `semif` and `vllm_offline`) give the same answers on
the same decision states. Each run records, per state length L of `[grid] batch_state_tokens`, the first
`readout_rows` rows of the batch benchmark's pool (the same seeded rows, cut to L, as `batch`) answered in
batches of each size in `readout_batches` (comma-separated, default "1"; 1 = every decision alone: no padding,
the reference). The logits are stored as a note `readout_s<L>_b<B>_logits` (JSON: one list per decision, its
options' letter logits, 4 decimals)
in the record's meta, so scripts/hf_vs_vllm.py can compare runs: probability shift and top-answer flips.

The model implements `letter_logits(requests) -> [[26 floats]]` (one list per decision, letters A..Z).
Settings: readout_rows (default: the whole pool), readout_batches "1", and batch's pool settings (batch_pool,
batch_seed, batch_min_state_tokens, batch_max_options, batch_max_question_tokens, batch_tokenizer_file).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Protocol

from ..models.backends import semif
from ..record import Metrics
from ..registry import Settings, benchmark, get_int, get_str, note
from . import batch_sweep
from .shape_sweep import parse_int_list

NAME = "readout"


class Readable(Protocol):
    def letter_logits(self, requests: Sequence[batch_sweep.Request]) -> list[list[float]]: ...


def option_counts(requests: Sequence[batch_sweep.Request], max_options: int) -> list[int]:
    return [len(semif.to_row(q, max_options).options) for _, qs in requests for q in qs.values()]


def chunks(rows: Sequence[object], size: int) -> list[list[object]]:
    return [list(rows[i : i + size]) for i in range(0, len(rows), size)]


@benchmark(NAME)
def run(model: object, settings: Settings) -> Metrics:
    if not callable(getattr(model, "letter_logits", None)):
        raise TypeError(f"readout needs a model with .letter_logits(); got {type(model).__name__}")
    m: Readable = model  # ty: ignore[invalid-assignment]
    lengths = sorted(parse_int_list(settings, batch_sweep.LENGTHS))
    pool_size = get_int(settings, "batch_pool", 1)
    sizes = [int(b) for b in get_str(settings, "readout_batches", "1").split(",") if b.strip()]
    max_options = get_int(settings, "semif_max_options", 16)
    pools = batch_sweep.pools(settings, lengths, pool_size)
    out: Metrics = {"readout_decisions": 0.0}
    for length in lengths:
        rows = pools[length][: get_int(settings, "readout_rows", len(pools[length]))]
        reqs = batch_sweep.requests(rows)
        counts = option_counts(reqs, max_options)
        for size in sizes:
            logits: list[list[float]] = []
            for chunk in chunks(reqs, size):
                logits += m.letter_logits(chunk)  # ty: ignore[invalid-argument-type]
            if len(logits) != len(counts):
                raise RuntimeError(f"{len(logits)} logit rows for {len(counts)} decisions")
            kept = [[round(x, 4) for x in lg[:n]] for lg, n in zip(logits, counts, strict=True)]
            note(f"readout_s{length}_b{size}_logits", json.dumps(kept, separators=(",", ":")))
            out[f"readout_s{length}_b{size}_n"] = float(len(kept))
            out["readout_decisions"] += len(kept)
    return out


def parse(meta: Mapping[str, object], length: int, size: int) -> list[list[float]]:
    """A record's stored logits at one length and batch size ([] if absent)."""
    raw = meta.get(f"readout_s{length}_b{size}_logits")
    return [[float(x) for x in row] for row in json.loads(raw)] if isinstance(raw, str) else []
