"""steady_ncu: hardware counters of forwards at the model x GPU's steady-state batch (`s1 ncu`).

The roofline benchmark's counters (`roofline_hw_*`) come from batch-1 questions, where the GPU idles between
kernels. This benchmark profiles the batch the method compares models at instead: the steady-state batch B*
(src/s1/steady_state.py) at one state length, so the counters say whether those forwards are compute-bound or
memory-bound. It reuses the `batch` benchmark's grid, pool and batching, so a config reads

    benchmarks = ["steady_ncu"]
    [grid]
    batch_state_tokens = [128, 1024]   # the lengths B* is resolved for
    batch_sizes = ["steady"]
    [sweep]
    steady_ncu_state_tokens = [128, 1024]   # one length per run, so ncu's launch window is per length

and is run with `s1 ncu CONFIG --questions N` (N = batches profiled; `uv run --group modal s1 submit CONFIG
--ncu N`). The run: `batch_warmup` (default 2) untimed passes over the N batches of B* rows (every shape seen,
CUDA-graph captures and cuDNN plans built), the model's `after_warmup`, one timed pass (host wall time and the
cost model's work), then the N batches again inside one CUDA profiler range, which ncu replays kernel by
kernel.
Host preparation (tokenize, pad) runs before the passes when the model can split it off (`prepare_batch`), so
the profiled range holds only the forwards.

Keys written here (before `s1 ncu` adds the counters, see `ncu.summarize_steady`):
    steady_ncu_state_tokens, steady_ncu_batch (B*), steady_ncu_batches (N)
    steady_ncu_wall_ms                  host wall time per batch in the timed pass
    steady_ncu_model_gflop, _model_mb   cost-model work per batch (s1.flops), and _model_intensity
    steady_ncu_peak_tflops, _peak_gbs   the GPU's dense bf16 and DRAM spec peaks (roofline.SPEC; absent when
                                        the GPU has no entry)

Settings: steady_ncu_state_tokens (one of the [grid] lengths; default the shortest), batch_warmup 2, and the
`batch` benchmark's pool settings (batch_pool, batch_seed, batch_max_options, batch_tokenizer_file, ...).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from .. import flops, steady_state
from ..ncu import STEADY
from ..record import Metrics, Scalar
from ..registry import Settings, benchmark, get_int, get_str
from . import batch_sweep, roofline
from .shape_sweep import parse_int_list


def _sizes_kw(info: Mapping[str, object]) -> dict[str, int]:
    """The cost model's head and weight byte widths, as the `batch` benchmark reads them."""
    return {
        key: int(roofline._num({key: flops.BF16_BYTES} | dict(info), key, int))
        for key in ("head_bytes", "weight_bytes")
    }


def steady_batch(settings: Mapping[str, Scalar], length: int, grid_sizes: list[int]) -> int:
    """The single batch size this run profiles at `length`: the steady pick (or the grid's only size)."""
    sizes = steady_state.sizes_for(settings, length, grid_sizes)
    if len(sizes) != 1:
        raise ValueError(
            f'{STEADY} profiles one batch per length; got {sizes} (use ["steady"], not a bracket)'
        )
    return sizes[0]


@benchmark(STEADY)
def run(model: object, settings: Settings) -> Metrics:
    m = batch_sweep._model(model)
    info = m.profile_info()
    config = info["config"]
    if not isinstance(config, Mapping):
        raise TypeError("profile_info()['config'] must be the model's HF config dict")
    arch, sizes_kw = flops.arch(config), _sizes_kw(info)
    lengths = sorted(parse_int_list(settings, batch_sweep.LENGTHS))
    length = get_int(settings, f"{STEADY}_state_tokens", 0) or min(lengths)
    if length not in lengths:
        raise ValueError(f"{STEADY}_state_tokens {length} is not in [grid] {batch_sweep.LENGTHS} {lengths}")
    size = steady_batch(settings, length, parse_int_list(settings, batch_sweep.SIZES))
    n = max(1, get_int(settings, f"{STEADY}_batches", 1))
    pool = batch_sweep.pools(settings, lengths, size * n)[length]  # the same rows at every length
    plan = [pool[i * size : (i + 1) * size] for i in range(n)]
    split = callable(getattr(m, "prepare_batch", None)) and callable(getattr(m, "run_batch", None))
    calls, _, _ = batch_sweep.plan_calls(m, plan, "pretokenized" if split else "inline")

    for _ in range(get_int(settings, "batch_warmup", 2)):
        for call in calls:
            call()
    if callable(after_warmup := getattr(m, "after_warmup", None)):
        after_warmup()
    m.take_forwards()
    timed = [batch_sweep.time_batch(m, call, arch, sizes_kw) for call in calls]

    profiler = getattr(m, "profiler", None)
    if callable(profiler):  # no-op outside `s1 ncu`: cudaProfilerStart/Stop without a profiler attached
        profiler(True)
        try:
            for call in calls:
                call()
        finally:
            profiler(False)
        m.take_forwards()

    gflop = sum(t.cost.flops for t in timed) / 1e9 / n
    mb = sum(t.cost.bytes for t in timed) / 1e6 / n
    out: Metrics = {
        f"{STEADY}_state_tokens": float(length),
        f"{STEADY}_batch": float(size),
        f"{STEADY}_batches": float(n),
        f"{STEADY}_wall_ms": sum(t.wall_ms for t in timed) / n,
        f"{STEADY}_model_gflop": gflop,
        f"{STEADY}_model_mb": mb,
        f"{STEADY}_model_intensity": gflop * 1e3 / mb if mb > 0 else math.nan,
    }
    if (peaks := roofline.spec_peaks(get_str(settings, "gpu", ""))) is not None:
        out[f"{STEADY}_peak_tflops"], out[f"{STEADY}_peak_gbs"] = peaks[0], peaks[2]
    print(
        f"{STEADY}: L={length} B={size} x{n}, wall {out[f'{STEADY}_wall_ms']:.1f} ms/batch, "
        f"model intensity {out[f'{STEADY}_model_intensity']:.0f} FLOP/B",
        flush=True,
    )
    return out
