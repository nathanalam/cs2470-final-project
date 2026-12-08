"""Agent-loop request shape: a long state that grows a little each step, answered with a warm prefix cache.

An agent decides, appends what happened (a tool result, an observation) to its context, and decides again.
With prefix caching every decision after the first reuses the cached KV of the whole previous context and
only the new tokens need a forward pass. So per decision the GPU reads ALL the weights and the cached
state but computes for few tokens, which should look like decode (memory-bandwidth-bound), unlike the cold
prefill of `shape_sweep` (compute-bound). This benchmark measures that.

One point = (append_tokens A, sessions S). S independent agent sessions run concurrently (S = the steady-state
concurrency for server-batched models: `jeval_concurrency = "steady"` resolves it per GPU; `[grid] sessions`
adds fixed counts such as 1). A session:
    prime   : send a cold state of `agent_base_tokens` tokens (fills the cache; not in the step metrics)
    step k  : state_k = state_{k-1} + A new tokens, then one decision (Q questions), one after another
for `agent_steps` steps. Episodes (a fresh set of sessions) repeat until the step phases total
`agent_min_point_s`, so the GPU sampler and the percentiles see enough data.

CAUTION on "new tokens": vLLM caches this hybrid model in 784-token blocks, so only whole blocks of the
previous prompt are reused. Each decision recomputes A new tokens PLUS the partial block before them PLUS the
question text after the state. The tokens actually computed are measured from vLLM's counters
(`cache_stats()` on the model, when it has one) and recorded as `..._computed_tokens_per_decision`.

Grid axes: append_tokens (A), sessions (optional extra S values).
Settings: agent_base_tokens (6144), agent_steps (24), agent_questions (1), agent_min_point_s (10.0),
    agent_max_episodes (12), agent_warmup (1), plus the shape_sweep tokenizer/seed settings.
    A point whose last state would exceed `max_state_tokens` (model attribute) is skipped.
Results: headline `agent_append_latency_ms` (mean per-decision latency over points, lower is better), then
`agent_append_{n,invalid,skipped}` and per point `agent_append_a{A}_s{S}_{latency_ms(+_std,_p90,...),
decisions_per_s,computed_tokens_per_decision,cache_hit_frac,prime_tokens_per_s,episodes,...,gpu_*}`.
"""

from __future__ import annotations

import contextlib
import math
import statistics
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from ..gpu_stats import GpuSampler, sample_point
from ..record import Metrics, summarize
from ..registry import Settings, benchmark, get_float, get_int, get_str
from .shape_sweep import (
    GPU_KEYS,
    TOKENIZERS,
    DecisionModel,
    StateSource,
    SyntheticStates,
    TokenCounter,
    WordCounter,
    check_answers,
    make_questions,
    parse_int_list,
)

NAME = "agent_append"
CONCURRENCY = "jeval_concurrency"  # the runner resolves "steady" into this setting


def point_key(append: int, sessions: int) -> str:
    return f"{NAME}_a{append}_s{sessions}_"


@dataclass
class Episode:
    """What one set of S concurrent sessions produced."""

    latencies: list[float] = field(default_factory=list)  # ms per fully valid decision
    decisions: int = 0
    invalid: int = 0  # invalid questions
    prime_s: float = 0.0
    steps_s: float = 0.0
    final_tokens: int = 0
    cache: dict[str, float] = field(default_factory=dict)  # counter deltas over the step phase


def _delta(after: Mapping[str, float], before: Mapping[str, float]) -> dict[str, float]:
    return {k: after[k] - before[k] for k in after if k in before}


def run_episode(
    model: DecisionModel,
    states: StateSource,
    counter: TokenCounter,
    *,
    append: int,
    sessions: int,
    base_tokens: int,
    steps: int,
    questions: Mapping[str, object],
    salt: int,
    clock: Callable[[], float],
) -> Episode:
    """Prime `sessions` cold states, then walk each through `steps` appended decisions (in parallel)."""
    stats = getattr(model, "cache_stats", None)
    ep = Episode()
    # Distinct salts everywhere: no two sessions or chunks share text, so the only cache hits are each
    # session's own previous context.
    texts = [states.state(base_tokens, counter, salt=salt * 1000 + s) for s in range(sessions)]
    chunks = [
        [states.state(append, counter, salt=salt * 1000 + 500 + s * 100_000 + k) for k in range(steps)]
        for s in range(sessions)
    ]

    def decide(text: str) -> tuple[float, int]:
        t = clock()
        try:
            bad = check_answers(questions, model.decide(text, questions))
        except Exception:  # any failure is an invalid response, as in jeval
            bad = len(questions)
        return (clock() - t) * 1000, bad

    with ThreadPoolExecutor(max_workers=sessions) as pool:
        t0 = clock()
        for _ms, bad in pool.map(decide, texts):
            ep.invalid += bad
        ep.prime_s = clock() - t0

        before = stats() if callable(stats) else {}

        def walk(s: int) -> tuple[list[float], int, int, int]:
            text, lat, bad_n, n = texts[s], list[float](), 0, 0
            for k in range(steps):
                text = f"{text} {chunks[s][k]}"
                ms, bad = decide(text)
                n += 1
                bad_n += bad
                if bad == 0:
                    lat.append(ms)
            return lat, n, bad_n, counter.count(text)

        t1 = clock()
        for lat, n, bad_n, tokens in pool.map(walk, range(sessions)):
            ep.latencies += lat
            ep.decisions += n
            ep.invalid += bad_n
            ep.final_tokens = max(ep.final_tokens, tokens)
        ep.steps_s = clock() - t1
        if callable(stats):
            ep.cache = _delta(stats(), before)
    return ep


def point_metrics(pre: str, eps: list[Episode], sessions: int, base_tokens: int) -> Metrics:
    """The metrics of one (A, S) point from its episodes."""
    m: Metrics = {}
    lat = [x for e in eps for x in e.latencies]
    decisions = sum(e.decisions for e in eps)
    steps_s = sum(e.steps_s for e in eps)
    prime_s = sum(e.prime_s for e in eps)
    m[f"{pre}episodes"] = float(len(eps))
    m[f"{pre}decisions"] = float(decisions)
    m[f"{pre}invalid"] = float(sum(e.invalid for e in eps))
    m[f"{pre}state_tokens_start"] = float(base_tokens)
    m[f"{pre}state_tokens_end"] = float(max(e.final_tokens for e in eps))
    m[f"{pre}decisions_per_s"] = decisions / steps_s if steps_s > 0 else math.nan
    m[f"{pre}step_wall_s"] = steps_s
    m[f"{pre}prime_s"] = prime_s
    m[f"{pre}prime_tokens_per_s"] = len(eps) * sessions * base_tokens / prime_s if prime_s > 0 else math.nan
    if lat:
        m |= summarize(f"{pre}latency_ms", lat)
    else:
        m[f"{pre}latency_ms"] = math.nan
    cache: dict[str, float] = {}
    for e in eps:
        for k, v in e.cache.items():
            cache[k] = cache.get(k, 0.0) + v
    for k, v in cache.items():
        m[f"{pre}vllm_{k}"] = v
    queries, hits = cache.get("prefix_cache_queries"), cache.get("prefix_cache_hits")
    if queries is not None and queries > 0 and hits is not None and decisions:
        m[f"{pre}cache_hit_frac"] = hits / queries
        m[f"{pre}computed_tokens_per_decision"] = (queries - hits) / decisions
        m[f"{pre}prompt_tokens_per_decision"] = queries / decisions
    return m


def sweep(
    model: DecisionModel,
    appends: list[int],
    session_counts: list[int],
    *,
    counter: TokenCounter | None = None,
    states: StateSource | None = None,
    base_tokens: int = 6144,
    steps: int = 24,
    n_questions: int = 1,
    min_point_s: float = 10.0,
    max_episodes: int = 12,
    warmup: int = 1,
    gpu_sampler: Callable[[], GpuSampler] = GpuSampler,
    clock: Callable[[], float] = time.perf_counter,
) -> Metrics:
    counter = counter or WordCounter()
    states = states or SyntheticStates()
    limit = getattr(model, "max_state_tokens", None)
    questions = make_questions(n_questions)
    m: Metrics = {}
    point_latency: list[float] = []
    n = invalid = skipped = 0
    warm = True
    for a in appends:
        for s in session_counts:
            pre = point_key(a, s)
            if isinstance(limit, int) and base_tokens + steps * a > limit:
                skipped += 1
                m[f"{pre}skipped"] = 1.0
                continue
            if warm:  # one throwaway episode: kernels, graphs, allocator
                warm = False
                for w in range(warmup):
                    with contextlib.suppress(Exception):
                        run_episode(
                            model,
                            states,
                            counter,
                            append=a,
                            sessions=s,
                            base_tokens=base_tokens,
                            steps=min(steps, 4),
                            questions=questions,
                            salt=-1 - w,
                            clock=clock,
                        )
            eps: list[Episode] = []
            with sample_point(pre, GPU_KEYS, gpu_sampler) as gpu:
                total_steps_s = 0.0
                while not eps or (len(eps) < max_episodes and total_steps_s < min_point_s):
                    # salt: unique per point and episode, so nothing carries over between them
                    salt = (
                        1
                        + len(eps)
                        + 100 * (appends.index(a) * len(session_counts) + session_counts.index(s))
                    )
                    eps.append(
                        run_episode(
                            model,
                            states,
                            counter,
                            append=a,
                            sessions=s,
                            base_tokens=base_tokens,
                            steps=steps,
                            questions=questions,
                            salt=salt,
                            clock=clock,
                        )
                    )
                    total_steps_s += eps[-1].steps_s
            m |= point_metrics(pre, eps, s, base_tokens)
            n += sum(e.decisions for e in eps) * n_questions
            invalid += sum(e.invalid for e in eps)
            point_latency += [statistics.fmean(x)] if (x := [v for e in eps for v in e.latencies]) else []
            m |= gpu.metrics
    head: Metrics = {
        f"{NAME}_latency_ms": statistics.fmean(point_latency) if point_latency else math.nan,
        f"{NAME}_n": float(n),
        f"{NAME}_invalid": float(invalid),
        f"{NAME}_skipped": float(skipped),
        f"{NAME}_base_tokens": float(base_tokens),
        f"{NAME}_steps": float(steps),
        f"{NAME}_tokenizer_{counter.name}": 1.0,
    }
    return head | m


@benchmark(NAME)
def run(model: object, settings: Settings) -> Metrics:
    if not callable(getattr(model, "decide", None)):
        raise TypeError(
            f"{NAME} needs a decision model with .decide(state, questions); got {type(model).__name__}"
        )
    tokenizer = get_str(settings, "state_tokenizer", WordCounter.name)
    if tokenizer not in TOKENIZERS:
        raise KeyError(f"unknown state_tokenizer {tokenizer!r}; known: {', '.join(sorted(TOKENIZERS))}")
    sessions = set(parse_int_list(settings, "sessions")) if "grid_sessions" in settings else set()
    if CONCURRENCY in settings:
        sessions.add(get_int(settings, CONCURRENCY, 1))
    if not sessions:
        raise KeyError(f'{NAME} needs [grid] sessions = [..] and/or {CONCURRENCY} = "steady"')
    return sweep(
        model,  # ty: ignore[invalid-argument-type]
        parse_int_list(settings, "append_tokens"),
        sorted(sessions),
        counter=TOKENIZERS[tokenizer](settings),
        states=SyntheticStates(get_int(settings, "state_seed", 0)),
        base_tokens=get_int(settings, "agent_base_tokens", 6144),
        steps=get_int(settings, "agent_steps", 24),
        n_questions=get_int(settings, "agent_questions", 1),
        min_point_s=get_float(settings, "agent_min_point_s", 10.0),
        max_episodes=get_int(settings, "agent_max_episodes", 12),
        warmup=get_int(settings, "agent_warmup", 1),
    )
