from typing import override

import pytest

from s1.benchmarks import agent_append
from s1.benchmarks.agent_append import point_key, sweep
from s1.gpu_stats import GpuSampler
from s1.models.backends.vllm_shim import parse_cache_metrics


class AgentModel:
    """Answers 'a'; fakes vLLM counters by caching whole 10-word blocks of the previous context."""

    def __init__(self, max_state_tokens=None):
        self.calls = []
        self.queries = 0.0
        self.hits = 0.0
        self.seen = []
        if max_state_tokens is not None:
            self.max_state_tokens = max_state_tokens

    def decide(self, state, questions):
        words = state.split()
        self.calls.append(len(words))
        best = max((len(p) for p in self.seen if words[: len(p)] == p), default=0)
        self.queries += len(words)
        self.hits += best // 10 * 10
        self.seen.append(words)
        return {k: {"type": "choice", "choice": "a", "probabilities": {"a": 1.0}} for k in questions}

    def cache_stats(self):
        return {"prefix_cache_queries": self.queries, "prefix_cache_hits": self.hits}


def quick(model, max_episodes=2):
    return sweep(
        model, [4, 8], [1, 2], base_tokens=40, steps=5, min_point_s=0.0, max_episodes=max_episodes, warmup=1,
        gpu_sampler=GpuSampler,
    )  # fmt: skip


def test_states_grow_by_the_appended_tokens_and_hit_the_cache():
    model = AgentModel()
    m = quick(model)
    pre = point_key(4, 1)
    assert m[f"{pre}state_tokens_end"] == 40 + 5 * 4  # the counter is words, so exact
    assert m[f"{pre}decisions"] == m[f"{pre}episodes"] * 5
    assert m[f"{pre}invalid"] == 0
    # every step extends the previous context, so most of the prompt is a cache hit
    assert m[f"{pre}cache_hit_frac"] > 0.7
    assert m[f"{pre}computed_tokens_per_decision"] < m[f"{pre}prompt_tokens_per_decision"]


def test_points_cover_the_grid_and_headline_is_first():
    m = quick(AgentModel())
    assert next(iter(m)) == "agent_append_latency_ms"
    for a in (4, 8):
        for s in (1, 2):
            assert f"{point_key(a, s)}decisions_per_s" in m and f"{point_key(a, s)}latency_ms" in m


def test_sessions_never_share_text():
    model = AgentModel()
    quick(model, max_episodes=1)
    firsts = {tuple(w[:5]) for w in model.seen}
    assert len(firsts) > 1  # distinct salts give distinct states


def test_point_beyond_max_state_is_skipped_not_wrong():
    m = quick(AgentModel(max_state_tokens=65))
    assert m["agent_append_skipped"] == 2 and m[f"{point_key(8, 1)}skipped"] == 1.0
    assert m["agent_append_invalid"] == 0


def test_failures_count_as_invalid():
    class Broken(AgentModel):
        @override
        def decide(self, state, questions):
            raise RuntimeError("boom")

    m = quick(Broken())
    assert m["agent_append_invalid"] > 0


def test_run_needs_sessions_and_merges_steady_concurrency():
    with pytest.raises(KeyError, match="sessions"):
        agent_append.run(AgentModel(), {"grid_append_tokens": "4"})
    m = agent_append.run(
        AgentModel(),
        {"grid_append_tokens": "4", "grid_sessions": "1", "jeval_concurrency": 2, "agent_base_tokens": 20,
         "agent_steps": 3, "agent_min_point_s": 0.0, "agent_max_episodes": 1},
    )  # fmt: skip
    assert f"{point_key(4, 1)}decisions" in m and f"{point_key(4, 2)}decisions" in m


def test_parse_cache_metrics_sums_labels_and_drops_total():
    text = (
        "# HELP vllm:prefix_cache_hits_total x\n"
        'vllm:prefix_cache_queries_total{engine="0",model_name="qwen"} 100.0\n'
        'vllm:prefix_cache_hits_total{engine="0",model_name="qwen"} 40.0\n'
        'vllm:prompt_tokens_by_source_total{source="local_cache_hit"} 40.0\n'
        'vllm:prompt_tokens_by_source_total{source="local_compute"} 60.0\n'
        'vllm:prompt_tokens_total{engine="0"} 100.0\n'
        'vllm:prompt_tokens_created{engine="0"} 1.7e9\n'
        "vllm:other_total 5\n"
    )
    got = parse_cache_metrics(text)
    assert got == {
        "prefix_cache_queries": 100.0,
        "prefix_cache_hits": 40.0,
        "prompt_tokens_by_source": 100.0,
        "prompt_tokens": 100.0,
    }
