"""The vllm_offline backend's torch-free parts against a fake vLLM engine, and the readout benchmark.
No torch."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from s1 import models, registry, runner
from s1.benchmarks import batch_sweep, jeval, readout
from s1.config import RunSpec
from s1.models import catalog
from s1.models.backends import BACKENDS, semif, vllm_offline
from tests.test_roofline import _no_gpu, row

LETTER_IDS = list(range(1000, 1026))


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return "<chat> " + " ".join(m["content"] for m in messages) + " <assistant>"

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [len(w) for w in text.split()]


@dataclass
class Lp:
    logprob: float


class FakeLLM:
    """Gives letter i the logit -i, plus 0.5 * (prompt length mod 3) on letter B, so prompts differ."""

    def __init__(self):
        self.calls: list[int] = []

    def generate(self, prompts, sampling, use_tqdm):
        assert not use_tqdm
        self.calls.append(len(prompts))
        outs = []
        for p in prompts:
            n = len(p["prompt_token_ids"])
            lps = {t: Lp(-float(i) + (0.5 * (n % 3) if i == 1 else 0.0)) for i, t in enumerate(sampling)}
            outs.append(SimpleNamespace(outputs=[SimpleNamespace(logprobs=[lps])]))
        return outs


def fake(max_tokens=4096):
    return vllm_offline.VllmOffline(
        llm=FakeLLM(),
        tokenizer=FakeTokenizer(),
        sampling=LETTER_IDS,  # the fake engine reads the letter ids from here
        letter_ids=LETTER_IDS,
        max_tokens=max_tokens,
        max_options=16,
        hf_config={"model_type": "qwen3"},
    )


def test_engine_pins_the_flags_the_experiment_needs():
    eng = vllm_offline.engine_from({"max_prompt_tokens": 20480})
    kw = eng.kwargs()
    assert kw["enable_prefix_caching"] is False
    assert kw["async_scheduling"] is False
    assert kw["logprobs_mode"] == "raw_logits"
    assert kw["attention_backend"] == "FLASH_ATTN"
    assert kw["max_model_len"] == 20481
    assert kw["max_num_batched_tokens"] == 16384
    over = vllm_offline.engine_from({"vllm_attention_backend": "FLASHINFER", "vllm_enforce_eager": True})
    assert over.attention_backend == "FLASHINFER" and over.enforce_eager


def test_letter_logits_reads_every_letter_or_fails():
    lps = [{t: Lp(float(t)) for t in LETTER_IDS}]
    assert vllm_offline.letter_logits(lps, LETTER_IDS[:3]) == [1000.0, 1001.0, 1002.0]
    with pytest.raises(RuntimeError, match="no logit for letter"):
        vllm_offline.letter_logits([{1000: Lp(0.0)}], LETTER_IDS[:2])
    with pytest.raises(RuntimeError, match="no logprobs"):
        vllm_offline.letter_logits(None, LETTER_IDS)


def test_prompts_match_semif_direct_text():
    m = fake()
    r = row(0)
    ids, rows = m.prompts([(r.state, r.questions)])
    sem_row = semif.to_row(r.questions["q"], 16)
    assert rows == [sem_row]
    text = FakeTokenizer().apply_chat_template(
        semif.direct_messages(r.state, sem_row),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert ids == [FakeTokenizer().encode(text, add_special_tokens=False)]


def test_decide_batch_is_one_generate_with_one_forward_per_prompt():
    m = fake()
    reqs = batch_sweep.requests([row(i, state_words=10 + i) for i in range(4)])
    done = m.decide_batch(reqs)
    assert m.llm.calls == [4]
    assert done["decisions"] == 4
    fwd = m.take_forwards()
    assert [f["rows"] for f in fwd] == [1] * 4
    assert sum(int(f["tokens"]) for f in fwd) == done["real_tokens"]  # no padding
    assert m.take_forwards() == []
    assert len(m.last_letter_logits) == 4 and len(m.last_letter_logits[0]) == 26


def test_decide_answers_with_semif_softmax():
    m = fake()
    r = row(0, n_options=3)
    out = m.decide(r.state, r.questions)
    probs = out["q"]["probabilities"]
    assert set(probs) == {"o0", "o1", "o2"}
    assert sum(probs.values()) == pytest.approx(1.0)
    assert out["q"]["choice"] in ("o0", "o1")


def test_over_long_prompt_is_an_error():
    m = fake(max_tokens=5)
    r = row(0)
    with pytest.raises(ValueError, match="max_prompt_tokens"):
        m.decide_batch([(r.state, r.questions)])


def test_catalog_variant_differs_only_in_backend():
    a, b = catalog.QWEN3_8B, catalog.QWEN3_8B_VLLM
    assert b.name == "qwen3-8b.zeroshot-vllm"
    assert b.backend == "vllm_offline" and b.backend in BACKENDS
    assert (a.repo, a.revision, a.options) == (b.repo, b.revision, b.options)
    assert models.spec_params(b.name)["spec_revision"] == a.revision


# ---- readout ----


class FakeReadable:
    def __init__(self):
        self.sizes: list[int] = []

    def letter_logits(self, requests):
        self.sizes.append(len(requests))
        return [[float(len(s.split()) % 5)] + [0.0] * 25 for s, _ in requests]


def _readout(tmp_path, monkeypatch, model, **params):
    rows = [row(i, state_words=300 + i) for i in range(10)]
    monkeypatch.setattr(jeval, "load_rows", lambda: rows)
    registry.MODELS["fake-readable"] = lambda settings: model
    try:
        spec = RunSpec(
            benchmarks=["readout"],
            invariants={"gpu": "NVIDIA L4"},
            params={"model": "fake-readable", "batch_pool": 6, **params},
            grid={batch_sweep.LENGTHS: [16, 64]},
        )
        return runner.run(spec, results_dir=tmp_path, log=lambda _: None, gpu_sampler=_no_gpu)
    finally:
        registry.MODELS.pop("fake-readable")


def test_readout_stores_option_logits_per_length(tmp_path, monkeypatch):
    model = FakeReadable()
    rec = _readout(tmp_path, monkeypatch, model, readout_batches="1,4")
    m = rec.results["readout"]
    assert next(iter(m)) == "readout_decisions"
    assert m["readout_decisions"] == 24 and m["readout_s16_b4_n"] == 6
    assert model.sizes == [1] * 6 + [4, 2] + [1] * 6 + [4, 2]
    got = readout.parse(rec.meta, 16, 4)
    assert len(got) == 6 and all(len(lg) == 3 for lg in got)  # three options per row, not 26
    assert got == readout.parse(rec.meta, 16, 1)  # the fake ignores the batch
    assert readout.parse(rec.meta, 999, 1) == []


def test_readout_rows_limits_the_pool(tmp_path, monkeypatch):
    rec = _readout(tmp_path, monkeypatch, FakeReadable(), readout_rows=2)
    assert rec.results["readout"]["readout_s64_b1_n"] == 2


def test_readout_rejects_models_without_letter_logits():
    with pytest.raises(TypeError, match="letter_logits"):
        readout.run(object(), {})
