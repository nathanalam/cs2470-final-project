"""The `vllm_offline` backend: SemIf's direct readout (backends/semif.py) on vLLM's offline engine.

Experiment 5 (results/hf_vs_vllm_findings.md) asks how much of the gap between a decision model and the GPU's
matmul ceiling is HF transformers' eager implementation rather than the workload. This backend runs the same
prompts as `semif` mode direct, tokenized by the same HF tokenizer and chat template and handed to vLLM as
token ids, and reads the same 26 option-letter logits at the first generated position:
`SamplingParams(max_tokens=1, logprob_token_ids=<letter ids>)` with the engine's
`logprobs_mode = "raw_logits"` returns exactly those logits (fp32, before any processing), so the answer is
semif's softmax over the options. vLLM brings its fused kernels, piecewise CUDA graphs (torch.compile),
FlashAttention and packed variable-length batches (no padding).

Engine setup (every flag is recorded in the run's invariants via `run_info`):
    in-process engine core (VLLM_ENABLE_V1_MULTIPROCESSING=0), so the batch benchmark's torch.profiler trace
    sees the engine's kernels; prefix caching off (repeated states must not hit a cache); async scheduling off
    (one token per request: nothing to overlap); attention backend pinned (`vllm_attention_backend`, default
    FLASH_ATTN); max_num_batched_tokens 16384 and max_num_seqs 256 pinned (vLLM's offline defaults on
    H100/H200); max_model_len = max_prompt_tokens + 1.

The `batch` benchmark's `decide_batch(requests)` is one `LLM.generate` over every request's questions: the
scheduler packs them into steps of at most max_num_batched_tokens tokens. vLLM has no per-forward hook from
here, so `take_forwards` reports one cost-model forward per prompt (its real tokens, no padding) and splits
the generate call's wall time over them: `tflops` equals `tflops_wall` and `gpu_busy` is 1 by construction,
and `mb` / `gbs` / `intensity` count the weights once per prompt (not meaningful here). Use decisions_per_s,
tflops_wall and the kernel trace's kernel_busy.

Settings (all optional): vllm_attention_backend FLASH_ATTN, vllm_gpu_memory_utilization 0.85,
vllm_max_num_batched_tokens 16384, vllm_max_num_seqs 256, vllm_enforce_eager false (true: no CUDA graphs, no
torch.compile), plus semif's max_prompt_tokens, semif_max_options,
semif_temperature, semif_close_think, measure_ceilings, model_dir, dtype, require_gpu.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ... import profiling
from ...record import Scalar
from ...registry import get_bool, get_float, get_int, get_str
from ..spec import ModelSpec
from . import gpu, semif

Request = tuple[str, Mapping[str, object]]


@dataclass(frozen=True)
class Engine:
    """The engine arguments this backend pins (recorded as invariants `vllm_<key>`)."""

    attention_backend: str = "FLASH_ATTN"
    gpu_memory_utilization: float = 0.85
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 256
    max_model_len: int = 16385
    enforce_eager: bool = False
    enable_prefix_caching: bool = False
    async_scheduling: bool = False
    logprobs_mode: str = "raw_logits"

    def kwargs(self) -> dict[str, object]:
        return {
            "attention_backend": self.attention_backend,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "max_num_seqs": self.max_num_seqs,
            "max_model_len": self.max_model_len,
            "enforce_eager": self.enforce_eager,
            "enable_prefix_caching": self.enable_prefix_caching,
            "async_scheduling": self.async_scheduling,
            "logprobs_mode": self.logprobs_mode,
        }


def engine_from(settings: dict[str, Scalar]) -> Engine:
    return Engine(
        attention_backend=get_str(settings, "vllm_attention_backend", "FLASH_ATTN"),
        gpu_memory_utilization=get_float(settings, "vllm_gpu_memory_utilization", 0.85),
        max_num_batched_tokens=get_int(settings, "vllm_max_num_batched_tokens", 16384),
        max_num_seqs=get_int(settings, "vllm_max_num_seqs", 256),
        max_model_len=get_int(settings, "max_prompt_tokens", 16384) + 1,
        enforce_eager=get_bool(settings, "vllm_enforce_eager", False),
    )


def letter_logits(logprobs: Sequence[Mapping[int, object]] | None, letter_ids: Sequence[int]) -> list[float]:
    """The letters' raw logits from one completion's first-position logprobs dict {token id: Logprob}."""
    if logprobs is None or len(logprobs) == 0:
        raise RuntimeError("vLLM returned no logprobs (logprob_token_ids not honoured?)")
    first = logprobs[0]
    missing = [t for t in letter_ids if t not in first]
    if missing:
        raise RuntimeError(f"vLLM returned no logit for letter token ids {missing}")
    return [float(getattr(first[t], "logprob", first[t])) for t in letter_ids]  # ty: ignore[invalid-argument-type]


@dataclass
class VllmOffline:
    llm: object  # vllm.LLM
    tokenizer: object
    sampling: object  # vllm.SamplingParams
    letter_ids: list[int]
    max_tokens: int
    max_options: int
    temperature: float = 1.0
    close_think: bool = False
    hf_config: dict[str, object] = field(default_factory=dict)
    ceilings: dict[str, float] = field(default_factory=dict)
    info: dict[str, Scalar] = field(default_factory=dict)
    forwards: list[dict[str, object]] = field(default_factory=list)
    last_letter_logits: list[list[float]] = field(default_factory=list)

    # ---- prompts (the same text and token ids as semif mode direct)

    def direct_prompt(self, state: str, row: semif.Row) -> str:
        prompt = self.tokenizer.apply_chat_template(  # ty: ignore[unresolved-attribute]
            semif.direct_messages(state, row),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return semif.close_think(str(prompt)) if self.close_think else str(prompt)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = [int(t) for t in self.tokenizer.encode(text, add_special_tokens=False)]  # ty: ignore[unresolved-attribute]
        if len(ids) == 0 or len(ids) > self.max_tokens:
            raise ValueError(f"{len(ids)} prompt tokens, over max_prompt_tokens={self.max_tokens}")
        return ids

    def prompts(self, requests: Sequence[Request]) -> tuple[list[list[int]], list[semif.Row]]:
        ids: list[list[int]] = []
        rows: list[semif.Row] = []
        for state, questions in requests:
            for q in questions.values():
                row = semif.to_row(q, self.max_options)
                ids.append(self.encode(self.direct_prompt(state, row)))
                rows.append(row)
        return ids, rows

    # ---- one generate call

    def _generate(self, ids: Sequence[Sequence[int]]) -> list[list[float]]:
        """The 26 letter logits per prompt; records one cost-model forward per prompt."""
        t0 = time.perf_counter()
        outs = self.llm.generate(  # ty: ignore[unresolved-attribute]
            [{"prompt_token_ids": list(p)} for p in ids], self.sampling, use_tqdm=False
        )
        ms = (time.perf_counter() - t0) * 1e3
        logits = [letter_logits(o.outputs[0].logprobs, self.letter_ids) for o in outs]
        self.forwards += [
            {"rows": 1, "tokens": len(p), "past": 0, "kept": 1, "cached": True, "ms": ms / len(ids)}
            for p in ids
        ]
        return logits

    def decide_batch(self, requests: Sequence[Request]) -> dict[str, int]:
        ids, _ = self.prompts(requests)
        self.last_letter_logits = self._generate(ids)
        return {"decisions": len(ids), "real_tokens": sum(len(p) for p in ids)}

    def letter_logits(self, requests: Sequence[Request]) -> list[list[float]]:
        """Every decision's 26 option-letter logits (benchmarks/readout.py)."""
        self.decide_batch(requests)
        return self.last_letter_logits

    def decide(self, state: str, questions: Mapping[str, object]) -> dict[str, object]:
        ids, rows = self.prompts([(state, questions)])
        logits = self._generate(ids)
        return {
            key: semif.answer(row, [x / self.temperature for x in lg[: len(row.options)]])
            for key, row, lg in zip(questions, rows, logits, strict=True)
        }

    # ---- profiling hooks the batch benchmark reads

    def profile_info(self) -> dict[str, object]:
        return {"config": self.hf_config, "head_bytes": 2, "ceilings": self.ceilings}

    def take_forwards(self) -> list[dict[str, object]]:
        out, self.forwards = self.forwards, []
        return out

    def run_info(self) -> dict[str, Scalar]:
        return dict(self.info)

    def close(self) -> None:
        import gc  # noqa: PLC0415

        import torch  # noqa: PLC0415

        engine = getattr(self.llm, "llm_engine", None)
        core = getattr(engine, "engine_core", None)
        if callable(shutdown := getattr(core, "shutdown", None)):
            shutdown()
        del self.llm
        gc.collect()
        torch.cuda.empty_cache()


def build(spec: ModelSpec, settings: dict[str, Scalar]) -> VllmOffline:
    # in-process engine core: the batch benchmark's torch.profiler trace then sees the engine's kernels
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import transformers  # noqa: PLC0415
    import vllm  # noqa: PLC0415

    name = spec.repo.rpartition("/")[2]
    model_dir = gpu.local_dir(settings, "model_dir", name, gpu.download_hint(spec.repo, spec.revision, name))
    device = gpu.cuda_device(settings, spec.name)
    ceilings = (
        profiling.measure_ceilings(str(device)) if get_bool(settings, "measure_ceilings", False) else {}
    )
    tok = transformers.AutoTokenizer.from_pretrained(model_dir)
    config = transformers.AutoConfig.from_pretrained(model_dir)
    letters = [semif.single_token(tok, c) for c in semif.LETTERS]
    eng = engine_from(settings)
    kw = eng.kwargs()
    llm = vllm.LLM(
        model=str(model_dir),
        tokenizer=str(model_dir),
        dtype=get_str(settings, "dtype", "bfloat16"),
        seed=0,
        **kw,
    )
    sampling = vllm.SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=letters, detokenize=False)
    info: dict[str, Scalar] = {
        "env_vllm_version": str(vllm.__version__),
        "env_transformers_version": str(transformers.__version__),
        "vllm_multiprocessing": False,
        **{f"vllm_{k}": v if isinstance(v, (str, int, float, bool)) else str(v) for k, v in kw.items()},
    }
    return VllmOffline(
        llm=llm,
        tokenizer=tok,
        sampling=sampling,
        letter_ids=letters,
        max_tokens=get_int(settings, "max_prompt_tokens", 16384),
        max_options=get_int(settings, "semif_max_options", 16),
        temperature=get_float(settings, "semif_temperature", 1.0),
        close_think=get_bool(settings, "semif_close_think", False),
        hf_config=dict(config.to_dict()),
        ceilings=ceilings,
        info=info,
    )


class VllmOfflineBackend:
    def build(self, spec: ModelSpec, settings: dict[str, Scalar]) -> VllmOffline:
        return build(spec, settings)
