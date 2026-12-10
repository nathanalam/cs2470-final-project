"""The `semif` backend: SemIf (github.com/TheoLeeCJ/SemIf), generic Qwen models read out as decision models.

A control: no decision training, just a readout over off-the-shelf weights. Reimplements the catalog's code
pin (src/semif_phase1/{core,direct,reranker}.py; the question mapping is benchmarks/build_typesafe.py):

- `mode = "direct"` (Qwen3.5-4B): one chat prompt per question, the user turn a JSON object of evidence,
  criterion and lettered options, thinking disabled. The answer is the softmax over the option letters' logits
  at the first generated position.
- `mode = "reranker"` (Qwen3-Reranker-4B): one raw prompt per (question, option) pair, all of a question's
  pairs in one left-padded batch. Each option scores logit("yes") - logit("no"), and the answer is the softmax
  of those log-odds across options (SemIf's rule, not the reranker's).

Options are "<key>: <description>", noul is (true, false) in that order. Upstream has no score questions; here
a score level is the option "<i>: <level text>" (our extension). Upstream caps a row at 16 options (letters
A-P) and rejects over-long prompts rather than truncating; both stay errors, so they count as invalid answers.
Code MIT; weights Apache-2.0.

The same readout serves any causal LM with a chat template, so the catalog also uses it for zero-shot
controls of other architectures (Qwen3, OLMoE, LFM2, LFM2-VL on text, Granite-4.0-H) and for JevK5, which
was trained on SemIf's prompt and reads out with a fitted temperature.

For the roofline benchmark the model is profiled (`profile_info`, `take_forwards`, `count_flops`): a forward
recorder is hooked on first use, and with `measure_ceilings` the GPU's ceilings are measured before the
weights load. `close()` frees the GPU so the next model of a sweep can load in the same process.

Weights (scripts/download_model.sh at the catalog revision): `model_dir`, default $MODELS_DIR/<repo name>.
Settings (all optional):
    mode               direct | reranker                                          (from the spec)
    semif_max_options  options per question, at most 26 (A-Z)                    default 16 (upstream)
    semif_temperature  divides the option scores before the softmax               default 1.0 (upstream)
    semif_close_think  close a `<think>` the chat template opens (empty thought)  default false
    max_prompt_tokens  longest prompt (one pair, for the reranker)                default 16384
                       (upstream defaults to 4096; 16384 matches openjev's max_model_len)
    measure_ceilings   measure the GPU's roofline ceilings before loading         default false
    semif_experts_implementation  MoE expert dispatch passed to from_pretrained (eager, grouped_mm, ...)
                       default "" = transformers' choice (grouped_mm when the GPU supports it); recorded
                       as env_experts_implementation
    semif_pad_positions  give left-padded batch rows position ids that start at 0 on their first real token
                       (as at batch 1), not at the pad count (transformers' default)    default true
                       (false for lfm2_vl, whose forward builds its own 3D positions)
    dtype, require_gpu see backends/gpu.py
"""

from __future__ import annotations

import inspect
import json
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from ... import profiling
from ...record import Scalar
from ...registry import get_bool, get_float, get_int, get_str
from ..answers import choice_answer, noul_from_logits, score_answer
from ..spec import ModelSpec
from . import gpu

if TYPE_CHECKING:
    import torch

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"  # upstream stops at P (16)
DIRECT_SYSTEM = (
    "Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)
RERANK_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DECISION_INSTRUCTION = (
    "Given evidence and one possible answer to a question, determine whether the evidence supports that "
    "answer under the question's criterion. Use only the supplied evidence."
)


def _text(v: object) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


@dataclass(frozen=True)
class Row:
    kind: str  # choice | noul | score
    keys: list[str]
    question: str
    options: list[str]  # "<key>: <description>"


def to_row(q: object, max_options: int) -> Row:
    """benchmarks/build_typesafe.py's mapping, plus score levels."""
    if not isinstance(q, Mapping):
        raise TypeError("question must be an object")
    kind, criteria, question = q.get("type"), q.get("criteria"), _text(q.get("instructions", ""))
    if kind == "noul":
        c = criteria if isinstance(criteria, Mapping) else {}
        pairs = [(k, _text(c.get(k, f"The proposition is {k}."))) for k in ("true", "false")]
    elif kind == "choice" and isinstance(criteria, Mapping):
        pairs = [(str(k), _text(v)) for k, v in criteria.items()]
    elif kind == "score" and isinstance(criteria, list):
        pairs = [(str(i), _text(v)) for i, v in enumerate(criteria)]
    else:
        raise ValueError(f"unsupported question: type {kind!r} with criteria {type(criteria).__name__}")
    if not 2 <= len(pairs) <= min(max_options, len(LETTERS)):
        raise ValueError(f"{len(pairs)} options; semif takes 2-{min(max_options, len(LETTERS))}")
    if not question:
        raise ValueError("semif needs non-empty instructions")
    return Row(kind, [k for k, _ in pairs], question, [f"{k}: {d}" for k, d in pairs])


def direct_messages(state: str, row: Row) -> list[dict[str, str]]:
    payload = {
        "evidence": state,
        "criterion": row.question,
        "options": [{"letter": LETTERS[i], "description": d} for i, d in enumerate(row.options)],
    }
    return [
        {"role": "system", "content": DIRECT_SYSTEM},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def rerank_text(state: str, row: Row, option: str) -> str:
    body = (
        f"<Instruct>: {DECISION_INSTRUCTION}\n"
        f"<Query>: Question: {row.question}\nCandidate answer: {option}\n"
        f"<Document>: {state}"
    )
    return RERANK_PREFIX + body + RERANK_SUFFIX


def answer(row: Row, scores: Sequence[float]) -> dict[str, object]:
    """Softmax (T = 1, as upstream) of the option scores, in the typed answer shape. Noul is (true, false)."""
    if row.kind == "noul":
        return noul_from_logits(scores[0], scores[1])
    if row.kind == "choice":
        return choice_answer(dict(zip(row.keys, scores, strict=True)))
    return score_answer(scores)


def left_padded_positions(lengths: Sequence[int], width: int) -> list[list[int]]:
    """Position ids for left-padded rows of these lengths: 0 on each row's first real token, as at batch 1
    (pads get 0; the mask hides them)."""
    return [[0] * (width - n) + list(range(n)) for n in lengths]


def batch_answers(
    requests: Sequence[tuple[str, Mapping[str, object]]],
    letter_logits: Sequence[Sequence[float]],
    max_options: int,
    temperature: float,
) -> list[dict[str, object]]:
    """One {key: answer} per request from a batch's option-letter logits (one row per question, in
    prepare_batch's order), read out as decide does: the first len(options) letters / temperature."""
    out: list[dict[str, object]] = []
    i = 0
    for _, questions in requests:
        answers: dict[str, object] = {}
        for key, q in questions.items():
            row = to_row(q, max_options)
            answers[key] = answer(row, [float(x) / temperature for x in letter_logits[i][: len(row.options)]])
            i += 1
        out.append(answers)
    if i != len(letter_logits):
        raise ValueError(f"{len(letter_logits)} logit rows for {i} questions")
    return out


@dataclass(frozen=True)
class Prepared:
    """A batch after host preparation (SemIf.prepare_batch): left-padded ids and mask on the host."""

    ids: torch.Tensor
    mask: torch.Tensor
    positions: torch.Tensor | None
    decisions: int
    real_tokens: int


@dataclass
class SemIf:
    tokenizer: object
    model: torch.nn.Module
    mode: str
    device: torch.device
    max_tokens: int
    max_options: int
    letter_ids: list[int]
    yes_no: tuple[int, int] | None  # (no, yes); reranker only
    temperature: float = 1.0
    close_think: bool = False
    hf_config: dict[str, object] = field(default_factory=dict)  # what the roofline cost model reads
    ceilings: dict[str, float] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    recorder: profiling.ForwardRecorder | None = None
    last_letter_logits: torch.Tensor | None = None  # run_batch's output (tests compare batched with batch 1)
    pad_positions: bool = True

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))  # ty: ignore[unresolved-attribute]

    def _checked(self, ids: list[int]) -> list[int]:
        if not ids or len(ids) > self.max_tokens:
            raise ValueError(f"{len(ids)} prompt tokens, over max_prompt_tokens={self.max_tokens}")
        return ids

    def _pad(self, rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """A left-padded batch of prompts as host tensors (ids, mask, position ids), pinned when the model is
        on CUDA. Position ids are None when no row is padded (batch 1: transformers' default arange is
        the same) or with pad_positions off."""
        import torch  # noqa: PLC0415

        width = max(len(r) for r in rows)
        positions = None
        if self.pad_positions and any(len(r) < width for r in rows):
            positions = torch.tensor(left_padded_positions([len(r) for r in rows], width), dtype=torch.long)
        pad = self.tokenizer.pad_token_id  # ty: ignore[unresolved-attribute]
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, width - len(r) :] = torch.tensor(r, dtype=torch.long)
            mask[i, width - len(r) :] = 1
        if self.device.type == "cuda":
            ids, mask = ids.pin_memory(), mask.pin_memory()
            positions = positions.pin_memory() if positions is not None else None
        return ids, mask, positions

    def _last_logits(self, rows: list[list[int]]) -> torch.Tensor:
        """Last-position logits for a left-padded batch of prompts, one forward pass."""
        return self._forward(*self._pad(rows))

    def _forward(self, ids: torch.Tensor, mask: torch.Tensor, positions: torch.Tensor | None) -> torch.Tensor:
        import torch  # noqa: PLC0415

        ids = ids.to(self.device, non_blocking=True)
        mask = mask.to(self.device, non_blocking=True)
        kwargs: dict[str, object] = {"input_ids": ids, "attention_mask": mask, "use_cache": False}
        if positions is not None:
            kwargs["position_ids"] = positions.to(self.device, non_blocking=True)
        if "logits_to_keep" in inspect.signature(self.model.forward).parameters:
            kwargs["logits_to_keep"] = 1
        with self.lock, torch.inference_mode():
            logits = self.model(**kwargs).logits[:, -1, :].float()
        if not isinstance(logits, torch.Tensor):
            raise TypeError("model returned no logits")
        return logits

    def direct_prompt(self, state: str, row: Row) -> str:
        """The direct-mode chat prompt, thinking disabled. With `close_think`, a prompt the template ends in
        an open `<think>` (a pure reasoning model's template ignores enable_thinking) gets an empty thought,
        so the letters are read at the answer slot, not at the start of a thought."""
        prompt = self.tokenizer.apply_chat_template(  # ty: ignore[unresolved-attribute]
            direct_messages(state, row), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return close_think(str(prompt)) if self.close_think else str(prompt)

    def scores(self, state: str, row: Row) -> list[float]:
        if self.mode == "direct":
            prompt = self.direct_prompt(state, row)
            logits = self._last_logits([self._checked(self.encode(prompt))])[0]
            return [float(logits[t]) / self.temperature for t in self.letter_ids[: len(row.options)]]
        if self.yes_no is None:
            raise RuntimeError("reranker mode needs the yes/no token ids")
        pairs = [self._checked(self.encode(rerank_text(state, row, o))) for o in row.options]
        no, yes = self.yes_no
        logits = self._last_logits(pairs)
        return [float(x) / self.temperature for x in (logits[:, yes] - logits[:, no]).cpu()]

    def decide(self, state: str, questions: Mapping[str, object]) -> dict[str, object]:
        rows = {key: to_row(q, self.max_options) for key, q in questions.items()}
        return {key: answer(row, self.scores(state, row)) for key, row in rows.items()}

    def decide_batch(self, requests: Sequence[tuple[str, Mapping[str, object]]]) -> dict[str, int]:
        """Every request's questions as rows of one left-padded forward (benchmarks/batch_sweep.py, direct
        mode only): the option-letter logits are copied to the host, the softmax is skipped."""
        return self.run_batch(self.prepare_batch(requests))

    def prepare_batch(self, requests: Sequence[tuple[str, Mapping[str, object]]]) -> Prepared:
        """decide_batch's host half: chat template, tokenize, left-pad into host tensors."""
        if self.mode != "direct":
            raise ValueError("decide_batch supports semif mode = direct only")
        prompts: list[list[int]] = []
        for state, questions in requests:
            for q in questions.values():
                row = to_row(q, self.max_options)
                prompt = self.direct_prompt(state, row)
                prompts.append(self._checked(self.encode(prompt)))
        ids, mask, positions = self._pad(prompts)
        return Prepared(
            ids=ids,
            mask=mask,
            positions=positions,
            decisions=len(prompts),
            real_tokens=sum(len(p) for p in prompts),
        )

    def answer_batch(self, requests: Sequence[tuple[str, Mapping[str, object]]]) -> list[dict[str, object]]:
        """decide_batch with the answers: the same left-padded forward, then decide's softmax per question,
        one {key: answer} per request (batch_check compares them with decide's)."""
        self.run_batch(self.prepare_batch(requests))
        if self.last_letter_logits is None:
            raise RuntimeError("run_batch left no letter logits")
        return batch_answers(requests, self.last_letter_logits.tolist(), self.max_options, self.temperature)

    def prompt_tokens(self, state: str, questions: Mapping[str, object]) -> list[int]:
        """Prompt length per question, as prepare_batch tokenizes it (batch_check's padding per row)."""
        return [
            len(self.encode(self.direct_prompt(state, to_row(q, self.max_options))))
            for q in questions.values()
        ]

    def letter_logits(self, requests: Sequence[tuple[str, Mapping[str, object]]]) -> list[list[float]]:
        """Every decision's option-letter logits (all 26 letters) from one batched forward
        (benchmarks/readout.py)."""
        self.decide_batch(requests)
        if self.last_letter_logits is None:
            raise RuntimeError("run_batch left no logits")
        return [[float(x) for x in row] for row in self.last_letter_logits.tolist()]

    def pin_batch(self, prepared: Prepared) -> Prepared:
        """Page-lock the host tensors so run_batch's non_blocking copy is a true async copy (overlapped)."""
        positions = prepared.positions.pin_memory() if prepared.positions is not None else None
        return replace(
            prepared, ids=prepared.ids.pin_memory(), mask=prepared.mask.pin_memory(), positions=positions
        )

    def run_batch(self, prepared: Prepared) -> dict[str, int]:
        """decide_batch's device half: copy in, one forward, the option-letter logits back to the host."""
        logits = self._forward(prepared.ids, prepared.mask, prepared.positions)
        self.last_letter_logits = logits[:, self.letter_ids].cpu()
        return {"decisions": prepared.decisions, "real_tokens": prepared.real_tokens}

    def profile_info(self) -> dict[str, object]:
        if self.recorder is None:
            self.recorder = profiling.ForwardRecorder(self.model)
        return {"config": self.hf_config, "head_bytes": 2, "ceilings": self.ceilings}

    def take_forwards(self) -> list[dict[str, object]]:
        return [] if self.recorder is None else self.recorder.take()

    def count_flops(self, state: str, questions: Mapping[str, object]) -> float:
        return profiling.count_flops(lambda: self.decide(state, questions))[1]

    def profiler(self, on: bool) -> None:
        """Open/close the CUDA profiler range Nsight Compute records (`s1 ncu`)."""
        import torch  # noqa: PLC0415

        torch.cuda.synchronize()
        (torch.cuda.profiler.start if on else torch.cuda.profiler.stop)()

    def run_info(self) -> dict[str, Scalar]:
        return {f"env_{k}": v for k, v in profiling.kernel_env(self.model).items()}

    def close(self) -> None:
        """Drop the weights and free the GPU, so the next run in this process can load."""
        import gc  # noqa: PLC0415

        import torch  # noqa: PLC0415

        if self.recorder is not None:
            self.recorder.close()
        self.recorder = None
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def close_think(prompt: str) -> str:
    """`prompt` with an open trailing `<think>` closed by an empty thought (LFM2.5's `<think>...</think>`)."""
    return prompt + "</think>" if prompt.endswith("<think>") else prompt


def single_token(tokenizer: object, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)  # ty: ignore[unresolved-attribute]
    if len(ids) != 1 or tokenizer.decode(ids) != text:  # ty: ignore[unresolved-attribute]
        raise ValueError(f"{text!r} is not one round-trip token")
    return int(ids[0])


def build(spec: ModelSpec, settings: dict[str, Scalar]) -> SemIf:
    import transformers  # noqa: PLC0415

    mode = get_str(settings, "mode", "direct")
    if mode not in ("direct", "reranker"):
        raise ValueError(f"semif mode must be direct or reranker, got {mode!r}")
    name = spec.repo.rpartition("/")[2]
    model_dir = gpu.local_dir(settings, "model_dir", name, gpu.download_hint(spec.repo, spec.revision, name))
    device = gpu.cuda_device(settings, spec.name)
    ceilings = (
        profiling.measure_ceilings(str(device)) if get_bool(settings, "measure_ceilings", False) else {}
    )
    tok = transformers.AutoTokenizer.from_pretrained(model_dir)
    if tok is None:
        raise RuntimeError(f"no tokenizer in {model_dir}")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    config = transformers.AutoConfig.from_pretrained(model_dir)
    cls = transformers.AutoModelForCausalLM
    if config.model_type in ("qwen3_5", "qwen3_5_text"):  # the VLM checkpoint's text tower, as upstream
        cls, config = transformers.Qwen3_5ForCausalLM, config.get_text_config()
    elif config.model_type == "lfm2_vl":  # the whole VLM (vision tower idle): its forward takes text alone
        cls = transformers.AutoModelForImageTextToText
    load_kw: dict[str, object] = {}
    if experts := get_str(settings, "semif_experts_implementation", ""):  # "" = transformers' default
        load_kw["experts_implementation"] = experts
    loaded: object = cls.from_pretrained(
        model_dir,
        config=config,
        dtype=gpu.torch_dtype(settings),
        device_map={"": str(device)},
        output_loading_info=True,
        **load_kw,
    )
    if not isinstance(loaded, tuple):
        raise TypeError("from_pretrained ignored output_loading_info")
    model, info = loaded
    if bad := {k: v for k, v in info.items() if k in ("missing_keys", "mismatched_keys", "error_msgs") and v}:
        raise RuntimeError(f"{model_dir}: incomplete load {bad}")
    letters = [single_token(tok, c) for c in LETTERS]
    if len(set(letters)) != len(letters):
        raise ValueError("option letters collide")
    return SemIf(
        tokenizer=tok,
        model=model.eval(),
        mode=mode,
        device=device,
        max_tokens=get_int(settings, "max_prompt_tokens", 16384),
        max_options=get_int(settings, "semif_max_options", 16),
        letter_ids=letters,
        yes_no=(single_token(tok, "no"), single_token(tok, "yes")) if mode == "reranker" else None,
        temperature=get_float(settings, "semif_temperature", 1.0),
        close_think=get_bool(settings, "semif_close_think", False),
        pad_positions=get_bool(settings, "semif_pad_positions", True) and config.model_type != "lfm2_vl",
        hf_config=dict(config.to_dict()),
        ceilings=ceilings,
    )


class SemIfBackend:
    def build(self, spec: ModelSpec, settings: dict[str, Scalar]) -> SemIf:
        return build(spec, settings)
