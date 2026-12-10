# Experiment 5: HF transformers eager vs vLLM for one decision model (2026-12-08)

**Question.** How much of the gap between a decision model and the GPU's matmul ceiling (677 TFLOP/s bf16,
measured on the H100) comes from what the workload needs, and how much from HF transformers' eager
implementation? Does the "not memory-bound at steady state" claim survive on an efficient stack?

**Setup.** `qwen3-8b.zeroshot` (SemIf direct readout: one chat prompt per question, softmax over the
option-letter logits at the first generated position, no decode) run two ways on the same decision states:

- **HF eager**: the existing `semif` backend. transformers 5.17 with SDPA attention, left-padded batches, one
  forward per batch.
- **vLLM**: the new `vllm_offline` backend (`qwen3-8b.zeroshot-vllm`). vLLM 0.29.0's offline `LLM`, fed the
  same prompt token ids. It returns the 26 letter logits raw via `SamplingParams(max_tokens=1,
  logprob_token_ids=...)` with `logprobs_mode="raw_logits"`. The engine runs FlashAttention (FA3), torch.compile
  (inductor) with piecewise and full CUDA graphs, and packed variable-length batches with no padding. Prefix
  caching and async scheduling are off, chunked prefill uses 16,384 tokens per step, and the engine core runs
  in-process so the kernel trace sees its kernels. Every flag is in each record's `invariants`.

Both stacks ran in **one Modal container per GPU** (eager first, then vLLM), so they share the host CPU (Intel
family 6 model 207 on all four containers). The rows and settings are the existing records':
`configs/batch_sweep_ref.toml` for 128 and 1,024 tokens (64 rows), and `configs/length_sweep_qwen3_s4096.toml`
for 4,096 tokens (32 rows with states ≥16k tokens, cut to 4,096). Every run used code commit `8033549`
(smoke: `f9f53df`) and `gpu_metrics = "detailed"`.
Configs: `configs/hf_vs_vllm_{smoke,short,long}.toml`. Tables: `uv run python scripts/hf_vs_vllm.py`.
Modal spend: about $5 (smoke plus two sweeps on H100 and H200).

Throughput is quoted at each stack's steady-state batch from `report_steady.steady`: B\* if some batch is
≥95% kernel-busy and within 5% of the fastest, else the throughput plateau (the smallest batch within 5% of
the fastest). **Useful TFLOP/s** counts only real tokens: decisions/s × the cost model's GFLOP per decision.
Eager's own `tflops_wall` also counts its left padding, which is 16–40% of tokens at 128-token states. **In
kernel time** is useful TFLOP/s ÷ kernel_busy: what the GPU achieves while a kernel is running.

## Results

| Stack | GPU | State | Steady batch | kernel_busy | Decisions/s | Useful TFLOP/s | % of 677 | In kernel time | Eager padding |
|---|---|---|---|---|---|---|---|---|---|
| HF eager | H100 | 128 | 2 (plateau) | 0.79 | 50.4 | 277 | 41% | 351 (52%) | 16% |
| HF eager | H100 | 1,024 | 1 (plateau) | 0.95 | 21.0 | 391 | 58% | 413 (61%) | 0% |
| HF eager | H100 | 4,096 | 1 (plateau) | 0.92 | 6.3 | 421 | 62% | 457 (67%) | 0% |
| HF eager | H200 | 128 | 4 (B\*) | 0.98 | 49.9 | 274 | 41% | 279 (41%) | 32% |
| HF eager | H200 | 1,024 | 1 (plateau) | 0.93 | 21.3 | 395 | 58% | 427 (63%) | 0% |
| HF eager | H200 | 4,096 | 1 (plateau) | 0.92 | 6.6 | 445 | 66% | 481 (71%) | 0% |
| **vLLM** | H100 | 128 | 8 (plateau) | 0.86 | **100.5** | **552** | **82%** | 644 (95%) | – |
| **vLLM** | H100 | 1,024 | 4 (plateau) | 0.92 | **31.0** | **576** | **85%** | 628 (93%) | – |
| **vLLM** | H100 | 4,096 | 1 (plateau) | 0.89 | **8.3** | **555** | **82%** | 622 (92%) | – |
| **vLLM** | H200 | 128 | 8 (plateau) | 0.86 | **101.5** | **558** | **82%** | 649 (96%) | – |
| **vLLM** | H200 | 1,024 | 2 (plateau) | 0.87 | **30.0** | **557** | **82%** | 642 (95%) | – |
| **vLLM** | H200 | 4,096 | 1 (plateau) | 0.87 | **8.5** | **570** | **84%** | 652 (96%) | – |

| State | vLLM / eager, H100 | vLLM / eager, H200 | H200/H100, eager | H200/H100, vLLM |
|---|---|---|---|---|
| 128 | **2.00x** | **2.04x** | 0.99 | 1.01 |
| 1,024 | **1.47x** | **1.41x** | 1.01 | 0.97 |
| 4,096 | **1.32x** | **1.28x** | 1.06 | 1.03 |

Records: 128/1,024 `20261209-002245-79541430` (eager H100), `-002613-58e5052f` (vLLM H100), `-002249-4cd9cff5`
(eager H200), `-002620-dbbfbf95` (vLLM H200). 4,096 `20261209-002245-60f3605a`, `-002633-2ab50ed2`,
`-002244-c4eafff2`, `-002614-1392c2c9`. Smoke: `20261209-001720-4950ca5a`, `-001826-1894c4bf`.

Full sweeps (decisions/s, with kernel_busy in parentheses):

| Stack | GPU | State | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|---|---|---|---|
| HF eager | H100 | 128 | 42.0 (0.80) | 50.4 (0.79) | 47.9 (0.98) | 47.0 (1.00) | 47.2 (0.94) | 44.4 (0.98) | 45.3 (0.97) |
| vLLM | H100 | 128 | 68.9 (0.85) | 87.9 (0.78) | 95.9 (0.84) | 100.5 (0.86) | 102.6 (0.86) | 102.0 (0.86) | 98.5 (0.84) |
| HF eager | H100 | 1,024 | 21.0 (0.95) | 18.7 (0.89) | 18.2 (0.98) | 18.0 (0.98) | 18.0 (0.95) | 17.4 (0.97) | 16.8 (0.97) |
| vLLM | H100 | 1,024 | 24.1 (0.76) | 29.3 (0.85) | 31.0 (0.92) | 31.7 (0.92) | 31.0 (0.91) | 31.2 (0.91) | 30.6 (0.91) |
| HF eager | H100 | 4,096 | 6.3 (0.92) | 5.0 (0.96) | 5.2 (1.00) | 5.3 (0.98) | 5.3 (0.97) | 5.2 (0.97) | – |
| vLLM | H100 | 4,096 | 8.3 (0.89) | 8.6 (0.92) | 8.6 (0.93) | 8.6 (0.93) | 8.6 (0.93) | 8.6 (0.93) | – |
| HF eager | H200 | 128 | 39.1 (0.71) | 48.8 (0.75) | 49.9 (0.98) | 48.7 (1.00) | 48.6 (0.93) | 45.4 (0.96) | 46.4 (0.97) |
| vLLM | H200 | 128 | 71.6 (0.86) | 88.2 (0.78) | 96.6 (0.84) | 101.5 (0.86) | 102.2 (0.85) | 102.4 (0.89) | 101.1 (0.89) |
| HF eager | H200 | 1,024 | 21.3 (0.93) | 19.4 (0.89) | 18.5 (0.97) | 18.5 (0.98) | 18.4 (0.95) | 17.9 (0.96) | 17.2 (0.97) |
| vLLM | H200 | 1,024 | 27.0 (0.84) | 30.0 (0.87) | 31.0 (0.92) | 31.4 (0.90) | 30.1 (0.89) | 30.5 (0.92) | 30.0 (0.91) |
| HF eager | H200 | 4,096 | 6.6 (0.92) | 5.2 (0.96) | 5.3 (0.99) | 5.5 (0.98) | 5.5 (0.97) | 5.3 (0.97) | – |
| vLLM | H200 | 4,096 | 8.5 (0.87) | 8.7 (0.91) | 8.5 (0.93) | 8.6 (0.93) | 8.5 (0.93) | 8.5 (0.93) | – |

### 1. How much faster is vLLM?

At each stack's steady-state batch, vLLM is **2.0x faster at 128-token states, 1.4–1.5x at 1,024 and
1.3x at 4,096**, on both GPUs. It reaches **82–85% of the 677 TFLOP/s ceiling** in useful work at every
length. Eager reaches 41% at 128, 58% at 1,024 and 62–66% at 4,096.

The gain shrinks with length because eager loses less at long states. At 128 tokens eager pays for left
padding (16–32% of its tokens) and for host time (kernel_busy 0.79 at its plateau), and its kernels are small.
At 4,096 tokens eager runs batch 1, with no padding and large GEMMs. vLLM's throughput is nearly flat in batch
once a step holds a few thousand tokens (B ≥ 8 at 128, B ≥ 4 at 1,024, any B at 4,096).

**vLLM never reaches 95% kernel-busy** (its best is 0.93), so the rule falls back to the throughput plateau
for every vLLM row. The idle 7–14% is the engine's per-step host work: scheduling, building the packed
inputs, and the sampler's sync and copy-back. Each `generate` call is synchronous and the engine is
in-process, so nothing overlaps it. A server that streams requests continuously would hide some of it. The
eager reproduction is close to the existing records: H100 128 B\*=4 47.9 vs 46.4, H200 1,024 B=1 21.3 vs 21.4,
H100 4,096 B=1 6.3 vs 6.3. H100 1,024 B=1 is +12% (21.0 vs 18.8), on a different host CPU (Intel model 207 vs
AMD), which is the known Modal host-CPU effect. The rule picks plateau B=2 for H100 eager at 128 here, against
B\*=4 in the table: B=4 reaches 0.98 busy but is 5.0% slower than B=2. That is right at the rule's 5% edge.

### 2. Is vLLM still not memory-bound?

**Yes.** The H200 has 1.43x the H100's memory bandwidth on the same GH100 compute. Under vLLM the H200/H100
throughput ratio is **0.97–1.03** at steady state (eager: 0.99–1.06), far from the ~1.4 that memory-bound
work would show. vLLM's kernels run at **92–96% of the matmul ceiling while busy**. The workload is
compute-bound on the matmul roofline, and the efficient stack makes that clearer, not weaker.

### 3. Do the two stacks give the same answers?

Compared with eager at batch 1, on the readout benchmark's rows (64 at 128/1,024, 32 at 4,096; the softmax
over each question's options):

| State | Compared with eager B=1 | max abs dp | mean abs dp | top-answer flips |
|---|---|---|---|---|
| 128 | eager B=64 | 0.056 | 0.0041 | 0/64 |
| 128 | vLLM B=1 / B=64 | 0.063 / 0.063 | 0.0044 / 0.0045 | 0/64 |
| 1,024 | eager B=64 | 0.064 | 0.0093 | 2/64 |
| 1,024 | vLLM B=1 / B=64 | 0.169 / 0.169 | 0.0116 / 0.0116 | 3/64 |
| 4,096 | eager B=32 | 0.244 | 0.0128 | 1/32 |
| 4,096 | vLLM B=1 / B=32 | 0.277 / 0.277 | 0.0182 / 0.0182 | 1/32 |

(H100 shown. H200 is the same to three decimals except vLLM B=1 at 128: mean 0.0036.)

**vLLM differs from eager B=1 about as much as eager differs from itself at a larger batch.** The mean shift
is ≤0.02 and 4 of 160 top answers flip. Every flip is a near-tie: the reference's top two options are within
0.0–0.23 of each other, and one is an exact tie. The cause is bf16 rounding of the LM head's output. Logits
here sit around 30–65, where one bf16 step is 0.25–0.5, so any kernel difference can swap two near-equal
options. **vLLM is batch-invariant on these rows**: B=1 and B=64 give identical logits at 1,024 and 4,096
(max |dp| 0.008 at 128), because packed batches have no padding. Eager's answers move with batch shape
(experiment 1).

## What this means

- **Roughly half to two-thirds of eager's gap to the ceiling is implementation.** Eager leaves 34–59 points
  of the 677 ceiling unused; vLLM recovers 18–41 of them (128: 41% → 82%; 1,024: 58% → 85%; 4,096: 62–66%
  → 82–84%). The rest of vLLM's gap is mostly host time (kernel_busy 0.86–0.93), not slow kernels: in kernel
  time vLLM runs at 92–96% of the ceiling, against eager's 41–71%. This matches experiment 3's counters, where
  eager's matmuls were efficient but only 32–53% of kernel time, the rest being small unfused elementwise and
  norm kernels. vLLM's torch.compile fuses those, and its packed batches drop eager's padding.
- **The not-memory-bound claim survives on an efficient stack.** With overhead removed, a dense 8B decision
  model runs at ~93–96% of the H100's matmul ceiling inside kernels, and the H200's 1.43x bandwidth buys
  0–3%. Prefill-plus-one-token decisions are compute-bound at steady state from 128 to 4,096 tokens.
- **For the paper's steady-state numbers:** eager figures understate what the hardware does on this workload
  by 1.3–2x. Compare models within one stack, and read cross-GPU ratios the same way on either stack (they
  agree).
- **Caveats.** One model (dense Qwen3-8B), offline synchronous batches, no request arrival process. The 677
  ceiling is our GEMM microbenchmark on the H100, also used for the H200 (same compute). Useful FLOPs come from
  the cost model (`s1.flops`). For vLLM rows, `gpu_ms`/`tflops` equal the wall figures and `mb`/`gbs`/
  `intensity` count weights once per prompt: no per-forward hook exists, see `backends/vllm_offline.py`.
