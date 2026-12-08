# Long states: does steady state stop being compute-bound? (experiment 4, 2026-12-08)

**Question.** Every steady-state point so far (128- and 1,024-token states) is compute-bound. Real JEVal
states run to ~16k tokens, where attention grows and memory shrinks the batch. Is there a state length where a
decision model at its steady-state batch becomes memory-bound (or overhead-bound)?

**Answer: no crossover up to 16,384 tokens, on either GPU, for either model.** What we measured:
- the memory controller stays 30-58% busy at every length;
- the GPUs run power-limited;
- achieved FLOP/s holds or rises with length;
- per-token throughput is flat, or falls only by the added attention work;
- the GPU stays 92-101% kernel-busy at B = 1, so it is not overhead-bound either.

Modeled intensity (FLOP/byte against compulsory traffic) rises ~11x from 1k to 16k tokens. That direction should
hold, but the model overstates real DRAM intensity by 5-30x (experiment 3's ncu counters), so it says nothing
about the absolute distance from the ridge.

What changes with length is not the bound but the best batch: **at 4k-16k tokens B = 1 is the fastest batch in
11 of 12 series.** Padded batches lose 10-53% per decision, and memory caps the batch on the L4.

## Setup

- **Runs:** `configs/length_sweep_{qwen3,lfm2}_s{4096,8192,16384}.toml`, one run per model x GPU x length.
- **Hardware:** Modal L4 and H100 SXM, one GPU each.
- **Models:** qwen3-8b.zeroshot (dense 8B, inline prep) and lfm2-8b-a1b.zeroshot (MoE, ~1.5B active; short conv
  plus 6 attention layers; overlapped prep).
- **Benchmark:** `batch`, with B = 1-16 (qwen3) or 1-32 (LFM2).
- **Rows:** the same 32 JEVal rows (state >= 16,384 reference tokens) cut to each length; at least 16 decisions
  per point.
- **Attention:** transformers 5.17 with `attn_implementation = sdpa` (no flash-attn package); torch 2.13.
- **Baselines:** the 128- and 1,024-token points are the steady-state table's records; see "Read with care" for
  how they differ.
- **Ridges:** measured on these Modal cards (`roofline_findings.md`). They are quoted for scale only: the
  intensity column is modeled, not measured (see below).
  - L4: 57 TFLOP/s, ridge ~245 FLOP/byte;
  - H100: 677 TFLOP/s, 2,980 GB/s, ridge ~227 FLOP/byte.

## The numbers

Columns:
- **B\*:** the steady-state rule as of 2026-12-08: the smallest batch >= 95% kernel-busy that no other batch,
  larger or smaller, beats by 5%. "plateau B" = no batch qualifies, and B is the smallest within 5% of the
  fastest.
- **Best B:** the fastest batch.
- **Modeled I:** FLOP/byte at B = 1 against compulsory traffic only (`s1.flops`). Bytes are a lower bound, so
  this overstates real DRAM intensity: ncu measures qwen3-8b at 128 tokens at ~377 FLOP/byte on the H100 and
  ~315 on the L4, where the model gives thousands. Read the column for its trend with length, not against the
  ridge.
- **Mem-ctl %:** nvidia-smi memory-controller utilization, pooled over the run.
- **Max B that fits:** the largest batch that did not run out of memory.

| Model | GPU | State tokens | B\* | Best B | kernel_busy at B=1 | Decisions/s (best) | Tokens/s (best) | TFLOP/s wall (best) | Modeled I at B=1 | Mem-ctl % | Max B that fits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-8b | L4 | 1,024 | 1 | 1 | 1.08 | 2.19 | 2,852 | 41 | 1,168 | 53 | 16 |
| qwen3-8b | L4 | 4,096 | 1 | 1 | 0.99 | 0.61 | 2,710 | 41 | 3,774 | 47 | 8 |
| qwen3-8b | L4 | 8,192 | 1 | 1 | 1.01 | 0.30 | 2,559 | 42 | 6,961 | 54 | 4 |
| qwen3-8b | L4 | 16,384 | 1 | 1 | 1.00 | 0.14 | 2,310 | 44 | 12,677 | 52 | 2 |
| qwen3-8b | H100 | 1,024 | plateau 1 | 1 | 0.86 | 18.8 | 24,488 | 350 | 1,168 | 32 | 64+ |
| qwen3-8b | H100 | 4,096 | plateau 1 | 1 | 0.93 | 6.33 | 27,965 | 425 | 3,774 | 30 | 16+ |
| qwen3-8b | H100 | 8,192 | plateau 1 | 1 | 0.948 | 3.14 | 26,958 | 443 | 6,961 | 34 | 16+ |
| qwen3-8b | H100 | 16,384 | 1 | 1 | 0.96 | 1.43 | 24,332 | 460 | 12,677 | 40 | 16+ |
| lfm2-8b-a1b | L4 | 1,024 (inline) | plateau 1 | 2 | 0.94 | 5.61 | 8,012 | 23 | 224 | 53 | 16 |
| lfm2-8b-a1b | L4 | 4,096 | plateau 1 | 1 | 0.92 | 1.92 | 8,534 | 25 | 746 | 41 | 4 |
| lfm2-8b-a1b | L4 | 8,192 | plateau 1 | 1 | 0.92 | 0.94 | 8,113 | 25 | 1,435 | 56 | 4 |
| lfm2-8b-a1b | L4 | 16,384 | plateau 1 | 1 | 0.93 | 0.48 | 8,150 | 27 | 2,762 | 58 | 2 |
| lfm2-8b-a1b | H100 | 1,024 | 16 | 32 | 0.80 | 50.1 | 80,004 | 231 | 224 | 32 | 64+ |
| lfm2-8b-a1b | H100 | 4,096 | 16 | 16 | 0.90 | 15.9 | 76,241 | 226 | 746 | 37 | 32+ |
| lfm2-8b-a1b | H100 | 8,192 | plateau 1 | 1 | 0.93 | 8.69 | 75,035 | 230 | 1,435 | 47 | 32+ |
| lfm2-8b-a1b | H100 | 16,384 | plateau 1 | 1 | 0.948 | 4.46 | 75,751 | 247 | 2,762 | 51 | 16 |

"+" = the largest batch in that sweep ran; the limit is higher. The mem-ctl % of the 1,024-token rows is pooled
over that record's 128- and 1,024-token sweep.

## What we found

### Not memory-bound: the measured evidence

- **The memory controller is never saturated.** nvidia-smi memory-controller utilization is 30-58% at every
  length on both GPUs:
  - on the H100 it rises somewhat with length: qwen3-8b 30 → 40%, LFM2 37 → 51%;
  - on the L4 it is flat at 41-58%.
  - A bandwidth-bound run would sit near 90-100%.
  - The traffic it does see is mostly activations, not weights. Unfused elementwise and norm kernels write
    activations out to DRAM and read them back; experiment 3's ncu counters put them at ~30% of kernel time.
- **The GPUs run power-limited:** the clock drops below max for most of the run.
  - L4: SM clock 1.2-1.6 GHz, throttled in 54-94% of samples, at 52-69 W of its 72 W cap.
  - H100 with qwen3-8b at 16k: 1.72 GHz, 0.93 throttled, 642 W of 700 W.
  - Arithmetic sets the time, and power caps the clock that does it.
- **Achieved FLOP/s holds or rises with length.** This is what a compute-bound workload does as the share of
  dense matmul work grows; it is not what a memory-bound one does.
  - qwen3-8b on the L4: 41 → 44 TFLOP/s, 72-77% of the card's measured 57;
  - qwen3-8b on the H100: 350 → 460 TFLOP/s, 68% of 677 at 16k;
  - LFM2 on the L4: 23 → 27 TFLOP/s;
  - LFM2 on the H100: 231 → 247 TFLOP/s.
- **Per-token throughput is flat, or falls only by the added attention work** (next sections).

### The modeled intensity trend

- **Prefill reads the weights once per pass whatever the length, while attention FLOPs grow with length
  squared.** So modeled FLOP/byte at B = 1 grows ~11x from 1k to 16k tokens:
  - qwen3-8b: 1,168 → 12,677;
  - LFM2: 224 → 2,762.
- **The direction should hold for real traffic.** The activation traffic the model leaves out grows about
  linearly with tokens, like the dense FLOPs, while attention FLOPs grow faster.
- **The absolute numbers should not be read against the ridge.** The model counts compulsory bytes only, and
  ncu measures 5-30x lower real intensity at short states (qwen3-8b at 128 tokens: ~377 FLOP/byte on the H100,
  ~315 on the L4, against modeled thousands). Measured intensity at long states is not available; the
  memory-controller load above is the direct check.

### Not overhead-bound either

- **kernel_busy at B = 1 rises with length**, because each forward has thousands of tokens of GPU work behind
  the same ~2,000 kernel launches:
  - qwen3-8b on the H100: 0.86 (1k) → 0.93 (4k) → 0.96 (16k);
  - LFM2 on the H100: 0.80 → 0.90 → 0.95.
- **On the L4 every long point is 0.92-1.01** at B = 1.
- **The batch-1 host overhead that dominated short states fades by 4k tokens.**
  - At 4k-16k tokens a single request already fills the GPU (at least 0.92 kernel-busy at B = 1 everywhere), as
    the steady-state method wants.
  - Compare 1,024 tokens on the H100, where LFM2 needed B = 16-32 for that.

### Throughput per token: falls a little on the L4, flat on the H100

At the best batch:
- **qwen3-8b on the L4:** tokens/s falls 19% from 1k to 16k (2,852 → 2,310).
  - The FLOPs per token rise ~30% over the same range, because attention over a 16k-token causal state adds ~5
    GFLOP to the 16 of the dense layers.
  - The achieved TFLOP/s rises slightly at the same time, so the slowdown is the added quadratic work, not a new
    bound.
- **qwen3-8b on the H100:** flat at 24-28k tokens/s.
  - It rises 1k → 4k as the GPU fills, then falls 13% to 16k as attention work grows.
- **LFM2:** flat on both GPUs (L4 8.0-8.5k, H100 75-80k tokens/s).
  - Only 6 of its 24 layers are attention, so the quadratic term stays small.
- **H100 over L4 at the best batch:** 8.6x (qwen3-8b, 1k) to 10.5x (16k); LFM2 8.3-9.3x.
  - This approaches the cards' measured compute ratio of 11.9x as the state grows.

### What length does change: the best batch, and batching itself hurts

- **At 4k-16k tokens B = 1 is the fastest batch in 11 of 12 series.** The exception is LFM2 on the H100 at 4,096,
  where B = 16 is 3% faster than B = 1.
- **A padded batch loses more as the state grows.** B = 2 per decision, relative to B = 1:

  | Model, GPU | 4,096 | 8,192 | 16,384 |
  |---|---|---|---|
  | qwen3-8b, L4 | -21% | -32% | -45% |
  | qwen3-8b, H100 | -20% | -33% | -53% |
  | LFM2, L4 | -10% | -16% | -30% |
  | LFM2, H100 | -1% | -16% | -28% |

  Larger batches recover little of the loss. At 1,024 tokens, B = 2 was 3% (H100) to 14% (L4) slower for
  qwen3-8b, and slightly faster than B = 1 for LFM2.
- **Leading explanation: the attention kernel, not the hardware (untraced).**
  - At B = 1 every row has the same length, so no attention mask is needed and SDPA can run its causal fused
    kernel.
  - A padded batch (1-10% padding here) passes an explicit mask, which rules out the flash kernel. The fallback
    kernel computes the full masked square, twice the causal work, and at lower efficiency.
- **Evidence for that explanation:**
  - the loss grows with the attention share: with length, and more for qwen3-8b (36 attention layers) than
    for LFM2 (6);
  - it is the same on the L4 and the H100;
  - B = 2 adds ~200 kernels per forward (qwen3-8b at 16k: 1,971 → 2,167);
  - B = 2 adds only ~2.5 GB of peak memory. Materializing the scores would need ~17 GB per row per layer, so
    the math backend is not involved.
  - The kernel names are not in the records. One nsys or `batch_trace` run at 16k, B = 1 vs B = 2, would confirm
    it.
- **The steady-state rule was changed because of this (2026-12-08, approved by the user).** The earlier rule
  only asked that no *larger* batch be 5% faster. Where B = 1 was just under 0.95 kernel-busy (0.93-0.948), it
  moved to a larger batch even though that was slower:

  | Model, GPU, length | Old pick | B = 1 is faster by |
  |---|---|---|
  | qwen3-8b, H100, 4k | B\* = 4 | 21% |
  | qwen3-8b, H100, 8k | B\* = 2 | 49% |
  | LFM2, H100, 8k | B\* = 8 | 23% |
  | LFM2, H100, 16k | B\* = 2 | 39% |
  | LFM2, L4, 16k | B\* = 2 | 44% |

  - **The new rule:** the pick must also be within 5% of the fastest batch at any size (`report_steady.steady`;
    `vl_batch` uses the same rule). All five now pick a plateau at B = 1: the fastest batch, at 0.93-0.948
    busy.
  - **It also changes five short-state entries** where B = 1 or 2 was faster than the old pick:
    - qwen3-8b at 1,024 tokens on the H100, H200 and B200: 4 → plateau 1;
    - qwen3-8b and qwen35-9b on the L4 at 128 tokens: 4 → plateau 2.
    - Ten entries changed in all; `docs/steady_state_batch.md` has the table.
  - **The cost:** several pairs no longer "reach" steady state. Their fastest batch leaves the GPU 5-14% idle (kernel_busy 0.86-0.948), and
    the table says so instead of quoting a slower batch as steady.
- **Memory caps the batch on the L4.** With 16-17 GB of weights on a 22 GB card:
  - qwen3-8b fits B = 8 at 4k, 4 at 8k and 2 at 16k;
  - LFM2 fits 4, 4 and 2.
  - On the H100 nothing ran out of memory below B = 32 (LFM2 OOMs at 32 at 16k).
  - Since B = 1 is fastest anyway, the cap costs nothing today. It would matter only if the masked-attention
    loss were fixed.

## Read with care

- **The 1,024-token baselines differ in setup from the long runs:**
  - **LFM2 on the L4:** the baseline used inline prep; the long runs used overlapped prep. At 1,024 tokens
    inline prep was within a few % of saturating the L4 (kernel_busy 0.94), and at >= 4k tokens prep is
    negligible next to a 0.5-2 s forward.
  - **Rows:** the baselines drew a 64- or 256-row pool of states >= 1,024 tokens; the long runs drew 32 rows
    of >= 16,384 tokens. The long runs share rows with each other, not with the baselines.
  - **`batch_min_decisions`:** 16 here, 32 in the baselines. Each long point still averages >= 16 decisions of
    0.07-15 s.
  - **Peak memory:** the baselines predate `peak_mb`, so their "max B that fits" comes from the OOM flags alone.
- **Host CPU:**
  - **L4:** the same Intel CPU (family 6 model 85) in every run, baselines included.
  - **H100:** the host varies.
    - qwen3-8b at 1k, 4k and 16k: AMD Milan, the same as its baseline; at 8k: Intel Sapphire Rapids
      (family 6 model 143).
    - LFM2 at 1k, 4k and 16k: Sapphire Rapids, the same as its baseline; at 8k: Emerald Rapids (model 207).
  - Host CPU sets the batch-1 floor at short states (the eager batch-1 time tracks the container's CPU). At >= 4k tokens the GPU is
    >= 0.90 kernel-busy, so the host matters little; the 8k H100 rows are the ones to treat with most care.
- **Mem-ctl % is a run-level average.** It covers every batch size in the run, including OOM attempts, at a
  500 ms sampling interval; the batch benchmark does not sample per point. One length per run is what makes it a
  per-length number at all.
- **Modeled intensity counts compulsory traffic only.** It overstates real DRAM intensity 5-30x (ncu,
  experiment 3). The measured memory-controller load is the check on it here.
- **One sweep per point, so no error bars.** The B = 1 vs B = 2 gaps (10-53%) are well beyond run-to-run noise
  in earlier sweeps (a few %). The 3% LFM2 H100 4k gain is not.

## Records

| Model | GPU | 4,096 | 8,192 | 16,384 |
|---|---|---|---|---|
| qwen3-8b | L4 | 20261208-224621-5303fc4f | 20261208-224626-bd6dddbc | 20261208-224626-3c574647 |
| qwen3-8b | H100 | 20261208-224622-667ad5f5 | 20261208-224624-d52f680f | 20261208-224624-e62dff70 |
| lfm2-8b-a1b | L4 | 20261208-224627-a371a4b5 | 20261208-224621-91bc1ba0 | 20261208-224628-7e852af8 |
| lfm2-8b-a1b | H100 | 20261208-224633-7747674a | 20261208-224619-f86dda7e | 20261208-224625-84241378 |

Baselines at 128 / 1,024 tokens:
- qwen3-8b: L4 20261109-231713-a38ec98c, H100 20261109-211259-b63a8b3e;
- lfm2-8b-a1b: L4 20261119-224843-9162d873 (inline), H100 20261122-175440-dc068906.
