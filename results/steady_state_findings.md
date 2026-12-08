From the records of 2026-11-09 to 2026-11-19.

- **OpenJev reaches steady state at concurrency 8 on every big GPU.** Per-GPU utilization goes from 64-70% at concurrency 1 (93% on the A100) to 98-99.7% at 8, and questions/s rises by at most 3.5% beyond that while mean latency doubles with each step. At concurrency 8 it answers **2.22 q/s on the A100 80GB PCIe, 6.77 on the H100, 7.03 on the H200 and 12.60 on the B200**, with accuracy 78.6-78.9% on all four (1,000 questions each).
- **H200 = H100 + 4%, B200 = 1.86x H100.** The H200 has the H100's compute and 1.4x its memory bandwidth, so near-equal throughput at full utilization says OpenJev on full JEVal states is not memory-bandwidth-bound: prefill compute sets the speed.
- **Few batch series reach B\*.** Of the batch models, only Qwen3-8B, Kev-4B and the two 9B models reach kernel_busy >= 0.95 at a batch that has stopped gaining throughput: Qwen3-8B (B\* 4 on H100 and H200 at 128 tokens, 1 on the A100), Kev-4B on the L4 (B\* 8 at 128 tokens) and the A100 (16), and the 9B models on the L4 (B\* 2 for JevK5-9B at 128 tokens, 1 at 1024). Under the 2026-12-08 rule (below), Qwen3-8B at 1024 tokens on the H100, H200 and B200, and Qwen3-8B and Qwen3.5-9B on the L4 at 128 tokens, are plateau picks: their fastest batch is just under 0.95 busy. Laya never reaches 95% in any mode on any GPU (best 0.92, on the L4): its throughput levels off while the GPU still idles between kernels.
- **LFM2-8B-A1B is held back by host prep, not the GPU.** With inline prep it levels off at kernel_busy 0.87 (H100, H200) to 0.92-0.93 (B200, A100). Pretokenized on the H100, the same model reaches **0.97 at B\* = 32 (128 tokens, 120 decisions/s) and 0.98 at B\* = 16 (1024 tokens, 49/s)**, 10-17% more throughput than inline's plateau. Forcing the eager expert loop instead of grouped_mm costs more than prep does: kernel_busy 0.66-0.71 at B = 64 and still rising, so its B\* lies past the largest batch run.
- **On the L4 every candidate saturates the GPU at small batches**, so the choice is about accuracy. Kev-4B (fused + graphs) is both the most accurate (70.9%) and the fastest candidate at 128 tokens (15 decisions/s at B\* = 8; LFM2 13, the 9B models 5-6). d1-3B is next (65.3%) but has no batched path. Qwen3.5-9B and JevK5-9B score 56.6% with 49 of 200 invalid (75.0% on the answered rows, approximate); they also run out of memory at B = 64 (128 tokens) and B = 32 (1024 tokens). LFM2 is least accurate (42.9%, ECE 0.315) and just misses B\* (kernel_busy 0.947 at B = 4).

### Read with care

- The two speed units do not mix: batch rows are decisions/s on 128- and 1024-token states, and OpenJev rows are questions/s on full JEVal states (up to 16k tokens).
- The A100s differ: the 2026-11-19 runs are on an **A100 80GB PCIe** (300 W), the 2026-11-08 runs and all batch records on an **A100-SXM4-80GB** (400 W). The 11-08 SXM4 run's 2.49 q/s at concurrency 8 (200 questions) does not compare directly with the PCIe card's 2.22 (1,000 questions).
- **Kev-4B at 1024 tokens on the H100, H200 and B200 sits at kernel_busy 0.22-0.32 and 10-14 decisions/s at every batch size**, no faster than on the A100 (0.82-0.86, 14/s). Batching does not help it there, so something outside the GPU limits it. It needs a trace before any claim about it.
- Qwen3.5-9B and JevK5-9B have identical JEVal accuracy and invalid counts (56.6%, 49/200) with different ECE (0.103 vs 0.075), and near-identical batch curves. That is plausible for a fine-tune of the same base, but it is worth checking that the runs loaded different weights.

### B\* per model x GPU (records to 2026-11-22)

B\* at 128 / 1024 tokens under the rule of 2026-11-19 (only larger batches could beat a pick); "none (x)" = no batch reaches kernel_busy 0.95 without a larger one beating it by 5%, x = best kernel_busy. Inline prep unless noted. The current table, under the 2026-12-08 rule, is in `docs/steady_state_batch.md`.

- **lfm2-8b-a1b**, overlapped prep: A100 PCIe 32 / 32 · H100 32 / 16 · H200 32 / 8 · B200 32 / 16. L4 (inline): none (0.95) / none (0.94), OOM at 32-64 (1024 tokens).
- **qwen3-8b**: L4 4 / 1 · A100 SXM4 1 / 1 · H100 4 / 4 · H200 4 / 4 · B200 none (0.97, still gaining) / 4.
- **kev-4b.hybrid**: L4 8 / 1 · A100 SXM4 16 / none (0.86) · H100, H200, B200 none (0.90-0.97 at B = 1) / none (0.26-0.32).
- **kev-4b.qwen3**: L4 none (0.86 at B = 1; batching is slower, 13 -> 11 decisions/s) / 1.
- **qwen35-9b**: L4 4 / 1. **jevk5-9b**: L4 2 / 1.
- **olmoe-1b-7b**: L4 none (0.93; throughput peaks at B = 4, 15/s) / 1, OOM at 32-64 (1024 tokens).
- **laya.english**: none on every GPU (best 0.95 on the L4 at B = 64 / 0.90). **laya.multilingual**: L4 none (0.86) / none (0.85).
- **granite4-h-tiny**: cannot batch on the L4. Without mamba-ssm/causal-conv1d (`env_mamba_ssm = absent`), transformers' plain-torch Mamba2 scan allocates ~9 GiB per row: B = 1 runs at 0.5 decisions/s (128 tokens), and every B >= 2 (and B = 1 at 1024 tokens) runs out of memory. It needs the fused kernels in the image before it can be swept.
- **elephant-1, bongard-mini, d1-3B (text)**: cannot batch. No `decide_batch` yet. d1's packed path in PR #18 already takes text requests, so its text path needs only that PR plus a config; bongard needs per-row encoder states (its runtime assumes one shared state); elephant needs a batched op in its worker protocol.

**Host prep, three ways on one H100** (records 20261122-175101/-175309/-175440): inline never reaches 0.95 (0.90 at B = 64), while pretokenized and **overlapped** (batch i+1 prepared on a CPU thread while batch i runs, prep kept in the wall time) both reach B\* 32 / 16 at 121 / 49 decisions/s. Overlapping hides the prep completely from B = 4 up (mean wait 0.01 ms at B = 64), so the pretokenized numbers are what a serving loop gets.

### Long states, 4k-16k tokens (experiment 4, records of 2026-12-08)

Full analysis: `results/length_findings.md`. qwen3-8b and LFM2 on the L4 and the H100, one batch sweep per
length:

- **No crossover to memory-bound up to 16,384 tokens.** Measured: the memory controller stays 30-58% busy,
  the GPUs run power-limited, achieved FLOP/s holds or rises (qwen3-8b on the H100 350 → 460 TFLOP/s), and
  per-token throughput is flat or falls only by the added attention work. Modeled intensity rises ~11x from 1k
  to 16k, so the trend points away from memory-bound; the model overstates real DRAM intensity 5-30x (ncu,
  experiment 3), so its absolute distance from the ridge is not evidence.
- **Not overhead-bound either.** At >= 4k tokens one request fills the GPU: kernel_busy at B = 1 is 0.90-1.01
  everywhere.
- **The best batch shrinks to 1.** B = 1 is the fastest batch in 11 of 12 series. A padded batch runs 10-21%
  slower per decision at 4k, 16-33% at 8k and 28-53% at 16k (LFM2 on the H100 at 4k: within 3%), most likely a
  masked-attention kernel (untraced).
- **The B\* rule now also compares against smaller batches (2026-12-08).** The old rule only checked larger
  ones, so where B = 1 was just under 0.95 busy it picked a larger batch 17-33% slower (five long-state picks).
  A pick must now be within 5% of the fastest batch. That changed ten table entries, all to B = 1 or 2, most of
  them now plateau picks: qwen3-8b at 1024 tokens on the H100, H200 and B200 (4 → 1); qwen3-8b and qwen35-9b on
  the L4 at 128 (4 → 2); and the five long-state picks.
