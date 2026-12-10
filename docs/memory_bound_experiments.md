# Is a decision model ever memory-bound? Two H100 vs H200 tests (2026-12-09)

Question: the earlier profiling found decision models prefill-like and compute- or overhead-bound. Two cases
looked as if they could be memory-bound (weights and cache read per forward, little compute): agent loops with a
warm prefix cache, and very short states at batch 1-2. The test is the H200/H100 speedup. H200 has 1.43x the HBM
bandwidth of H100 (measured copy ceilings: 4.03 vs 2.93 TB/s, 1.38x) and the same SMs. A memory-bound forward
should gain ~1.4x. A compute- or latency-bound one gains ~1.0x.

Full write-ups and records: PR #30 (`docs/agent_append_findings.md`) and PR #29 (`docs/exp2_short_states.md`,
`analysis/exp2_summary.txt`). Estimated Modal spend ~$12 in total (ledger estimates, not the bill).

## Results

| Experiment | What ran | H200/H100 | Reading |
|---|---|---|---|
| 1. Agent loop, warm prefix cache (PR #30) | OpenJev 27B bf16, vLLM, prefix cache on, 6144-token state, append 32-256 tokens per decision, 1 or 8 sessions | 0.99-1.03x | Compute-bound. Each decision still computes ~480-660 tokens. |
| 2a. d1-3B, 16-128 tokens, batch 1, graph replay (PR #29) | eager vs compiled | 1.11-1.13x compiled (1.22-1.25x eager, host-confounded) | Not memory-bound; 40% / 33% of the copy ceiling. |
| 2b. Laya 0.4B, 16-128 tokens, batch 1-2, graphs (PR #29) | eager / graphs / compile_graphs | 0.90-1.07x with graphs | Per-kernel latency floor; 9-16% of the ceiling. |

## What they show

1. **Host overhead is real and large.** CUDA-graph replay cuts short-state decisions 3-7x (d1-3B 17 -> 4.6 ms,
   Laya 21 -> 2.9 ms). Eager batch-1 timing mostly measures the CPU launching kernels.
2. **Removing it does not expose a memory-bound regime.** After graphs, H200 gains only 1.05-1.13x and achieved
   bandwidth is 10-40% of the ceiling. At these sizes the forward is limited by kernel count and per-kernel
   latency (Laya kernel_busy 0.5-0.75 even under graphs). B=2 costs only 15-25% more than B=1.
3. **Agent-style incremental decisions are not decode.** vLLM reuses only whole 784-token blocks for this hybrid
   model, so each decision recomputes the partial block plus the question (~450 tokens). Appending 32 tokens
   really computes ~480. That is above the bf16 ridge (~300 FLOP/byte on H100), so the forward is compute-bound
   even at batch 1.
4. **The host CPU is a confound in both.** Two of three H100 containers in Exp 1 landed on AMD and were 15-30%
   slower at batch 1, which would fake a ~1.2x H200 speedup if pooled. Exp 2's eager rows show the same.
   Compare same-host rows only.

## Caveats

* Exp 1 could not reach the true decode regime (a handful of new tokens), because of block granularity.
  Testing it needs a smaller vLLM block size or a non-hybrid model.
* n = 2-3 containers per cell in both experiments, and only one same-host H100/H200 pair in Exp 1.
* Exp 2 compares d1-3B (batch 1 only) with Laya (batch 1-2), which are different models.
* FP8 (raises the balance point to ~600) and a large MoE were not run. They remain the untested routes to a
  memory-bound decision workload.

## For the paper

Decision models in agent loops are still not decode-like on the GPU, and the limit around them is overhead:
host launch cost at short states, and the CPU in the loop. AMD argues agentic AI shifts the CPU:GPU ratio toward
1:1 (a projection from a CPU vendor, not measured data). Cite it only for that trend. Our measurements show the
CPU effect inside a single model call (host-launch-bound eager, host-CPU-dependent batch-1 timing). We did not
measure CPU:GPU sizing.
