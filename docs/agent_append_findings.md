# Agent-loop decisions on a warm prefix cache: H100 vs H200 (2026-12-09)

OpenJev (27B, bf16, vLLM, prefix caching on). Each session primes a 6144-token state, then 24 steps, each
appending A tokens and deciding again (1 question). S = 1 session, or 8 (steady-state concurrency).
Benchmark `agent_append`; configs `configs/agent_append_{h100,h200}.toml`; 3 containers per GPU.

**Tokens actually computed per decision** (vLLM counters; cache hit 92-93%): A=32 -> 478, 64 -> 518,
128 -> 600, 256 -> 664. vLLM reuses only whole 784-token blocks, so each decision also recomputes the partial
block and the question text (~450 tokens). "Appended 32 tokens" is really ~480.

Mean decision latency, ms (best container per GPU = both on the same Intel host family 6 model 143):

| A | S | H100 | H200 | H100/H200 |
|---|---|---|---|---|
| 32 | 1 | 91.5 | 92.0 | 0.99 |
| 64 | 1 | 96.0 | 94.9 | 1.01 |
| 128 | 1 | 105.9 | 106.3 | 1.00 |
| 256 | 1 | 113.8 | 112.9 | 1.01 |
| 32 | 8 | 387.8 | 383.1 | 1.01 |
| 64 | 8 | 413.6 | 405.2 | 1.02 |
| 128 | 8 | 469.4 | 457.4 | 1.03 |
| 256 | 8 | 519.4 | 507.8 | 1.02 |

**Conclusion: not memory-bound.** H200 has 1.43x the HBM bandwidth of H100 and the same SMs; it gains ~1.0-1.03x.
Memory-bound would show ~1.4x. ~500-700 computed tokens per forward is above the bf16 ridge (~300 FLOP/byte on
H100), so the forward is compute-bound even at batch 1; weight reads (~16 ms on H100) are a small part of ~90 ms.
At S=8 a forward carries ~4-5k tokens, deeper in compute territory. For comparison, a cold prefill primes at
~10k tokens/s per GPU (smoke record).

**Host-CPU confound is real:** two of three H100 containers landed on AMD (family 25 model 1) and were 15-30%
slower at S=1 (116-122 ms vs 91.5 ms for A=32), which would fake an H200 speedup of 1.2x if pooled. H200
containers were Intel (model 143 x2, model 207 x1). Compare same-host rows only.

**Caveats.** Block granularity (above) prevents testing the true decode regime of a handful of new tokens; to
get there needs a smaller vLLM block size or a non-hybrid model. One question per decision. 3 containers per
GPU, but only one same-host H100/H200 pair. Records: smoke 20261208-235554-4da6f85e; H100 20261209-000102-50e63697,
-000106-a205c184 (AMD), -000118-c864ecf2 (AMD); H200 20261209-000926-0553c007, -000928-e0b47354, -000935-b40634ae.
Modal apps: smoke ap-j7EU6XaHyVPWOJ0T29d3uA; H100 ap-C3X5CbUEBSc3hCq0R628eT, ap-hWlBILhyQEx8NUE9NUC2aZ,
ap-RiQMBLV3D9aTN4CMP8MoSq; H200 ap-pTqCSrTNZigNNAYnJxOL9U, ap-BxDMvO7N804ZU2hpaKMPHW, ap-FdoSPo4uvivABUeMxey9TM.
Spend estimate ~$3.5 (smoke 274 s, six sweeps ~410-455 s each at ~$4-4.5/h).
