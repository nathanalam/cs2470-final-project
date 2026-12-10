# Experiment 3: FP8 on H100 vs H200 (2026-12-09)

**Question.** Does FP8 turn the agent-append decision, compute-bound at bf16 (`docs/agent_append_findings.md`), into a
memory-bound one? Signal: H200/H100 speedup (memory-bound ~1.4x, compute-bound ~1.0x) and FP8/bf16 speedup per GPU.

**Setup.** OpenJev 27B on vLLM, one GPU, prefix caching on, `agent_append` with the Exp1 shapes (A = 32/64/128/256
appended tokens, S = 1 and the steady-state 8 sessions; ~480-660 computed tokens per decision, vLLM counters).
The configs are `configs/agent_append_fp8_{h100,h200}.toml`, identical to the bf16 twins except
`quantization = "fp8"` (vLLM online dynamic FP8, weights and activations, `CutlassFP8ScaledMMLinearKernel`;
KV cache stays bf16). `gpu_metrics = "detailed"`. bf16 numbers are the existing Exp1 records, not re-run.

## Results

Mean decision latency, ms. Rows are compared **only within host CPU** (Intel family 6 model 143 unless noted).

| A / S | H100 bf16 | H200 bf16 | H100 fp8 | H200 fp8 |
|---|---|---|---|---|
| 32 / 1 | 91.5 | 92.0 | 91.0 | 89.5 |
| 256 / 1 | 113.8 | 112.9 | 111.2 | 111.5 |
| 32 / 8 | 387.8 | 383.1 | 325.6 | 306.2 |
| 64 / 8 | 413.6 | 405.2 | 342.7 | 323.6 |
| 128 / 8 | 469.4 | 457.4 | 379.1 | 360.5 |
| 256 / 8 | 519.4 | 507.8 | 417.2 | 389.4 |

Speedups (same host, model 143):

| | S=1 (A=32 / 256) | S=8 (A=32 / 256) |
|---|---|---|
| H100/H200, bf16 | 0.99 / 1.01 | 1.01 / 1.02 |
| H100/H200, fp8 | 1.02 / 1.00 | 1.06 / 1.07 |
| fp8 vs bf16, H100 | 1.01 / 1.02 | 1.19 / 1.24 |
| fp8 vs bf16, H200 | 1.03 / 1.01 | 1.25 / 1.30 |

S=8 is insensitive to Intel model (bf16 H200 A=256: 507.8 on model 143 and 507.9 on model 207; FP8 H200 389.2 /
392.0 on 207 vs 389.4 on 143). It is sensitive to AMD (below). Memory-controller utilisation at A=256, S=8 went
from 43% (bf16 H100) to 48% (FP8 H100); GPU util stayed 95-96%.

## Conclusion

**FP8 does not make this workload memory-bound.**

- H200/H100 rises from 1.01-1.02x (bf16) to 1.06-1.07x (FP8) at S=8, and stays 1.00-1.02x at S=1. A memory-bound
  forward would show ~1.4x. There is a small bandwidth component that FP8 exposes, nothing more.
- FP8 speeds S=8 up 1.2-1.3x, not the 2x of the tensor-core rate, and S=1 not at all. At S=1 the ~90 ms is a
  floor set by neither GEMM nor HBM (it tracks the host CPU, as in Exp1). At S=8 the remaining time is attention,
  bf16 KV reads, activation quantisation, norms and sampling, which FP8 does not shrink.
- Why the ridge did not move: this note corrects the premise that "the balance point doubles". W8A8 FP8 doubles
  peak FLOP/s but also halves the weight bytes, so the ridge in tokens per forward stays ~300 (bf16: 990/3.35
  TFLOP/s per TB/s = 295 tokens; FP8: 1980/3.35 FLOP/B at 1 B/param = 295 tokens). Decisions of 500-5000 computed
  tokens stay above it. Only traffic that FP8 does not shrink (bf16 KV cache, activations) raises the ridge, which is
  where the small 1.06-1.07x comes from. This is my reasoning; it was not tested with a separate counter run.

## Accuracy check

`configs/openjev_jeval_smoke_fp8_h100.toml` (200 questions, seed 0, concurrency 8) vs the bf16 H100 record
`20261108-160923-9dbc77e6`: accuracy **0.776 vs 0.781**, invalid 6 vs 6, ECE 0.043 vs 0.044. A difference of one
question; at n=200 the CI is about +-6 points, so this shows no large loss, not equality. Throughput of that FP8 run
(7.2 vs 6.7 q/s) is not comparable: it ran on an AMD host.

## Records

| Record | GPU | quant | host CPU | Modal app |
|---|---|---|---|---|
| 20261209-003434-b2e9fc9d | H100 | fp8 | Intel 143 | ap-YYm56ZFILsRX8hmrGoAkIg |
| 20261209-005250-012dda8c | H100 | fp8 | **AMD** 25/1 | ap-Pxz3Lv0UxTVpZODmeAq97B |
| 20261209-005251-59fced9d | H200 | fp8 | Intel 143 | ap-cMIsptfMPKCadcQj7atAsx |
| 20261209-004352-0e12f970 | H200 | fp8 | Intel 207 | ap-QNJftGfShM9VXRlIlqQpn2 |
| 20261209-004401-58e8385d | H200 | fp8 | Intel 207 | ap-Ya5mAWwE9INmpZ0V7Zv6A2 |
| 20261209-004412-32186c59 | H100 | fp8 JEVal-200 | **AMD** 25/1 | ap-14pfiz5gCqKWoc78pWDb4v |

bf16 baselines: H100 `20261209-000102-50e63697` (143); H200 `20261209-000926-0553c007` (143), `-000928-e0b47354`
(143), `-000935-b40634ae` (207); AMD H100 rows `-000106-a205c184`, `-000118-c864ecf2`. Table: `python3
scripts/exp3_table.py results/<id>.json ...`.

## Caveats

- The same-host FP8 pair is one H100 run against one H200 run (both model 143); the other FP8 H100 run landed on
  AMD (about 20% slower at S=1 and 5% at S=8 than Intel: 439.0 vs 417.2 ms at A=256) and is excluded from the ratios.
- The H100 FP8 S=1 vs H200 FP8 S=1 differences (<=3%) are inside run-to-run noise.
- Not tested: FP8 KV cache, a model with weights quantised offline, or fewer computed tokens per decision
  (vLLM's 784-token block granularity keeps every decision at >= ~480 tokens, see Exp1). Memory-bound behaviour could
  appear below the ridge, which these shapes do not reach.
- `steady` batch (8) comes from the bf16 table; the FP8 steady-state batch was not re-measured.
- Spend estimate ~$13 (2 H100 and 3 H200 sweeps, one JEVal smoke) against the $20 cap. One failed submit (Modal
  client not installed) consumed a ledger use and spent nothing.
