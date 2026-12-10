# Experiment 2: short states with launch overhead removed (2026-12-09)

Question: at 16-128 tokens and batch 1-2 the forward is memory-bound on paper (weights read once per
forward). Is it, once CUDA graphs remove the host launch cost, and does an H200 (4.8 TB/s) then beat an
H100 (3.35 TB/s) by ~1.4x?

Configs: `configs/exp2_d1_short_graph.toml` (d1-3B eager vs compiled, batch 1, `roofline_warmup_passes = 2`),
`configs/exp2_laya_short_graph.toml` (Laya eager / graphs / compile_graphs, B = 1 and 2). Each run twice
(second container). Table: `analysis/exp2_summary.txt` (`analysis/exp2_summary.py`). Measured copy ceilings:
H100 2.93 TB/s, H200 4.03 TB/s (ratio 1.38).

## Result

| Series (16 tokens, B=1) | H100 ms | H200 ms | H200/H100 | GB/s, % of ceiling (H100 / H200) |
|---|---|---|---|---|
| d1-3B eager | 17.4 | 14.2 | 1.22x | 12% / 10% |
| d1-3B compiled (graph replay) | 4.6 | 4.1 | 1.13x | 40% / 33% |
| Laya eager | 20.9 | 18.8 | 1.11x | 2% / 2% |
| Laya graphs | 3.9 | 3.7 | 1.06x | 12% / 9% |
| Laya compile_graphs | 2.9 | 2.8 | 1.06x | 16% / 12% |

* Graphs remove 3-7x of the time (d1 17 -> 4.6 ms; Laya 21 -> 2.9 ms): eager was host-launch-bound.
* The H200 does **not** reach 1.4x with the host removed: 1.05-1.13x. Achieved bandwidth is 10-40% of the
  measured ceiling, and a *lower* share on the H200. Not memory-bound in practice.
* B=2 costs 15-25% more GPU time than B=1 (Laya), not 2x: per-decision cost falls ~40%, the signature of
  a per-kernel latency floor, not a bandwidth limit.
* Length 16 -> 128 changes compiled d1 by only ~15%; eager d1 is flat.

## Interpretation

At these sizes the forward is bound by kernel count and per-kernel latency (d1 ~hundreds of small kernels;
Laya kernel_busy 0.5-0.75 even under graphs), so neither HBM bandwidth nor FLOPs. Graph replay exposes the
GPU-side floor; faster HBM barely moves it. Memory-bound behaviour would need bigger weights per kernel
(larger models, or larger batches).

## Caveats

* Host CPU differed per container (Intel model 143 / 207, AMD Zen3 for one H100). The d1 eager H100 mean mixes
  AMD (23.5 ms) and Intel (11.0 ms); on Intel alone the H200 was *slower* than the H100 in eager, which is host
  noise. Compiled d1, Intel only: H100 4.26 vs H200 4.02-4.21 ms (1.0-1.06x). n = 2-3 containers per cell.
* `gpu_ms` is a CUDA-event span and includes idle gaps; GB/s uses the cost model's compulsory bytes.
* d1's graphed path is batch 1 only; batch 2 comes from Laya (0.4B), a different model.
* The Laya H100 smoke run (3 records) counts as a third container for H100.
