How the design choices that turn a base model into a decision model use a GPU, and what changes when the GPU
gets bigger. Eleven models answer JEVal questions one at a time (batch 1, one forward pass per decision, no
generation). Each forward is timed with CUDA events; its FLOPs and compulsory DRAM bytes come from the analytic
cost model (`s1.flops`), so **intensity (FLOP/byte) is a property of the model and its prompt, the same on
every GPU**, and only the achieved FLOP/s depends on the GPU and the software.

Two platforms, never on one roof: the HUIT cluster L4 (the midterm runs, 2026-11-04) and Modal (2026-11-08):
L4, A100 80GB (SXM4, and one PCIe card Modal substituted), H100 SXM, H200 and B200, all one GPU each.
Measured ridge points (bf16 GEMM peak over copy bandwidth, measured on each card before loading weights):
cluster L4 ~257, Modal L4 245, A100 SXM 152, A100 PCIe 135, H100 227, H200 160, B200 207 FLOP/byte.
The measured bf16 peaks are 47–85% of the datasheet (L4 47%, B200 59%, H100 and H200 68%, A100 SXM 85%).

Two modes. **Natural:** 200 JEVal questions at their own lengths (<= 1,024 reference tokens), Nathan's
midterm subset. **Length axis:** 40 questions spread over JEVal's 9 datasets whose own state is >= 2,048
reference tokens, each state cut to its first 32, 128, 256, 512, 768, 1,024, 1,536 and 2,048 tokens (320
timed questions per model, the same questions at every length). Length-axis timings use the median GPU time
per length.

### What we found

- **On big GPUs, batch-1 decisions are overhead-bound, not memory- or compute-bound.**
  - On the cluster L4 the models reach 48–74% of the attainable roof (laya and plain-PyTorch granite lower).
    On the H100 and H200 the same models reach 7–14% (kev-4b.hybrid 28–35%, laya and granite under 5%).
  - qwen3-8b on the H100 at natural lengths: ~16 GB of weights stream in ~5 ms at the measured 2,980 GB/s,
    the math needs ~7 ms at the measured 677 TFLOP/s, and the forward takes 62 ms. About 50 ms per question
    is neither: kernel launches and framework work that do not shrink with a faster GPU.
  - The H100 is ~11x the L4's measured compute and ~13x its bandwidth; the models run 1.4–2.6x faster on it
    (kev-4b.hybrid 6.4x), and laya runs 3x slower.
- **The H200-vs-H100 test: no memory-bound regime appears.** The pair has the same compute and 1.41x the
  measured bandwidth. A memory-bound pass should run ~1.4x faster on the H200, a compute-bound one ~1.0x, and
  the speedup should fall from one to the other as the state grows through the band between the two ridges
  (160–227 FLOP/byte).
  - What we measured: ~1.1x at every length for the dense 8–9B models (1.02–1.16), the MoE bases (1.07–1.15),
    elephant-1 (1.07–1.10) and plain-PyTorch granite (1.04–1.05). No 1.4x at short lengths, no fall.
  - The short end is not memory-bound because it is overhead-bound: GPU time barely changes from 32 to 768
    state tokens on either card (qwen3-8b 62 → 71 ms on the H100). The long end does approach compute:
    qwen3-8b reaches 304 TFLOP/s (45% of the measured peak) at 2,048 tokens on the H100, where the H200 is
    1.08x.
  - Some models are slower on the H200: kev-4b.qwen3 0.66–0.93x, granite with fused Mamba kernels
    0.80–1.01x, kev-4b.hybrid 0.95x past 1,024 tokens. A slower result on a strictly larger GPU means the
    hardware is not what sets the time.
  - laya is the only family above 1.2x (1.19–1.49x), and that is a kernel effect, not bandwidth (below).
  - Nsight Systems and sampled Nsight Compute (next section) confirm this from kernel time and DRAM counters:
    the H200's kernels are 1.02–1.11x faster at every length, because no kernel class reads DRAM near its peak.
- **Where the hardware does bind, the roofline predicts.** On the L4, GPU time grows with the state: qwen3-8b
  137 → 796 ms from 32 to 2,048 tokens, kev-4b.qwen3 54 → 519 ms, at 29–43 TFLOP/s of a measured 57. The
  A100 (PCIe, for these models) is in between (qwen3-8b 43 → 221 ms, 155 TFLOP/s of 230 at 2,048 tokens). On the H100, H200 and B200
  the same curves are nearly flat until ~1,024 tokens. The roofline describes a model well when moving its
  bytes and FLOPs takes long next to the fixed per-question overhead: true on an L4, not on HBM GPUs.
- **A length-axis curve that climbs parallel to the memory slope is not evidence of a memory bound.** As the
  state grows, intensity rises ~7x (qwen3-8b 280 → 2,074 FLOP/byte) while GPU time stays flat, so achieved
  FLOP/s rises with the work and each curve runs up and to the right like a bandwidth-bound one. Only the
  controlled H100/H200 pair tells the two apart.
- **Software sets the time on big GPUs.**
  - **CUDA graphs:** kev-4b.hybrid (fused Triton DeltaNet kernels, graphs over padded shape buckets) is the
    fastest model on every big GPU (10–14 ms natural) and the only one that scales with the hardware (6.4x
    L4 → H100). Its time and kev-4b.qwen3's jump ~2.5–4x between 768 and 1,024 state tokens on the H100, H200
    and B200 (H100: 25 → 67 ms and 28 → 68 ms). For kev-4b.hybrid, Nsight Systems on the H100 confirms this is the
    end of the captured shape range: at 768 tokens a decision is 2 graph replays (27.7 ms wall, ~25 ms of it GPU
    time); at 1,024 it is 1 replay plus ~994 eagerly launched kernels (80.4 ms wall, ~27 ms GPU). The GPU work
    barely changes; the extra ~50 ms is launch overhead. kev-4b.qwen3 never uses graphs, so its jump has another
    cause (not profiled).
  - **Fused kernels:** granite-4.0-H-tiny with mamba-ssm and causal-conv1d is 2.5x faster than its
    plain-PyTorch fallback on the H100 natural set (114 vs 276 ms) and ~11x at 2,048 tokens; the
    midterm's 1.7 s per question on the L4 was the fallback, not the architecture.
  - **Attention kernel and input shape (laya):** below its context limit laya sees a new input length on
    every question; at or above it every input is cut to one shape. On the GPUs where PyTorch picks cuDNN's
    SDPA kernel (H100, H200, B200) laya takes 64–122 ms per question below the limit and 13–26 ms at it,
    and the drop sits exactly at each checkpoint's limit (512 tokens English, 1,024 multilingual). On the GPUs
    where it picks the CUTLASS memory-efficient kernel (A100, L4) laya is flat at 27–33 ms at every length.
    **An A/B test confirms the kernel is the cause** (laya.english, same container and host, only the SDPA
    backend changed): on the H100 at natural lengths cuDNN takes 112.7 ms per question (p99 696 ms) against
    21.8 ms for CUTLASS, with the same accuracy (0.43 vs 0.44). On the H100 length axis cuDNN takes 72–105 ms
    below the 512-token limit (a new width every question) and 23–24 ms at it (one width), where CUTLASS is
    27.5–28.5 ms at every length; so at a fixed shape cuDNN is ~15% faster, and the whole penalty is the first
    time each shape is seen. Forcing cuDNN on an L4 shows the same penalty (93 vs 34 ms at 128 tokens), so it is
    the kernel, not the GPU. This also explains laya being 3x slower on the H100 than on the cluster L4 at
    natural lengths. Where inside cuDNN the time goes (per-shape plan building on the host is the leading
    explanation) is not traced.
- **The B200 is the one big step, for one backbone.** qwen35-9b and jevk5-9b (Qwen3.5, Gated DeltaNet
  hybrid) take 21–24 ms on the B200 at short states against 53–65 ms on the H100, and reach ~600 TFLOP/s at
  2,048 tokens. Dense qwen3-8b gains 1.6x, the MoE bases ~1.5x, elephant-1 and fused granite ~1.0x, and kev-4b.qwen3 is
  slower (0.7x at short states). The Qwen3.5 gain is too large for bandwidth or compute alone (2.15x and 1.96x the H100's measured
  ceilings). **Nsight Systems shows it is mostly host time, not a different kernel path.** At 256 tokens and batch
  1, qwen35-9b takes 91.4 ms wall / 23.2 ms of GPU kernels on the H100 and 31.5 / 17.4 ms on the B200: 2.9x
  faster end to end but only 1.33x in kernels, with the same kernel mix on both (same ops and counts). Host time
  per request falls from ~68 to ~14 ms, and the CUDA launch call costs ~5.6 vs ~2.7 µs. The two containers had
  different host CPUs (Sapphire Rapids vs Zen 5), so the B200 "step" is largely the faster host; host and GPU
  changed together and this run cannot split them further. qwen3-8b, the dense control: 67.2 / 19.9 ms on the
  H100, 35.6 / 14.6 ms on the B200.
- **The host CPU is a hidden variable in every short-state comparison.** Modal places each container on whatever
  host it gets (Skylake, Ice Lake, Sapphire Rapids, Emerald Rapids, Zen 3, Zen 5), and for eager models the flat
  short-state floor tracks that host as much as the GPU. All B200 runs of the semif-backend models (qwen35-9b,
  jevk5, qwen3-8b, OLMoE, LFM2) had Zen 5 hosts; B200 runs on Emerald Rapids (kev, elephant, fused granite) show
  ~1.0x over the H100. The "slower on the H200" results are at least partly this: kev-4b.qwen3 (eager, cuDNN
  attention, GPU 20–28% busy, same SM clocks on both cards) ran on an Emerald Rapids host on the H100 and a
  Sapphire Rapids one on the H200. A later run with Sapphire Rapids on both still had the H200 slower (Q = 1 at
  256 tokens, median 67 vs 56 ms), so the CPU model alone does not explain it.
- **Nsight Systems settles the kev-4b.qwen3 case: the H200 GPU is faster, the H200 container's host is slower.**
  configs/nsys_kev_qwen3_h100_h200.toml, 2026-11-15: batch 1, 256 tokens, 32 warmed decisions, two runs per GPU,
  all four containers on the same host CPU model (Emerald Rapids). Per decision (GPU kernel time / wall time under
  nsys / kernel-launch API time, 2,133 kernels launched on both):
  - H100: 13.8 / 45.3 / 9.2 ms and 13.9 / 43.6 / 8.6 ms.
  - H200: 13.0 / 53.1 / 12.0 ms and 13.0 / 50.4 / 11.3 ms.
  - The H200 runs the identical kernels (same counts, same cuDNN SDPA kernel) 6% faster, yet the decision takes
  ~16% longer, because 69–76% of each decision is host time and each kernel launch costs ~5.5 µs on the H200
  containers against ~4.2 µs on the H100 ones. The two runs per GPU agree within 4%. So the slowdown is in the
  host, but not in the CPU model: something else about the H200 instances (clock, virtualization, driver path)
  makes launches slower, and these runs cannot say which. nsys inflates wall time, so read the ratios, not the
  absolute wall times.
- **OpenJev (27B, vLLM, TP=1) on four 80 GB GPUs.** Accuracy is 77–79% on every GPU (200 questions, noise
  ±6 points), 6 invalid everywhere (prompts over the 16,384-token limit). Questions/s at 8 in flight and at 1:
  A100 2.49 / 2.11, H100 6.68 / 5.45, H200 6.62 / 5.17, B200 10.31 / 6.49. The H200 equals the H100; the
  B200 is 1.5x the H100 with 8 requests in flight but 1.2x with one. A bigger GPU pays off when it gets work
  in parallel.
- **What still holds from the midterm (L4).** The readout head is a hidden weight read (a 248k-row vocab head
  is 2 GB in bf16 per forward; elephant-1 keeps it in fp32). Splitting state and questions into two passes
  doubles weight traffic. MoE saves FLOPs, not bytes, at decision lengths (intensity 49–60). These are
  properties of the bytes and hold on every GPU. What does not carry over is their cost in time: on HBM GPUs
  the extra bytes take a few milliseconds against tens of milliseconds of overhead, so the attention-only vs
  hybrid ranking flips (kev-4b.qwen3 beat the hybrid on the L4, 66 vs 89 ms; the hybrid wins on the H100,
  14 vs 30 ms) and the MoE bases' L4 advantage over dense qwen3-8b (1.5–1.7x) shrinks to ~1.0x on the H100 (OLMoE 57 ms, LFM2 70 ms, qwen3-8b 62 ms).

### Kernel time and GPU counters (Nsight Systems and sampled Nsight Compute, 2026-11-15)

The roofline timings above are CUDA-event spans: they include the gaps where the GPU waits for the host. These
runs separate the two. Nsight Systems records every kernel and samples the GPU's own counters at 10 kHz (DRAM
read and write bandwidth, tensor-pipe and SM activity, as % of peak, averaged over the samples where SMs are
active). Setup: batch 1, 8 warmed decisions per point, the same 8 rows at every length (each state >= 16,384
reference tokens, cut to 32–16,384), qwen3-8b, qwen35-9b, lfm2-8b-a1b and olmoe-1b-7b, on a Modal H100, H200 and
L4 (configs/nsys_lengths*.toml). "GPU share" is kernel time over wall time. Kernel TFLOP/s is the cost model's
FLOPs over kernel time, so it is the roofline with the host gaps removed.

- **H200 over H100 in kernel time: 1.02–1.11x for all four models at every length** (qwen3-8b 1.02–1.10,
  qwen35-9b 1.04–1.11, lfm2 1.08–1.10, OLMoE 1.06–1.09). DRAM read sits at 12–27% of peak on the H100 and 7–20%
  on the H200. No regime here is bandwidth-bound, which is why the extra 1.41x bandwidth buys so little.
  - Wall time on the H200 is 0.71–0.89x of the H100's at short states for three of the four models: the
    containers differ in host (H100 Emerald Rapids, H200 Sapphire Rapids; OLMoE's H100 had a Zen 3 host and
    goes the other way, 1.47x at 32 tokens). It is the same per-launch host gap as kev-4b.qwen3, above.
- **The host share fades with state length, and the GPU then runs near its compute roof.**
  - GPU share on the H100 and H200: 0.20–0.39 at 32 tokens, 0.33–0.68 at 512, 0.67–0.90 at 2,048 and 0.80–0.95
    at 16,384. qwen3-8b on the H100 at 32 tokens: 14.0 ms of kernels in 36.2 ms of wall time.
  - Kernel TFLOP/s for the dense models: qwen3-8b 446 at 2,048 tokens and 485 / 495 at 16,384 (H100 / H200),
    about 72% of the measured ~677 TFLOP/s, with the tensor pipe active 60–63% of the time and DRAM read ~20%.
    qwen35-9b reaches 395 / 416. Measured with CUDA events, the same qwen3-8b point at 2,048 was 304 TFLOP/s:
    the gap is host time.
  - So the dense models are compute-bound once a state is a few thousand tokens long and overhead-bound
    below that. Neither regime is memory-bound on an HBM GPU.
- **MoE is not memory-bound at batch 1 either.** The cost model gives the MoE bases low intensity (49–60
  FLOP/byte at decision lengths), so they were the best candidates for the H200. They gain the same 1.06–1.10x
  in kernel time, and DRAM read peaks at 25–27%. Their expert GEMMs are small (few tokens per expert) and reach
  only 23–33% tensor activity and 197–285 TFLOP/s at the longest lengths. Small kernels limited by launch
  and occupancy cannot saturate DRAM, so more bandwidth does not help them.
- **The L4 is the one card where the hardware sets the time.** GPU share is 0.94–0.99 for qwen3-8b and
  0.87–0.99 for qwen35-9b at every length (0.57–0.90 for the MoE models), against 0.2–0.4 at 32 tokens on the
  HBM cards. qwen3-8b holds 39–41 TFLOP/s from 512 tokens on, ~73% of the Modal L4's measured ~56. At short
  states DRAM read is 50–61% of peak for every model, the most memory-bound point measured anywhere. It falls to
  26–37% as the state grows and compute takes over. This is why the cost model predicts L4 times well.
- **Cold question shapes cost ~35 ms of host time per decision** (configs/nsys_cold_warm.toml, qwen3-8b, H100,
  512 tokens). The two runs differ only in which rows the warm-up answers. When the warm-up has seen the
  profiled shapes, a decision takes 40.0 ms. When every profiled shape is new, it takes 75.0 ms, with the same
  kernels and the same kernel time (25.5 vs 25.4 ms), on the same host CPU model. The extra time is on the host, outside the GPU. This is
  consistent with cuDNN building a plan per new attention shape (the laya result above), and it is part of
  why the natural-length roofline runs, where every question is a new shape, show larger short-state floors
  (62 ms for qwen3-8b on the H100) than these warmed runs.
- **Sampled Nsight Compute: the memory-bound kernels gain 1.13x, not 1.41x.** These runs profile the first 199
  kernels of one qwen3-8b question at 2,048 tokens, on the H100 and H200, with lean metrics
  (configs/ncu_sampled_test.toml, configs/ncu_sampled_h200.toml).
  - On the H100, GEMMs and attention are 58% of kernel time (GEMM 795 TFLOP/s, SM 90%). Elementwise and norm
    kernels are 42%, at 1,540–1,690 GB/s, 46–50% of DRAM peak.
  - On the H200 the GEMMs and attention are 1.01x and the elementwise and norm kernels 1.13x, so 1.06x over all
    profiled kernels. The 1.14x predicted from the H100 split assumed the memory-side kernels would scale with
    bandwidth (1.41x). They run at under half of peak DRAM on either card, so they are limited by latency and
    size, not bandwidth.
  - This matches the Nsight Systems ratio at 2,048 tokens (1.05x).
- One run per point, eight decisions each. Differences of a few percent are noise. nsys adds some wall time,
  so read kernel time and ratios rather than absolute wall times.

### Counters at the steady-state batch (sampled Nsight Compute, 2026-12-08)

Everything above is batch 1. The paper compares models at each pair's steady-state batch B\* instead
(docs/steady_state_batch.md), and its claim that they are compute-bound there rests on the cost model:
1,500-12,000 FLOP/byte against ridges of ~230-245. This run measures it. The `steady_ncu` benchmark
(src/s1/benchmarks/steady_ncu.py) runs one batch of B\* rows at one state length and profiles a window of
that forward: kernels 200-800 (H100) or 200-500 (L4) of ~1,000-3,000, i.e. several whole layers past the
embedding. Metrics: lean (tensor-core ops, DRAM bytes, duration, SM and DRAM speed-of-light %) plus the
tensor-pipe utilization; clocks unlocked (Modal). Configs: configs/ncu_steady.toml (H100),
configs/ncu_steady_l4.toml, configs/ncu_steady_kev.toml.

How to read the numbers:
- **Bytes are DRAM only** (`dram__bytes_read/write`: L2 misses that go to DRAM). L1 and L2 hits are not
  counted, so this is the traffic the bandwidth roof applies to.
- **Ridge.** The tables use the spec ridge, dense bf16 peak over datasheet bandwidth: H100 989 TFLOP/s /
  3.35 TB/s = 295, L4 121 / 0.30 = 403 FLOP/byte. The measured ridges at the top of this page (H100 227, L4
  245) divide the bf16 GEMM peak we measured (68% and 47% of the datasheet) by measured copy bandwidth, and
  the GEMM falls further short of its spec than the copy does, so they are lower. Both are given.
- **SM % and DRAM %** are ncu's speed-of-light throughputs (% of peak sustained), weighted by kernel time.
  A kernel near 100% on one of them is bound by it; one well under both is bound by neither (latency, size,
  launch).

| Model | GPU | tokens | B\* | SM % | DRAM % | FLOP/B measured | cost model | / spec ridge | verdict |
|---|---|---|---|---|---|---|---|---|---|
| qwen3-8b | H100 | 128 | 4 | 67 | 35 | 375 | 1,940 | 1.27 | mixed, compute-leaning |
| qwen3-8b | H100 | 1024 | 4 | 69 | 40 | 330 | 4,519 | 1.12 | mixed, compute-leaning |
| lfm2-8b-a1b | H100 | 128 | 32 | 61 | 48 | 157 | 3,010 | 0.53 | mixed, memory-leaning |
| lfm2-8b-a1b | H100 | 1024 | 16 | 61 | 44 | 167 | 3,470 | 0.57 | mixed, memory-leaning |
| kev-4b.hybrid | H100 | 1024 | 2 (plateau) | 52 | 27 | 411 | 635 | 1.39 | overhead (kernel_busy 0.26) |
| qwen3-8b | L4 | 128 | 4 | 69 | 57 | 324 | 1,940 | 0.80 | mixed, compute-leaning |
| qwen3-8b | L4 | 1024 | 1 | 67 | 52 | 360 | 1,241 | 0.89 | mixed, compute-leaning |
| lfm2-8b-a1b | L4 | 128 | 2 (plateau) | 33 | 79 | 126 | 192 | 0.31 | memory-bound |
| lfm2-8b-a1b | L4 | 1024 | 1 (plateau) | 37 | 75 | 141 | 235 | 0.35 | memory-bound |

Per kernel class: share of kernel time, then that class's SM % / DRAM % of peak.

| Model | GPU | tokens | matmul | attention | elementwise + norm | other (routing, conv mixer, ...) |
|---|---|---|---|---|---|---|
| qwen3-8b | H100 | 128 | 53%: 91 / 31 | 7%: 37 / 13 | 40%: 41 / 44 | - |
| qwen3-8b | H100 | 1024 | 50%: 94 / 36 | 13%: 39 / 8 | 36%: 45 / 56 | - |
| lfm2-8b-a1b | H100 | 128 | 34%: 84 / 47 | 2%: 55 / 18 | 55%: 51 / 50 | 9%: routing 19 / 64, mixer 77 / 11 |
| lfm2-8b-a1b | H100 | 1024 | 32%: 85 / 40 | 5%: 53 / 6 | 54%: 51 / 50 | 9%: routing 19 / 66, mixer 76 / 12 |
| kev-4b.hybrid | H100 | 1024 | 53%: 76 / 31 | 2%: 30 / 9 | 22%: 27 / 17 | 24%: mixer 24 / 23, other 30 / 34 |
| qwen3-8b | L4 | 128 | 66%: 95 / 43 | 4%: 28 / 36 | 30%: 16 / 90 | - |
| qwen3-8b | L4 | 1024 | 71%: 86 / 39 | 3%: 64 / 24 | 26%: 16 / 91 | - |
| lfm2-8b-a1b | L4 | 128 | 73%: 38 / 78 | - | 22%: 23 / 86 | 4%: routing 7 / 45, mixer 49 / 24 |
| lfm2-8b-a1b | L4 | 1024 | 68%: 46 / 72 | - | 26%: 20 / 86 | 6%: routing 7 / 57, mixer 51 / 27 |

What it says:
- **The "far right of the ridge" claim is wrong for these forwards.** Measured intensity is 126-411
  FLOP/byte: near the ridge for the dense models (1.1-1.4x the spec ridge on the H100, 0.8-0.9x on the L4)
  and below it for lfm2 (0.3-0.6x). The cost model is 5-21x too high at the large-batch points (1,940-4,520
  modeled vs 157-375 measured) and 1.5-3.4x at B\* = 1-2 (L4, kev). It counts compulsory traffic only: each weight, KV entry and the residual stream
  once (src/s1/flops.py says it is a lower bound). Eager transformers runs ~60 kernels per layer, and each one
  writes its activations out and the next reads them back; at B\* = 4-32 those tensors (thousands of tokens x
  4,096-12,288 channels) do not stay in L2. Even the matmuls alone measure 460-785 FLOP/byte on the H100,
  far below the analytic GEMM intensity. The cost model's intensity is what a fused implementation could
  reach, not what these runs do.
- **Matmuls are compute-bound, the rest is not.** Dense matmuls run at 84-95% of SM peak and 31-47% of DRAM
  on both GPUs. But they are only 32-53% of kernel time on the H100 (66-71% on the L4).
- **On the H100 the elementwise kernels are limited by neither unit.** They sit at 41-51% of SM and 44-56% of
  DRAM peak: small kernels, limited by launch, latency and occupancy, not by bandwidth. So the H100 verdicts
  are mixed: compute-leaning for qwen3-8b (SM 67-69% vs DRAM 35-40%), memory-leaning for lfm2 (SM 61% vs
  DRAM 44-48%; intensity below the ridge, tensor pipe ~30%).
- **That is why H200 ≈ H100 + 4-9%.** The matmul half gains nothing from 1.41x bandwidth, and the elementwise
  half is not bandwidth-saturated, so it gains little too (1.13x in the batch-1 sampled ncu above).
- **The L4 differs: its elementwise kernels are bandwidth-saturated** (86-94% of DRAM peak, as in the smoke
  run), because its 300 GB/s is low enough that even small kernels hit it. qwen3-8b on the L4 is still mixed,
  compute-leaning (its matmuls are 66-71% of time at 86-95% SM). lfm2 on the L4 runs at B\* = 1-2, where its
  MoE expert matmuls themselves are memory-bound (DRAM 72-78%, SM 38-46%): memory-bound overall.
- **kev-4b.hybrid stays overhead-bound.** Its kernels reach SM 52% / DRAM 27%, but the GPU runs kernels only
  ~26% of the time at 1024 tokens (kernel_busy from the batch sweep), so neither roof applies.

Limits: one forward and one window per point (300-600 kernels); a window past layer 1 omits the embedding
and LM head; clocks unlocked, so speed-of-light % are against the clocks the card ran at; the H100 and L4
are the only GPUs measured (B200 skipped for cost). Wall times under ncu are inflated and not used.

### What this suggests for choosing hardware next

- **Fix the software before buying a GPU.** Past an L4, a batch-1 decision model spends most of its time on
  overhead: CUDA graphs, fused kernels, fixed input shapes and several questions per forward move it toward
  its roof, and only then does the roof's memory-vs-compute split decide which GPU helps.
- **More bandwidth alone buys ~1.1x** for these models (H100 → H200), and the counters show why: no kernel
  class reads DRAM near its peak at batch 1, MoE included. It is not the lever the midterm's L4 analysis
  suggested. Long states are compute-bound (dense models ~72% of peak in kernel time), so compute is what
  helps there.
- **Warm the shapes.** A question shape the process has not seen costs ~35 ms of host time on sm90 GPUs. Fixed
  or padded input shapes, or a warm-up over the shapes in use, remove it.
- **Cheap GPUs are where the roofline binds.** On the L4 the cost model predicts time well, and its advice
  (bandwidth for two-pass, MoE and encoder recipes) applies there.
- **Measure ceilings and check the card.** Measured peaks are 47–85% of the datasheet, and "A100-80GB" on
  Modal can be a PCIe card with a lower roof.

### Questions per request (hypothesis H3)

H3: sharing one read of the state across many questions is the only real hardware advantage of these designs;
achieved FLOP/s per pass should rise with Q (questions per request), and most for the high-ridge L4. The Q axis
(`benchmarks/roofline_q.py`, 2026-11-09, Modal L4, A100 SXM, H100, H200, B200) sends Q = 1-32 questions against
one state in one request, at 256 and 2,048 reference tokens: the same 5 states at every point and the first Q of
one fixed 32-question pool, 5 timed requests per point, 0 invalid answers in 30 runs.

- **Sharing the state cuts the cost per question about 10x at Q = 32, and it is less work, not better
  utilization.** At 2,048 tokens bongard-mini (encoder once, decoder batches of 8 against one shared K/V copy)
  and both Kev variants (state prefilled once, a row per question) need 0.06-0.08x the FLOPs per question at
  Q = 32 that they need at Q = 1, and on the L4 and A100 their GPU time per question falls by about the same
  factor (bongard 0.10x on the L4, 0.13x on the A100; kev hybrid 0.08x; kev attention-only 0.06x). Achieved
  TFLOP/s stays flat or falls (bongard L4 30 -> 24, A100 82 -> 50, B200 189 -> 109; kev hybrid 40 -> 30 on
  the L4, 276 -> 225 on the B200): the added question rows are small, lower-intensity passes beside a state
  pass that already sat near the roof. Only at 256 tokens, where a one-question pass is far left of the ridge,
  does FLOP/s rise with Q (bongard 0.30x FLOPs per question; kev hybrid 27 -> 35 TFLOP/s on the L4).
- **The controls behave as designs that share nothing should.** semif.direct (a full prompt per question) holds
  0.99-1.01x GPU time per question on the L4, A100 and B200, and 0.99x FLOPs everywhere. semif.reranker batches
  a question's options, not its questions: flat TFLOP/s; its 0.73x FLOPs per question is the pool's mix of option
  counts (its first question has 4 options, the pool averages ~3.2).
- **Laya gains the opposite way.** Each question is its own encoder row with the state (1.00x FLOPs per
  question), but a request's rows run as one batch, so FLOP/s rises with Q on the big GPUs (B200 25 -> 164,
  H100 25 -> 123 at 2,048, cut to 1,024 tokens) and its cost per question falls 0.15-0.25x there, against
  0.74x on the L4, which one row already fills. That is plain batching, available to any design.
- **Bongard's batches of 8 show as steps.** Its forwards per request go 3 -> 4 at Q = 9 (encoder, K/V projection,
  one decoder pass per 8 questions); on the L4, A100 and B200 each new decoder pass adds 30-107 ms at Q = 9, 17
  and 25, against 0-36 ms per question inside a batch. On the H100 and H200 the step at 25 is missing.
- **No ridge-point ordering.** The cost-per-question ratio at Q = 32 is set by the FLOP amortization and is
  about the same on every GPU (kev hybrid 0.07-0.08x on all five); the L4 gains no more than the others.

So H3 holds in its first half (a shared state is a large, real per-question saving, 10-16x at Q = 32 and 2,048
tokens, which re-encoding designs cannot get), but not by its stated mechanism: past a few hundred state tokens
the saving is work avoided, with utilization flat or lower, and it does not grow with the GPU's ridge point.

Caveat for this section: on the sm90+ GPUs (H100, H200, B200) PyTorch's default cuDNN attention builds a plan
per new (query, key) shape on the host. Every pool question is a new shape the first time it appears, and points
run in ascending Q, so a Q that adds several new questions pays more (semif.direct on the H100: 62.7 ms per
question at Q = 8, 4 new, against 38.7 at Q = 9, 1 new), and their cost-per-question curves fall faster than the
work does (semif.direct 0.53-0.71x there). The first point of most sm90+ runs (Q = 1 at 256) is slow the same
way. The statements above rest on the L4 and A100 and on FLOP counts; the H100 and H200 timings are biased in
favor of H3.

### Caveats

- **One run per (model, GPU, mode).** No repeats, so differences of a few percent are noise. Platforms are
  never compared on one roof: the Modal L4 measured 3–18% slower than the cluster L4.
- **Batch 1 in this section.** The roofline runs send one question per request. Batching is measured separately:
  the batch-size sweep (H2, docs/h2_batch_findings.md) and the questions-per-request axis (H3, below).
- **The short end of the length axis is not short.** At 32 state tokens each prompt is still ~150–300 tokens
  (instructions and question text), so curves start at 49–280 FLOP/byte, not near zero.
- **The length-axis sample** is 40 questions from 9 datasets, most of them legal texts (the only JEVal states
  of >= 2,048 tokens); accuracy at cut lengths is not meaningful, only timing.
- **Hardware substitutions and failures.** Modal ran the six-model A100 length run on an A100 80GB PCIe (no
  datasheet roof drawn for it). Plain-PyTorch granite on the L4 failed every question at >= 768 state tokens
  and some at 512 (178 of 320 invalid), so its curve stops at 512.
- **Theoretical FLOPs and bytes.** Compulsory traffic is a lower bound; real intensities are if anything lower.
  On the Modal GPUs, measured counters come from Nsight Systems GPU metrics (four models, three GPUs) and from
  one sampled ncu point: the first 199 kernels of one qwen3-8b question at 2,048 tokens, H100 and H200. A
  full-kernel ncu sweep is not feasible: replay costs ~0.4 s per kernel, so one question took ~1 h.
- **What is confirmed and what is not.** Confirmed by controlled tests (2026-11-09): the laya cuDNN shape cost
  (SDPA backend A/B, same host), kev-4b.hybrid's 1,024-token cliff (nsys: graph range ends), and the B200's
  Qwen3.5 gain being mostly host time (nsys), and (2026-11-15, two runs per GPU) kev-4b.qwen3's H200 slowdown
  being per-launch host cost, not GPU time. Also on 2026-11-15: the H200's ~1.1x being kernels that do not
  saturate DRAM (nsys GPU metrics, sampled ncu), and cold shapes costing host time with unchanged kernels (nsys,
  one model, one length). The 11-09 tests rest on one run per point. Still unexplained: what
  makes kernel launches slower on the H200 containers, and kev-4b.qwen3's own 1,024-token jump.
