# Questions for the Liquid AI call (Tue 2026-11-24, 12:00-12:30 ET)

With Liquid's edge-inference lead. Drawn from the 2026-11-19 project call.

## Hardware strategy

- How do you think about deploying models across different hardware architectures? Do you optimize for each
  target, or expect customers to run on specific hardware?
- Can you rely on one hardware provider (NVIDIA), or do you need to support others, such as AMD's edge chip?
- How do you design for edge hardware like the NVIDIA Thor (cars, robots), which has lots of compute and little
  memory?

## Utilization and metrics

- Do you care about GPU utilization? Do your customers?
- Which metrics matter most for your decision models?
- Do you optimize for speed over utilization (the way people still pick Gemini Flash just because it's fast)?

## Model sizing

- Why would anyone run a small model like Kev-4B on a powerful GPU, rather than a bigger model?

## What would help them

- Would analysis across hardware targets and model families be useful to you? Which hardware or models
  should it cover?

## End-to-end profiling tools

Their published benchmarks (Pipette, ExecuTorch and llama.cpp on Snapdragon phones and Ryzen laptops) report
tokens per second on CPUs and phones. Kernel profilers (Nsight, ncu) show kernels but not the host time between
them. These questions probe the gap between the two.

- What do you use internally to profile a model end to end, across host prep, runtime and kernels?
- How do you profile on NPUs and phones, where hardware counters are hard to get? How do you handle thermal
  throttling and run-to-run noise?
- What does Pipette not tell you that you wish it did?
- When a model is slower on one device than expected, how do you find out why (compute, memory, host overhead,
  runtime)?
- Who picks the runtime and quantization for an enterprise customer: you or them? Do you profile on the
  customer's actual hardware?
- Do customers ever ask about datacenter GPU efficiency (utilization, cost per decision), or is it all
  on-device?
- Do you ever see the GPU's utilization number mislead (e.g. nvidia-smi reporting busy while the GPU idles
  between kernels)?

## Context (not questions)

- Who runs the models: mostly customers, on their own devices.
  - LEAP ships models and SDKs.
  - Cloud inference goes through partners (Together AI, Modal, vLLM/SGLang, AWS Marketplace).
  - Enterprise customers such as Shopify license the models and serve them themselves.
  - No Liquid-run hosted API was found.
- Not verified publicly, worth asking: the Mercedes-Benz customer, and Liquid models on the NVIDIA Thor.
- Sources:
  - [LEAP docs](https://docs.liquid.ai/lfm/frameworks/leap)
  - [Pipette](https://www.liquid.ai/en/blog/pipette-on-device-ai-benchmarking-by-liquid-ai)
  - [LFM2-24B partners](https://www.liquid.ai/en/blog/lfm2-24b-a2b-from-cloud-to-ai-pc)
  - [Shopify](https://www.liquid.ai/en/blog/liquid-ai-announces-multi-year-partnership-with-shopify-to-bring-sub-20ms-foundation-models-to-core-commerce-experiences)

- Liquid doesn't own GPUs. It open-sources its models for companies under $10M in revenue and makes money
  from enterprise edge deployments (e.g. Mercedes-Benz, IoT devices).
- Results worth showing first:
  - the best model per GPU at steady state;
  - LFM2-8B-A1B across L4/A100/H100/H200/B200;
  - the multimodal roofline (a picture keeps d1-3B compute-bound and pushes it further that way).
