# LLM Inference 03: Weight-Only Quantization Lab

## Summary

I built a PyTorch lab to test how weight precision, scale granularity, calibration, and kernel choice affect LLM inference. I compared a BF16 Qwen2.5-0.5B baseline with manual INT8 and INT4 quantizers, calibrated GPTQ, and TorchAO's packed INT4 kernel on an NVIDIA RTX 3090. I measured WikiText-2 perplexity, persistent model storage, prefill latency, decode throughput, and peak GPU allocation.

## Quantization Methods

I implemented per-tensor and per-output-channel INT8, per-channel INT4, group-128 INT4 with and without packing, and a GPTQ group-128 INT4 variant. Packing stores two INT4 codes in one byte. Manual packed INT4 and GPTQ unpack codes and reconstruct BF16 weights during the forward pass. The TorchAO path uses its own tiled packed INT4 format and weight-only kernel with BF16 activations. The lab quantizes 168 linear projections in the transformer blocks and keeps the original embeddings, normalization layers, tied output head, and biases.

## BF16 and INT8 Benchmark Results

Qwen2.5-0.5B on an RTX 3090. Perplexity uses 65,535 scored WikiText-2 test tokens. Decode throughput is for batch 1 with a 128-token prompt and 32 generated tokens.

| Weights | Perplexity | Persistent MiB | Decode tokens/s |
| --- | ---: | ---: | ---: |
| BF16 baseline | 14.097 | 942.29 | 52.45 |
| Per-tensor INT8 | 14.699 | 601.04 | 38.82 |
| Per-channel INT8 | 14.129 | 602.20 | 38.95 |

## INT4 Benchmark Results

Qwen2.5-0.5B on an RTX 3090. Perplexity uses 65,535 scored WikiText-2 test tokens. Decode throughput is for batch 1 with a 128-token prompt and 32 generated tokens.

| Weights | Perplexity | Persistent MiB | Decode tokens/s |
| --- | ---: | ---: | ---: |
| Per-channel INT4, unpacked | 30.719 | 602.20 | 38.71 |
| Group-128 INT4, unpacked | 19.207 | 611.71 | 35.41 |
| Group-128 INT4, packed | 19.207 | 441.08 | 20.34 |
| TorchAO group-128 INT4 | 18.593 | 462.20 | 28.41 |
| GPTQ group-128 INT4 | 15.609 | 441.08 | 19.00 |

## Storage, Quality, and Speed Tradeoffs

Per-channel INT8 cut persistent storage about 36% with perplexity changing from 14.097 to 14.129. Packing the same rounded group-128 INT4 codes reduced storage from 611.71 to 441.08 MiB and preserved 19.207 perplexity. GPTQ used WikiText-2 training activations for calibration and brought packed INT4 perplexity to 15.609 at the same 441.08 MiB. BF16 was fastest for prefill and decode across all four workloads. TorchAO decoded 27–40% faster than manual packed INT4 across the workloads. Manual packed INT4 had the lowest peak GPU allocation, including 491.69 MiB versus 998.11 MiB for BF16 at batch 1 with a 128-token prompt.

## Measurement and Reproducibility

The comparison crossed batches of 1 and 4 with prompt lengths of 128 and 512 tokens. Each batch starts with a fresh KV cache and generates 32 tokens greedily. Prefill timing includes the first token, and decode throughput counts the remaining 31 steps. Persistent storage counts unique parameter and buffer storage and excludes KV cache. Peak PyTorch GPU allocation also includes inputs, KV cache, and temporary tensors. The eight-variant table combines runs from November 9 and 10, 2026. The November 9 model revision went unrecorded, so cross-date comparisons carry checkpoint uncertainty.

## Technologies and Sources

Python, PyTorch SDPA, Hugging Face Transformers and Datasets, CUDA, TorchAO, GPTQ, and WikiText-2. The repository includes a CPU matrix demo and tests, GPU benchmark presets, CSV exports, and plots. [GitHub repository](https://github.com/stefanind/llm-inference-03-quantization)

- [Experimental logbook and eight-variant comparison](https://github.com/stefanind/llm-inference-03-quantization/blob/main/experimental_logbook/README.md)
- [Measurement methods and provenance](https://github.com/stefanind/llm-inference-03-quantization/blob/main/experimental_logbook/methods.md)
- [TorchAO packed-kernel experiment](https://github.com/stefanind/llm-inference-03-quantization/blob/main/experimental_logbook/07-torchao-int4.md)
- [GPTQ calibration experiment](https://github.com/stefanind/llm-inference-03-quantization/blob/main/experimental_logbook/08-gptq-int4.md)
