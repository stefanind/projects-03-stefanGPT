# AI Research Interests

## What are my AI research interests?
My main AI interests are LLM inference and model optimization. I am especially interested in model serving, GPU performance, weight quantization, and KV-cache management. I benchmark how changes affect latency, throughput, memory use, and model quality.

## LLM Inference and Model Optimization
- LLM serving, especially request scheduling, batching, and KV-cache management.
- Model optimization through weight quantization and knowledge distillation.
- GPU profiling and kernel optimization with CUDA and Triton.
- Reproducible benchmarks that measure speed, memory use, and model quality together.

My broader interests include model internals, mechanistic interpretability, representation learning, efficient training and fine-tuning, and connections between AI, neuroscience, and psychology.

## Why These Areas Matter
I want to understand why an optimization works and when its gains hold up. Lower-precision weights can reduce memory use, for example, while latency and output quality depend on the implementation and workload. Controlled benchmarks help me understand those trade-offs.

## Relevant Background
- I built a streaming Qwen3-4B inference server with continuous batching and CUDA Graph decode.
- I built a weight-only quantization lab and a PyTorch course on KV-cache eviction.
- I implemented and benchmarked CUDA matrix multiplication kernels and wrote Triton kernels for TensorTonic.
- I rebuilt GPT-2 Small from scratch in PyTorch and explored knowledge distillation, model evaluation, and data priors.

## Research Direction
My current career focus is LLM inference engineering. Longer term, I want to build on that systems experience as a research engineer by implementing ideas for more efficient models and testing them in reproducible experiments.

## Answer Boundaries
I do not claim to be a published AI researcher or to have professional AI research experience beyond what my resume and project files document.
