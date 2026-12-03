# TensorTonic Solutions and Global Top-50 Ranking

## Summary

I reached the global top 50 on TensorTonic under the username `stefanindic`. My solutions focus on deep learning, PyTorch, LLM inference, and Triton GPU programming. I use the platform to implement algorithms and kernels from scratch, from backpropagation and attention through LLM serving schedulers and fused GPU kernels. My GitHub repository automatically syncs my verified TensorTonic solutions.

## Deep Learning and PyTorch

My TensorTonic solutions include a minimal autograd engine, manual backpropagation through a neural network, and PyTorch exercises for gradient updates, training loops, causal attention, and multi-head attention. I also implemented transformer components such as RMSNorm, rotary position embeddings, and SwiGLU. [Autograd problem](https://www.tensortonic.com/problems/dl-autograd) · [PyTorch multi-head attention problem](https://www.tensortonic.com/problems/pytorch-multi-head-attention)

## LLM Inference and Serving

My inference solutions cover autoregressive decoding with a KV cache, grouped-query attention, speculative decoding, and weight quantization. I implemented PagedAttention block allocation and prefix-cache reuse, simulated continuous batching and decode-priority chunked prefill, and computed serving metrics such as time to first token and time per output token. [PagedAttention problem](https://www.tensortonic.com/problems/inference-paged-attention-allocation) · [Chunked prefill problem](https://www.tensortonic.com/problems/inference-chunked-prefill-scheduling)

## Triton GPU Kernels

My Triton solutions include tiled and autotuned matrix multiplication, fused matmul with bias and ReLU, FlashAttention forward with online softmax, RMSNorm, and in-place KV-cache appends. They cover tile selection, masked loads and stores for partial tiles, FP32 accumulation, and stable reductions. [Triton FlashAttention problem](https://www.tensortonic.com/problems/triton-flash-attention-fwd) · [Triton matmul autotuning problem](https://www.tensortonic.com/problems/triton-matmul-autotune)

## Sources

The TensorTonic Solutions repository lists the verified exercises and links to their problem statements. The global top-50 placement is self-reported as of December 2, 2026. TensorTonic publishes current standings on its Global leaderboard. [GitHub solutions](https://github.com/stefanind/TensorTonic-Solutions) · [TensorTonic leaderboard](https://www.tensortonic.com/leaderboard)
