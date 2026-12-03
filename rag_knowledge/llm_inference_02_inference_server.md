# LLM Inference 02: Streaming Inference Server

## Summary

I built a Python GPU inference server to learn how LLM serving works. It runs Qwen3-4B in BF16 and streams generated text over a FastAPI `/generate` endpoint. I implemented continuous batching, chunked prefill, fixed KV-cache slots, and an opt-in CUDA Graph decode path. I built a workload runner to measure throughput, latency, and overload behavior and to compare the server with vLLM.

## Continuous Batching and Request Admission

The inference server admits up to four active requests and keeps up to 20 waiting in a FIFO queue. A full waiting queue returns HTTP 429. Each scheduling iteration gives every decoding request one token and spends the remaining 512-token budget on prompt chunks. A long prompt can resume prefill in a later iteration while other requests keep decoding. Admission reserves the formatted prompt length plus the requested output limit against an 8,192-token cache budget, with a 4,096-token context limit per request.

## Fixed KV-Cache Slots

The original server packed each request's KV history into a batch before a forward pass and copied it back afterward. I replaced that with four preallocated 4,096-token slots. Each forward writes new keys and values in place, and attention reads a view of the stored history. Completion or cancellation releases the slot for reuse. In profiled W2 runs, decode batch setup plus cache saving fell from 3.50 s to 0.08 s, while preallocation raised baseline tensor memory by about 2.23 GiB. These runs used different physical RTX 3090s.

## Workloads and vLLM Baseline

The workload suite covers a single request (W1), 20 simultaneous short requests (W2), randomized arrivals (W3), mixed prompt and output lengths (W4), a 400-request burst (W5), and steady offered rates from 1 to 20 requests/s (W6). In Run 01, the original-cache server and vLLM 0.11.2 ran the same Qwen3-4B BF16 revision on the same RTX 3090. Both completed all 20 W2 requests. The original server delivered 64.3 output tokens/s and vLLM delivered 303.9. In W5, the server completed 24 of 400 requests and returned HTTP 429 for the rest, while vLLM completed 400. Reported latencies cover completed requests, so completion counts matter under overload.

## CUDA Graph Decode Results

I added an opt-in CUDA Graph that replays four-request decode batches that fit a fixed 64-position KV view. Other batches run eagerly. In Run 08, on the same RTX 3090 with Qwen3-4B BF16, three measured W2 trials per mode all completed 20 requests and generated 640 tokens. Median end-to-end throughput rose from 58.05 to 164.99 output tokens/s (2.84×), and median P95 time to first text fell from 8.93 to 3.27 s. Replay handled 150 of 160 decode forwards per trial. Exact response text matched for 17, 17, and 18 of the 20 requests in the three eager/replay trial pairs.

## CUDA Graph Correctness and Benchmark Scope

Run 07 was a separate decode-only diagnostic with the same fixed attention shape for eager and CUDA Graph execution. Median decode time was 43.22 ms per step in eager execution and 15.78 ms with replay. The next token matched in all 124 checks, with a maximum absolute logit difference of 0.0. Run 08 measured the HTTP path, used different attention widths between modes, and recorded some response-text differences. The direct vLLM comparison was Run 01 on the original-cache server. The 2.84× result compares two modes of my own server on W2.

## Technologies and Sources

Python, asyncio, FastAPI, PyTorch, Hugging Face Transformers, Qwen3-4B, BF16, CUDA Graphs, RTX 3090, Runpod, HTTP streaming, and vLLM. CPU unit and smoke tests use a tiny local model. [GitHub repository](https://github.com/stefanind/llm-inference-02-inference-server)

- [Experiment guide and workloads](https://github.com/stefanind/llm-inference-02-inference-server/blob/main/docs/experiments.md)
- [Run 01 vLLM comparison](https://github.com/stefanind/llm-inference-02-inference-server/blob/main/experiment_logbook/run-01-vllm-baseline.md)
- [Run 03 fixed KV-slot profiling](https://github.com/stefanind/llm-inference-02-inference-server/blob/main/experiment_logbook/run-03-profile-fixed-kv-slots.md)
- [Run 07 decode-only diagnostic](https://github.com/stefanind/llm-inference-02-inference-server/blob/main/experiment_logbook/run-07-cuda-graph-decode.md)
- [Run 08 end-to-end graph benchmark](https://github.com/stefanind/llm-inference-02-inference-server/blob/main/experiment_logbook/run-08-cuda-graph-throughput.md)
