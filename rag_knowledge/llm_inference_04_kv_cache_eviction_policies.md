# LLM Inference 04: Token-Level KV-Cache Eviction Policies

## Summary

I built a GitHub course on token-level key-value cache eviction with PyTorch. The 14 Jupyter notebooks teach how to keep an LLM attention cache within a budget by choosing which past tokens remain directly attendable. The course runs offline on CPU after installation and uses synthetic tensors. Each notebook includes a worked example, a visualization, a PyTorch warm-up, an implementation exercise, tests, an integration lab, hints, and interview questions. Optional reference implementations live separately from the notebooks.

## Which KV Entries to Keep

The KV-cache eviction course starts with FIFO and a fixed-storage sliding window, then adds protected attention sinks and a combined sink-plus-window policy. Heavy-hitter eviction ranks entries by cumulative or decayed attention. The heavy-hitter-plus-recency exercise assigns separate quotas to important and recent tokens. The attention-score lesson introduces stable softmax, reduction across heads, and a value-aware proxy. These lessons cover admission, budget enforcement, ties, reservations, and restoring chronological order after selection.

## When to Evict and How to Allocate Capacity

The KV-cache course distinguishes static selection after prefill, online dynamic eviction during generation, and periodic eviction with an overflow rule between ranking events. It covers per-KV-head selection and grouped-query attention (GQA), different budgets across transformer layers, and adaptive allocation from diminishing marginal gains. The final learned-eviction notebook trains a logistic scorer from scratch and covers feature leakage and distribution shift. Selection, timing, grouping, and capacity allocation can be combined within one policy.

## KV Cache Invariants and Memory Accounting

During prefill and decode, each layer stores key and value vectors for its tokens. Eviction removes a token's stored vectors from later attention while preserving the original conversation text. Absolute sequence positions stay stable as array offsets change during compaction. Keys, values, scores, and IDs must stay aligned. The course compares slicing, cloning, `index_select`, and head-specific `gather`. Its exercises distinguish retained entries, temporary candidate and scratch memory, and allocated storage. Masking entries in a fully allocated cache leaves its storage allocated.

## Validation and Capstone

I included exercise tests, an optional reference implementation, and a validator that can run the course with Jupyter kernels. The capstone combines an online cache with sink and newest-token reservations, periodic score-based ranking, and adaptive budgets shared across layers and heads. Its proposed synthetic evaluation compares policies at the same payload budget using future attention mass and single-step attention-output error as offline diagnostics. The exercises validate cache mechanics on synthetic data. The capstone describes a separate real-model evaluation for quality, device memory, and serving latency.

## Technologies and Sources

Python, PyTorch, Jupyter, and Matplotlib. The notebooks connect their teaching exercises to research including StreamingLLM, H2O, SnapKV, TOVA, PyramidKV, and Ada-KV. [GitHub repository and notebook map](https://github.com/stefanind/llm-inference-04-kv-cache-eviction-policies)

- [Capstone and evaluation design](https://github.com/stefanind/llm-inference-04-kv-cache-eviction-policies/blob/main/CAPSTONE.md)
- [Optional reference implementations](https://github.com/stefanind/llm-inference-04-kv-cache-eviction-policies/blob/main/solutions/reference.py)
