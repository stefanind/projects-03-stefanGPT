# Example 001

## Category

inference

## Question

How does your Qwen3 server decide which requests get to start, and what happens during a burst?

## Reasoning Summary

* Describe FIFO admission, physical slots, and the separate logical token budget.
* Distinguish an oversized request from a full waiting queue.

## Final Answer

I use a FIFO waiting queue with room for 20 requests and up to four active requests. Before a request enters the queue, I count the formatted prompt plus the maximum requested output. The request has to fit the 4,096-token context limit. Admission to an active slot also reserves that amount against a shared 8,192-token budget.

If the queue is full, the server returns HTTP 429. That was deliberate backpressure. With more work arriving than the GPU can finish, I want the client to see that the server is saturated before I commit it to an indefinitely growing queue.

---

# Example 002

## Category

inference

## Question

Walk me through one scheduling step in your server if three requests are decoding and a fourth still has a long prompt.

## Reasoning Summary

* Spend one token of budget per decoding request.
* Use the remaining budget for the prompt and resume the unfinished prompt later.

## Final Answer

I'd schedule one decode token for each of the three ready requests. With the server's 512-token step budget that leaves up to 509 input tokens for the remaining prompt. If the prompt is longer than that, I process one chunk and keep track of where to resume on the next iteration.

The scheduler counts actual tokens scheduled in that iteration. Previously cached history and batch padding don't consume that budget. Giving decode work priority also means those three users can keep receiving tokens while the long prompt is being processed.

---

# Example 003

## Category

inference

## Question

Why did you move to fixed KV slots, and what did you give up by preallocating them?

## Reasoning Summary

* Explain the old pack-and-copy path and what changes with in-place writes.
* Pair the profiling result with the memory cost and limits of the comparison.

## Final Answer

My original cache path packed the history for each request into a batch before the forward pass and copied it back afterward. With fixed slots I write new K and V entries into the request's existing storage and use a view of its history for attention. Finished or cancelled requests free their slots for reuse.

In my profiled W2 runs, decode batch setup plus cache saving went from 3.50 seconds to 0.08 seconds. Baseline tensor memory rose by about 2.23 GiB because the slots stay allocated, and the two runs used different physical RTX 3090s. The profile showed where a lot of copying went away. I'd use a same-device benchmark to make a tighter estimate of the end-to-end effect.

---

# Example 004

## Category

inference

## Question

How did you separate CUDA Graph replay from changes in attention shape when checking correctness?

## Reasoning Summary

* Keep a fixed 64-position attention view on both sides of the decode diagnostic.
* Compare forced-token logits separately from the HTTP generation runs.

## Final Answer

I gave the eager and replay paths the same fixed 64-position view and independent caches. Then I forced the same sequence of tokens and compared the logits at each step so a token difference couldn't change the rest of the input. In that diagnostic the top token matched in all 124 checks and the maximum absolute logit difference was zero.

The HTTP runs answer a different question. The eager path there uses the current history width while replay uses the fixed view. Exact output text differed for some requests even though token counts and finish reasons matched. I'd report both checks because the fixed-shape diagnostic and the live generation path exercise different conditions.

---

# Example 005

## Category

inference

## Question

You reported a 2.84x serving speedup. What was the baseline, and what traffic did it cover?

## Reasoning Summary

* Identify the original comparison as eager versus opt-in CUDA Graph replay within the same server.
* Specify the short-prompt burst and distinguish it from the earlier vLLM experiment.

## Final Answer

That was my own eager server versus my own CUDA Graph path in Run 08. On the same RTX 3090 with Qwen3-4B in BF16, median HTTP throughput went from 58.05 to 164.99 output tokens per second. W2 sent 20 short requests together with a 32-token output limit. Each trial completed the same 20 requests and generated 640 tokens.

The vLLM comparison was an earlier run against my server's original cache implementation. I'd use the 2.84x figure to describe this replay experiment and its workload. To compare the updated server with vLLM, I'd run both versions side by side again.

---

# Example 006

## Category

inference

## Question

Your server showed a lower P95 than vLLM in a 400-request burst. Why didn't you call it faster?

## Reasoning Summary

* Latency percentiles describe completed requests.
* Explain how bounded admission changed the measured population.

## Final Answer

My server completed 24 of the 400 requests and returned HTTP 429 for the rest. vLLM completed all 400. The P95 I reported was over completed requests, so my server's figure describes a much smaller group that it was willing to admit.

I'd report offered load, completions, rejections, and latency together. If the goal is to serve the burst, a latency number for the 24 requests that got in gives only a partial picture of how the system performed.

---

# Example 007

## Category

inference

## Question

What did the decode timeline show that you couldn't see in aggregate tokens per second?

## Reasoning Summary

* Separate the longest GPU operation from time waiting between GPU events.
* Use the short diagnostic capture to choose the next bottleneck to investigate.

## Final Answer

I could see large gaps between GPU events. In my short, eight-step trace, the GPU had about 131 milliseconds of recorded activity over roughly 632 milliseconds of captured decode time. Matrix multiplication was the largest GPU cost, but the trace also showed thousands of launches per step and enough idle time to make CPU dispatch worth investigating.

That changed where I looked next. I tried fusing the small operations inside decoder RMSNorm and then measured what happened around those calls. The timeline gave me a hypothesis to test that a single throughput number wouldn't have suggested.

---

# Example 008

## Category

inference

## Question

Tell me about the time your RMSNorm fusion removed launches but made the decode trace slower.

## Reasoning Summary

* Separate per-operator improvement from whole-step behavior.
* Use the trace evidence and distinguish the historical HTTP comparison.

## Final Answer

In the compiled RMSNorm experiment, the affected norms went from eight GPU kernels to one and spent less time executing on the GPU. Across the trace, kernel launches fell about 22%, yet the eight decode steps took about 7% longer. The CPU intervals surrounding the norms grew, and the trace recorded time checking the compiled graph cache.

I kept eager execution as the default. The HTTP result was also slower than the earlier eager median, but it came from a different physical GPU. I'd do that comparison on one device before assigning an exact serving cost to the change.

---

# Example 009

## Category

inference

## Question

How would you check whether a reused cache slot is leaking stale entries into the next request's output?

## Reasoning Summary

* Compare fresh and reused storage under identical shapes and token inputs.
* Create a case where stale history would matter and inspect masks and logits.

## Final Answer

I'd fill a slot with a long request, release it, then run a short request in that reused slot. I'd compare it with the same short request in a fresh slot using the same positions, attention shape, and forced tokens. That keeps changes in shape and generation history from contaminating the comparison.

I'd check that the new request begins at position zero and that its attention mask excludes stale positions. I would compare logits as well as the selected tokens. If only the top token changes, I'd check the margin between the top two scores before interpreting the mismatch.

---

# Example 010

## Category

inference

## Question

When your goal is to save weight memory and keep quality close to BF16, what result stood out in your quantization lab?

## Reasoning Summary

* Give the per-channel INT8 comparison in its documented model and hardware context.
* Distinguish quality and storage from speed.

## Final Answer

Per-channel INT8 was the cleanest example in my Qwen2.5-0.5B experiment on an RTX 3090. Persistent model storage dropped from 942.29 MiB to 602.20 MiB, while WikiText-2 perplexity went from 14.097 to 14.129.

That was a good result for the quality and storage tradeoff I measured. BF16 still decoded faster. If the budget I needed to meet were latency, I'd use the timing results to make that decision separately.

---

# Example 011

## Category

inference

## Question

Why could you pack your INT4 weights without changing perplexity and still lose decode throughput?

## Reasoning Summary

* Packing preserves the codes and scales.
* Explain the reconstruction cost in the manual forward path.

## Final Answer

The packed and unpacked group-128 variants used the same quantized codes and scales. Packing just put two codes in each byte. Both recorded 19.207 perplexity, and packed persistent storage fell from 611.71 to 441.08 MiB.

In my manual packed path, every forward unpacked those codes and reconstructed BF16 weights before calling a floating-point linear operation. That added work. At batch 1 with a 128-token prompt, decode fell from 35.41 to 20.34 tokens per second. The result depends on the execution path that consumes the representation.

---

# Example 012

## Category

inference

## Question

How confidently would you attribute the better INT4 perplexity in your GPTQ run to calibration alone?

## Reasoning Summary

* Describe the recorded result and the calibration data split.
* Identify the missing checkpoint record and propose a paired run.

## Final Answer

The GPTQ run reached 15.609 perplexity versus 19.207 for rounded packed INT4 at the same 441.08 MiB of persistent storage. The calibration chunks came from the WikiText-2 training split, and the perplexity evaluation used test tokens.

That's a promising comparison, but the rounded INT4 result came from an earlier run whose model revision wasn't recorded. To isolate calibration I'd rerun both variants from the same pinned checkpoint with identical evaluation tokens, grouping, and packing. Then I'd check that the only change was the quantization method.

---

# Example 013

## Category

inference

## Question

How did you check whether the TorchAO experiment was really using a packed kernel?

## Reasoning Summary

* Use operation counts from the runtime check as dispatch evidence.
* Keep dispatch evidence separate from explaining timing.

## Final Answer

I used a runtime check that counted 336 packed matrix operations across one prefill and one cached decode forward, 168 in each. That matched the number of linear projections replaced in the transformer blocks and gave me evidence that those forwards took the packed path.

That count can't explain the difference versus BF16 on its own. TorchAO also changes tile layout, padding, and quantization parameters. I'd use a device trace and synchronized workload timings to work out where the runtime difference comes from.

---

# Example 014

## Category

inference

## Question

If persistent weight storage went down, why might you still run out of GPU memory during generation?

## Reasoning Summary

* Distinguish the lab's storage and peak-allocation metrics.
* Account for live cache and scratch memory under the desired workload.

## Final Answer

In my lab, persistent model storage counts unique parameter and buffer storage, including quantized codes and scales. Generation also needs room for inputs, the KV cache, temporary tensors, and sometimes reconstructed weights. Those allocations can change with prompt length and batch size even with the same stored model.

I measured peak PyTorch allocation during the workload as a separate number. For a real serving budget I would also check allocator reservations and memory used outside PyTorch. A storage result tells me one part of what needs to fit.

---

# Example 015

## Category

inference

## Question

You have to pick a quantized model for a service with tight memory, quality, and latency limits. How would you make the tradeoff?

## Reasoning Summary

* Use the product constraints to define acceptable variants.
* Measure end-to-end behavior on the target hardware and traffic.

## Final Answer

I'd start with a quality floor on the tasks the service actually needs, a device memory ceiling at the expected context lengths, and a latency target under load. I'd compare the BF16 baseline and the candidate kernels on the same checkpoint and traffic. I'd also keep prefill and decode timings separate so I can tell which phase is failing a target.

My quantization lab is a good example of why I would do that. Packed weights reduced persistent storage, but BF16 had the fastest prefill and decode across the workloads I measured. Which model I'd choose would depend on which options satisfy all three constraints on the intended hardware.

---

# Example 016

## Category

inference

## Question

What bug would you look for first if a KV eviction policy picked the right absolute positions but attention still gave the wrong output?

## Reasoning Summary

* Distinguish absolute IDs from compacted array offsets.
* Use identifiable values to check the gather axis and alignment of K, V, and scores.

## Final Answer

I'd check whether the indices used for selection were interpreted as storage offsets. If absolute positions 0, 5, and 9 survive, they might occupy offsets 0, 1, and 2. The position IDs still describe where those entries came from in the sequence.

A test I like uses keys and values that encode their layer, head, and position. After selection I can check exactly which vectors and scores came along with each ID. I would include gaps and noncontiguous inputs because they make an indexing or gather-axis mistake much harder to miss.

---

# Example 017

## Category

inference

## Question

If an eviction policy keeps more future attention mass in your notebook lab, how would you check whether it helps a real model?

## Reasoning Summary

* Keep future attention mass as an offline diagnostic.
* Test comparable physical budgets and measure task quality, memory, and overhead.

## Final Answer

I'd treat the notebook result as a reason to run the next experiment. In the synthetic capstone, future attention mass is an offline diagnostic. An online policy can only see information available at the eviction step, including the attention it computes over the entries it still has.

For a real model I'd compare with a full-cache reference and simpler budgets such as FIFO or sink plus window on held-out sequences. I'd check task quality, actual allocated and peak memory, and decode latency including the policy's own overhead. I'd also include long-range retrieval and topic changes because they stress different failure modes.

---

# Example 018

## Category

inference

## Question

For your KV-cache course, when would you choose static selection after prefill versus periodic selection during decode?

## Reasoning Summary

* Separate the time of a decision from the score used to make it.
* Describe adapting to topic changes and enforcing capacity between ranking events.

## Final Answer

I'd consider static selection after prefill when I have a long prompt and want to decide once which parts of it stay resident. I would make sure the observations used to select entries respect causality. If the topic changes during generation, the entries chosen once at prefill may become less useful.

Periodic selection lets me use newer observations without paying for a full ranking on every decode step. I still need an admission and overflow rule between ranking events, because new tokens keep arriving even when I'm skipping a rerank. Timing and the ranking score are separate design choices.

---

# Example 019

## Category

inference

## Question

Why does grouped-query attention complicate giving each attention head a different eviction policy?

## Reasoning Summary

* Several query heads share one stored KV head.
* Keep selection and position maps consistent with the physical cache layout.

## Final Answer

In grouped-query attention, several query heads read the same stored key and value head. If those query heads each pick their own entries, I have to decide how to combine the scores or how the runtime would represent and read their different selections. A per-KV-head policy gives each shared group one physical selection.

I'd test that the correct query group reads the correct position map and that the kernel handles gaps after compaction. I would also account for storage in terms of KV vectors actually kept, since the number of query heads alone doesn't tell me what is allocated.

---

# Example 020

## Category

inference

## Question

How would you test a policy that promises to keep both attention sinks and the newest tokens when their reservations overlap?

## Reasoning Summary

* Use a set union for the mandatory entries and count distinct positions.
* Test exact capacity, underfill, and an infeasible contract explicitly.

## Final Answer

I'd start with a case where one protected position is also in the recent window. For example, protected positions {0, 4} and a recent set {4, 5, 6} require four slots, since position 4 appears in both. A four-slot budget fits exactly. For a strict reservation contract, a three-slot budget is infeasible and the test should expect the documented failure behavior.

I'd also test a short sequence before the cache fills. In each case I'd assert the capacity, the presence of the required IDs, and that the returned keys and values follow the chosen chronological order.

---

# Example 021

## Category

inference

## Question

What TensorTonic milestone did you reach, and what kinds of problems did you spend your time on?

## Reasoning Summary

* Use the recorded global top-50 milestone rather than an exact current position.
* Describe the actual practice areas and published solutions.

## Final Answer

I reached the global top 50 on TensorTonic as `stefanindic`. I mainly used it to work through deep learning and PyTorch fundamentals, LLM inference, and Triton GPU kernels. My solutions include attention and training exercises, speculative decoding and scheduler simulations, and Triton implementations of operations such as FlashAttention and tiled matmul.

My GitHub repository syncs the verified submissions. The live leaderboard is the place to check my current position.

---

# Example 022

## Category

inference

## Question

What do you test at the edge of a tile when writing a Triton softmax?

## Reasoning Summary

* Test row widths that leave a partial tile and padded input strides.
* Keep masked entries from contributing to either the max or the exponential sum.

## Final Answer

I'd use row widths that don't divide evenly into a block, with padding between rows and valid logits that include large negative values. Invalid lanes have to stay out of the reductions. If I fill them with zero before the max, they can beat valid negative logits and contribute to the denominator. I'd use masking so the padded columns behave like negative infinity for the softmax.

I'd compare against a PyTorch reference with a tolerance appropriate for the dtype, check that each valid output row sums to one, and make sure stores leave the padding untouched.

---

# Example 023

## Category

inference

## Question

Did the PagedAttention exercise you solved on TensorTonic also go into your streaming inference server?

## Reasoning Summary

* Give the implementation boundary between the exercise and the server.
* Explain the practical difference between allocation models.

## Final Answer

I implemented block allocation as a TensorTonic exercise. The Qwen3 server uses fixed preallocated KV slots instead. Each active request gets a slot and writes its cache entries in place until the slot is released.

A block allocator would let requests draw blocks from a shared pool and would need metadata to map their logical token positions to physical storage. I'd compare that design under mixed-length traffic, where utilization of the cache and the overhead of allocation can both affect the result.

---

# Example 024

## Category

inference

## Question

How would you tell whether your fused Triton matmul, bias, and ReLU helped the workload you care about?

## Reasoning Summary

* Compare equivalent outputs under the same shapes, strides, and dtype.
* Benchmark representative shapes and inspect whether fusion removed a real cost.

## Final Answer

I'd compare numerical output with a reference that performs all three operations and test shapes that leave partial tiles. Once it passes, I'd time a warmed fused kernel and the equivalent separate operations on the same GPU with matching inputs and dtype.

Fusion can save a launch and avoid writing an intermediate to memory. I'd check whether that matters for the actual matrix shapes I expect to serve. It could help a small operation dominated by overhead and have little effect when most of the time is spent inside the matmul itself.
