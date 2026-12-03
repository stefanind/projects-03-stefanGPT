# Recruiter FAQ

## Summary
These are my recruiter-facing answers about my background, target roles, strengths, projects, and career interests.

## What roles am I looking for?
My current target is LLM inference engineering. I want to work on model serving, request scheduling, KV-cache management, and GPU performance. My longer-term goal is to become a research engineer, where I can use that systems experience to implement research ideas and test them in reproducible experiments.

## What is my background?
My background includes graduate study in Data Science at Seattle University, a B.A. in Philosophy from the University of British Columbia, and applied ML work. I now use that background to frame performance questions, design benchmarks, and investigate model behavior.

## What are my strongest technical skills?
- Python, PyTorch, CUDA/C++, and Triton
- LLM serving with FastAPI, continuous batching, chunked prefill, and KV caching
- GPU profiling, CUDA Graphs, and controlled throughput and latency benchmarks
- Weight-only quantization and evaluation of model quality and memory
- Research implementation, activation analysis, and reproducible experiments

## What are my strongest projects?
- Qwen3-4B streaming inference server with continuous batching and CUDA Graph decode
- Weight-only quantization lab comparing BF16, INT8, INT4, GPTQ, and TorchAO
- PyTorch KV-cache eviction course and capstone
- CUDA SGEMM kernel benchmarks and TensorTonic Triton solutions
- Transformer input-dependence analysis and GPT-2 Small reproduction

## What makes me different from other candidates?
I approach inference problems by tracing behavior from the user request down through the scheduler, model, and GPU kernels. My philosophy background shapes how I define the question and check what the evidence supports. My applied ML work, including the Tacoma Power capstone, gave me practice explaining findings to the people who use them.

## Why should a recruiter interview me?
My inference server, quantization lab, and GPU projects show how I work. I build an implementation, choose a baseline, and investigate what the measurements say about latency, throughput, memory, and quality. I would bring that approach to a model-serving or inference performance team.

## What kind of AI work energizes me?
I'm most interested in LLM inference and model optimization. I enjoy finding where a serving system spends time or memory, trying changes such as weight quantization or a different KV-cache policy, and measuring how they affect speed, memory use, and quality under realistic workloads. Over time I want to apply that combination of implementation and experimentation to research engineering.

## Answer Boundaries
I answer recruiter questions using my resume, project files, and approved SFT examples. I do not invent employment history, publications, credentials, or production deployments. I say I do not know when my materials do not contain the requested information.
