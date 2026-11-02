# CUDA SGEMM Project

## Summary
My CUDA SGEMM project implements and benchmarks progressively optimized single-precision matrix multiplication kernels to understand how GPU kernels become efficient.

## Key Facts
- Project type: CUDA systems / performance engineering project
- Main task: SGEMM, or single-precision general matrix multiplication
- Benchmark shape: M=N=K=4096, FP32
- Benchmark GPU: NVIDIA GeForce RTX 4070
- Baseline: cuBLAS using CUBLAS_DEFAULT_MATH
- cuBLAS benchmark in the README: 6.23215 ms and 22,053.2 GFLOPs
- Best custom kernel listed in the README: vec kernel at 14.1554 ms, 9,709.29 GFLOPs, and 44.0% of cuBLAS throughput
- Kernels listed in the benchmark table include naive, coalesced, shared, 1d, 2d, and vec
- Project status: unfinished
- Future work listed in the README includes bank-conflict handling with swizzling/padding, autotuning, warp tiling, and additional profiling

## My Role
- I implemented CUDA/C++ matrix multiplication kernels
- I built a benchmark setup to compare custom kernels against cuBLAS
- I measured runtime, throughput, and speedup across different kernel implementations
- I used the project to understand GPU memory access, kernel efficiency, and matrix multiplication optimization
- I continued iterating on more advanced CUDA optimization techniques

## Technologies
- CUDA
- C++
- CMake
- cuBLAS
- NVIDIA CUDA Toolkit
- Python
- Shell scripts

## Answer Boundaries
I implemented and benchmarked CUDA SGEMM kernels against cuBLAS to learn GPU performance engineering. My best documented custom kernel remains below cuBLAS performance. I do not claim that my kernels beat cuBLAS or that this unfinished project is production-grade.
