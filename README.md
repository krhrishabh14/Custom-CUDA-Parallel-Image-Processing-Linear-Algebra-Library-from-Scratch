# CUDA Kernels from Scratch: GEMM, Convolution and FFT

A design for hand-written CUDA kernels: matrix multiplication, 2D convolution and a radix-2 FFT.

> **Status: design only.** This repository has no code yet. The sections below describe the planned design, not finished or measured work.

For working CUDA code with benchmarks, see the [CUDA Matrix & Image Processing Library](https://github.com/krhrishabh14/High-Performance-CUDA-Accelerated-Matrix-Image-Processing-Library).

## Planned kernels and tooling

- **Naive & Tiled GEMM (Matrix Multiplication):** Custom FP32 matrix multiplication kernels progressing from global-memory baselines to shared-memory tiled implementations.
- **2D Image Convolution & Stencils:** Custom sharpening and stencil filters using shared memory with halo padding to minimize global memory reads.
- **Cooley–Tukey Parallel FFT:** 1D and 2D radix-2 Fast Fourier Transforms in CUDA.
- **Benchmarking Suite:** Automated GPU timing with `cudaEvent_t`, comparing speedup against multi-core OpenMP CPU baselines.
- **Nsight Profiling Integration:** Pre-configured Nsight Compute (`ncu`) metrics for tracking warp occupancy, memory bandwidth, and IPC.

## Next steps

- [ ] Write the 1D radix-2 FFT, the part not covered by the working library
- [ ] Extend it to 2D
- [ ] Benchmark against cuFFT and publish the real numbers

## Author

**Hrishabh Kumar** · [GitHub](https://github.com/krhrishabh14) · [LinkedIn](https://www.linkedin.com/in/hrishabh-kumar-01b941282)
