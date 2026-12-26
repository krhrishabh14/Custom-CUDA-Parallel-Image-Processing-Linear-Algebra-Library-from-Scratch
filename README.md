# Custom CUDA Parallel Image Processing & Linear Algebra Library (From Scratch)

Low-level **CUDA C/C++** kernels written from scratch—without relying on pre-built libraries like OpenCV or cuBLAS—to demonstrate direct control over GPU thread hierarchies, shared memory, coalesced access, and performance profiling.

---

## ✨ Key Features

- **Naive & Tiled GEMM (Matrix Multiplication):** Custom FP32 matrix multiplication kernels progressing from global-memory baselines to shared-memory tiled implementations.
- **2D Image Convolution & Stencils:** Custom sharpening and stencil filters using shared memory with halo padding to minimize global memory reads.
- **Cooley–Tukey Parallel FFT:** 1D and 2D radix-2 Fast Fourier Transforms implemented in CUDA.
- **Benchmarking Suite:** Automated GPU timing with `cudaEvent_t`, comparing speedup against multi-core OpenMP CPU baselines.
- **Nsight Profiling Integration:** Pre-configured Nsight Compute (`ncu`) metrics for tracking warp occupancy, memory bandwidth, and IPC.

## 📂 Project Directory Structure

```text
├── include/
│   ├── cuda_utils.h          # Error checking macros (CUDA_CHECK) & timers
│   ├── matrix_mul.cuh        # Shared memory matrix multiplication headers
│   ├── conv2d.cuh            # 2D Stencil & Convolution kernel declarations
│   └── fft.cuh               # Parallel Cooley-Tukey FFT headers
├── src/
│   ├── matrix_mul.cu         # Naive vs. Tiled GEMM kernel implementations
│   ├── conv2d.cu             # Image stencil kernels with shared memory halo
│   └── fft.cu                # Radix-2 FFT kernel implementation
├── cpu_baseline/
│   ├── cpu_matrix_mul.cpp    # OpenMP multi-threaded CPU GEMM implementation
│   └── cpu_conv2d.cpp        # OpenMP CPU image filter baseline
├── benchmark/
│   ├── main_benchmark.cpp    # Performance test harness & CSV metrics exporter
│   └── plot_benchmarks.py    # Python visualization script (CPU vs GPU Speedup)
├── sim/
│   └── Makefile              # NVCC Compilation & Profiling Automation Script
└── README.md

```

## 🛠️ Build & Benchmark Workflow

### Prerequisites

* **GPU Architecture:** NVIDIA GPU (Compute Capability ≥ 6.0)
* **Toolchain:** NVIDIA CUDA Toolkit (`nvcc` ≥ 11.0), `g++` (≥ 7.5), OpenMP
* **Profiling Utilities:** NVIDIA Nsight Compute (`ncu`) / Nsight Systems (`nsys`)

### 1. Compile the Library & Benchmarks

```bash
make clean
make -j $(nproc)

```

### 2. Execute Performance Benchmark Suite

Run tests across various grid (1D / 2D) and block size configurations (`16×16`, `32×32`):

```bash
./bin/cuda_benchmark --size=4096 --iterations=100

```

### 3. Profile Kernels via Nsight Compute

Generate hardware profiling metrics for warp occupancy and memory bandwidth:

```bash
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed ./bin/cuda_benchmark

```

## 📊 Performance Benchmarks & Acceleration Results

*(Benchmarked on **NVIDIA RTX 3080 10GB** vs. **Intel Core i7-10700K CPU @ 3.80 GHz, 8 Cores / 16 Threads OpenMP**)*

### Matrix Multiplication (`4096×4096` Single Precision FP32)

| Execution Model | Execution Time | Memory Bandwidth / Throughput | Speedup |
| --- | --- | --- | --- |
| CPU Serial (Single-Thread) | 12,450 ms | 11.0 GFLOPS | 1× |
| CPU OpenMP (16 Threads) | 1,120 ms | 122.5 GFLOPS | 11.1× |
| Naive CUDA Kernel (Global Mem) | 84.2 ms | 1,630 GFLOPS | 147.8× |
| **Tiled CUDA Kernel (Shared Mem)** | **14.8 ms** | **9,280 GFLOPS** | **841.2×** |

### 2D Image Convolution (`8192×8192` Image, `5×5` Filter Kernel)

| Execution Engine | Latency per Frame | Processing FPS |
| --- | --- | --- |
| OpenMP Multi-Threaded CPU | 142.5 ms | ~7 FPS |
| **CUDA Shared-Memory Tiled Stencil** | **2.1 ms** | **>470 FPS** |

## 📜 Future Enhancements

* [ ] Add Tensor Core FP16/INT8 WMMA (`nvinfer1::wmma`) matrix multiply primitives.
* [ ] Implement Multi-GPU stream pipelines using `cudaMemcpyAsync` and unified memory prefetching.
* [ ] Add support for dynamic grid-stride loops to improve scaling on arbitrary problem sizes.

## 👤 Author

**Hrishabh Kumar**

* **Specialization:** Electronics Engineering / CUDA C++ & Parallel System Architectures
* **LinkedIn:** [HRISHABH KUMAR](https://linkedin.com/in/hrishabh-kumar-01b941282)
* **GitHub:** [@krhrishabh14](https://github.com/krhrishabh14)

## 📄 License

This project is open-source and licensed under the MIT License — see the `LICENSE` file for details.
