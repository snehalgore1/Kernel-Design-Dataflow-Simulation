# Kernel Design & Dataflow Simulation — EE 508: Hardware Foundations of ML

Two notebooks: custom convolution and matrix multiplication kernels in Python/C++, and a multiprocessing simulation of three hardware dataflow architectures.

## Contents

### Part 1 — Kernel Design (`files/1_Kernel_Design.ipynb`)

#### Im2col Convolution
Implements the im2col algorithm from scratch — the technique used internally by most deep learning frameworks to express convolution as a matrix multiplication:
- Transforms 4D input `(N, C, H, W)` and filter `(K, C, KH, KW)` into 2D matrices
- Handles arbitrary stride and padding
- Validated against PyTorch's `F.conv2d` on multiple test cases

#### Matrix Multiplication Loop Orderings (PyTorch C++ Extensions)
Four custom GEMM kernels implemented as PyTorch C++ extensions via `load_inline`, studying how loop order affects performance:

| Kernel | Order | Notes |
|--------|-------|-------|
| `my_ijk_matmul` | i→j→k | Baseline; column-access on B |
| `my_jki_matmul` | j→k→i | Worst locality |
| `my_ikj_matmul` | i→k→j | Better B access |
| `my_blocked_ikj_matmul` | Tiled ikj (block=16) | Cache blocking |
| `my_avx_ikj_matmul` | ikj + AVX SIMD | 8×FP32 via Intel AVX intrinsics (`_mm256_*`) |
| `my_mt_avx_ikj_matmul` | ikj + AVX + threading | `std::thread` parallelism on top of SIMD |

All kernels benchmarked against each other and against PyTorch's built-in `matmul`. The naive ijk ordering is ~25× slower than PyTorch; the progression shows how SIMD and threading close the gap.

### Part 2 — Dataflow Simulation (`files/2_Dataflow.ipynb`)
Simulates three hardware dataflow architectures using Python `multiprocessing`, with PEs running as actual parallel processes communicating via queues:

| Architecture | What stays stationary | Data streamed |
|---|---|---|
| Weight Stationary (WS) | Weights fixed in each PE | Activations broadcast; partial sums accumulated |
| Output Stationary (OS) | Partial sums accumulated in-place | Weights broadcast; activations passed between PEs |
| Input Stationary (IS) | Activations fixed in each PE | Weights broadcast; partial sums passed between PEs |

Each simulator validated against a CPU ground truth. Directly implements the concepts analyzed in the Eyeriss paper (HW3).

## Key Concepts
- Im2col: why expressing conv as matmul enables BLAS acceleration
- Loop ordering and cache locality: the same reasoning that motivates tiled matmul in CUDA (HW4)
- AVX SIMD: 8× throughput on FP32 with `__m256` registers; how hardware vector units work
- Dataflow architecture tradeoffs: which data type to keep stationary determines DRAM access patterns and energy cost

## References
- Course: EE 508 — Hardware Foundations of Machine Learning, USC Viterbi (Spring 2026), Instructor: Arash Saifhashemi
