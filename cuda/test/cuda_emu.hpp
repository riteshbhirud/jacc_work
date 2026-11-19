// runs the CUDA kernels on CPU threads, one block at a time
#pragma once
#include <barrier>
#include <functional>
#include <thread>
#include <vector>

#define __global__ inline
#define __host__
#define __device__
#define __shared__ static
#ifndef __restrict__
#define __restrict__ __restrict
#endif

struct Dim3 { unsigned x = 0, y = 0, z = 0; };
inline thread_local Dim3 threadIdx, blockIdx, blockDim, gridDim;
inline thread_local std::barrier<>* emu_barrier = nullptr;
inline void __syncthreads() { emu_barrier->arrive_and_wait(); }

template <class F>
void emu_launch(unsigned blocks, unsigned threads, F kernel) {
  std::barrier<> sync(threads);
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      emu_barrier = &sync;
      blockDim.x = threads; gridDim.x = blocks; threadIdx.x = t;
      for (unsigned b = 0; b < blocks; ++b) {
        blockIdx.x = b;
        kernel();
        sync.arrive_and_wait();
      }
    });
  for (auto& th : pool) th.join();
}
