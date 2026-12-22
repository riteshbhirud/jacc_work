// runs the CUDA kernels on CPU threads
#pragma once
#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <barrier>
#include <cstdint>
#include <cstring>
#include <memory>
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
struct EmuWarp {
  explicit EmuWarp(unsigned lanes) : barrier(lanes) {}
  std::barrier<> barrier;
  uint64_t slots[32] = {};
};
inline thread_local Dim3 threadIdx, blockIdx, blockDim, gridDim;
inline thread_local std::barrier<>* emu_barrier = nullptr;
inline thread_local EmuWarp* emu_warp = nullptr;

inline void __syncthreads() { emu_barrier->arrive_and_wait(); }

inline uint32_t __ballot_sync(uint32_t mask, bool p) {
  emu_warp->slots[threadIdx.x & 31] = p;
  emu_warp->barrier.arrive_and_wait();
  uint32_t votes = 0;
  for (int l = 0; l < 32; ++l) votes |= static_cast<uint32_t>(emu_warp->slots[l]) << l;
  emu_warp->barrier.arrive_and_wait();
  return votes & mask;
}
template <class T> T __shfl_up_sync(uint32_t, T v, unsigned delta) {
  const unsigned lane = threadIdx.x & 31;
  std::memcpy(&emu_warp->slots[lane], &v, sizeof v);
  emu_warp->barrier.arrive_and_wait();
  if (lane >= delta) std::memcpy(&v, &emu_warp->slots[lane - delta], sizeof v);
  emu_warp->barrier.arrive_and_wait();
  return v;
}
template <class T> T __shfl_xor_sync(uint32_t, T v, unsigned other) {
  const unsigned lane = threadIdx.x & 31;
  std::memcpy(&emu_warp->slots[lane], &v, sizeof v);
  emu_warp->barrier.arrive_and_wait();
  std::memcpy(&v, &emu_warp->slots[lane ^ other], sizeof v);
  emu_warp->barrier.arrive_and_wait();
  return v;
}
inline void __syncwarp() { emu_warp->barrier.arrive_and_wait(); }
#define __NV_ATOMIC_RELAXED __ATOMIC_RELAXED
#define __NV_THREAD_SCOPE_DEVICE 0
inline uint64_t __nv_atomic_load_n(const uint64_t* p, int order, int) { return __atomic_load_n(p, order); }
inline void __nv_atomic_store_n(uint64_t* p, uint64_t v, int order, int) { __atomic_store_n(p, v, order); }
inline int __popc(uint32_t x) { return __builtin_popcount(x); }
inline uint32_t __funnelshift_r(uint32_t lo, uint32_t hi, uint32_t s) {
  return static_cast<uint32_t>((static_cast<uint64_t>(hi) << 32 | lo) >> (s & 31));
}
inline unsigned atomicAdd(unsigned* p, unsigned v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
inline void __nanosleep(unsigned) { sched_yield(); }

template <class F>
void emu_run(unsigned first, unsigned last, unsigned blocks, unsigned threads, F kernel) {
  std::barrier<> sync(threads);
  std::vector<std::unique_ptr<EmuWarp>> warps;
  for (unsigned t = 0; t < threads; t += 32)
    warps.push_back(std::make_unique<EmuWarp>(std::min(32u, threads - t)));
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      emu_barrier = &sync;
      emu_warp = warps[t / 32].get();
      blockDim.x = threads; gridDim.x = blocks; threadIdx.x = t;
      for (unsigned b = first; b < last; ++b) {
        blockIdx.x = b;
        kernel();
        sync.arrive_and_wait();
      }
    });
  for (auto& th : pool) th.join();
}

template <class F> void emu_launch(unsigned blocks, unsigned threads, F kernel) {
  emu_run(0, blocks, blocks, threads, kernel);
}

// one process per block, so blocks really overlap; output must be in SharedBuffers
template <class F> bool emu_launch_concurrent(unsigned blocks, unsigned threads, F kernel) {
  std::vector<pid_t> children;
  for (unsigned b = 0; b < blocks; ++b) {
    const pid_t pid = fork();
    if (pid == 0) {
      emu_run(b, b + 1, blocks, threads, kernel);
      _exit(0);
    }
    if (pid < 0) return false;
    children.push_back(pid);
  }
  bool ok = true;
  for (const pid_t pid : children) {
    int status = 0;
    ok &= waitpid(pid, &status, 0) == pid && status == 0;
  }
  return ok;
}

template <class T> class SharedBuffer {
 public:
  explicit SharedBuffer(size_t n) : n_(n) {
    void* p = mmap(nullptr, n * sizeof(T), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) std::abort();
    p_ = static_cast<T*>(p);
  }
  ~SharedBuffer() { munmap(p_, n_ * sizeof(T)); }
  SharedBuffer(const SharedBuffer&) = delete;
  SharedBuffer& operator=(const SharedBuffer&) = delete;
  T* get() const { return p_; }
  std::vector<T> host() const { return {p_, p_ + n_}; }

 private:
  T* p_;
  size_t n_;
};
