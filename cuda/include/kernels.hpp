#pragma once
#include <cstring>

#include "formats.hpp"

__host__ __device__ inline uint32_t low_mask(int w) {
  return w >= 32 ? 0xffffffffu : (1u << w) - 1u;
}

template <class I>
__host__ __device__ inline uint32_t read_bits(const uint32_t* p, I bit, int w) {
  const I k = bit >> 5;
  const int s = static_cast<int>(bit & 31);
  const uint64_t pair = static_cast<uint64_t>(p[k + 1]) << 32 | p[k];
  return static_cast<uint32_t>(pair >> s) & low_mask(w);
}

// launch with blockDim.x == frame
template <int Batch>
__global__ void unpack_frames(uint32_t* __restrict__ out, PackedView p) {
  const int t = threadIdx.x;
  const int64_t nframes = (p.n + p.frame - 1) / p.frame;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * Batch;
  for (int64_t first = static_cast<int64_t>(blockIdx.x) * Batch; first < nframes; first += stride) {
    int w[Batch], offset[Batch];
    uint32_t lo[Batch], lower[Batch], upper[Batch];
    bool live[Batch];
#pragma unroll
    for (int k = 0; k < Batch; ++k) {
      live[k] = (first + k) * p.frame + t < p.n;
      w[k] = live[k] ? p.widths[first + k] : 0;
      lo[k] = live[k] ? p.minima[first + k] : 0;
      offset[k] = live[k] ? p.offsets[first + k] : 0;
    }
#pragma unroll
    for (int k = 0; k < Batch; ++k) {
      const uint32_t* const word = p.words + offset[k] + (t * w[k] >> 5);
      lower[k] = w[k] ? word[0] : 0;
      upper[k] = w[k] ? word[1] : 0;
    }
#pragma unroll
    for (int k = 0; k < Batch; ++k)
      if (live[k])
        out[(first + k) * p.frame + t] =
            lo[k] + (__funnelshift_r(lower[k], upper[k], t * w[k] & 31) & low_mask(w[k]));
  }
}

constexpr int kProbBits = 12;
constexpr int kTableSize = 1 << kProbBits;

// chunk length must be a multiple of 4
template <bool SharedTable>
__global__ void rans_decode(uint8_t* __restrict__ out, RansView s) {
  __shared__ uint32_t cached[SharedTable ? kTableSize : 1];
  if (SharedTable) {
    for (int k = threadIdx.x; k < kTableSize; k += blockDim.x) cached[k] = s.table[k];
    __syncthreads();
  }
  const uint32_t* const table = SharedTable ? cached : s.table;

  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c < s.nchunks) {
    const int64_t first = c * s.chunk;
    const int len = static_cast<int>(s.n - first < s.chunk ? s.n - first : s.chunk);
    const uint16_t* in = s.words + s.offsets[c];
    uint32_t x = s.states[c];
    uint32_t quad = 0;
    for (int i = 0; i < len; ++i) {
      const uint32_t e = table[x & (kTableSize - 1)];
      quad |= (e & 0xffu) << (8 * (i & 3));
      x = ((e >> 8 & 0xfffu) + 1u) * (x >> kProbBits) + (e >> 20);
      if (x < 65536u) x = x << 16 | *in++;
      if ((i & 3) == 3) {
        *reinterpret_cast<uint32_t*>(out + first + i - 3) = quad;
        quad = 0;
      }
    }
    for (int i = len & ~3; i < len; ++i)
      out[first + i] = static_cast<uint8_t>(quad >> (8 * (i & 3)));
  }
}

// 32 lanes share one word stream, which needs a spare word at the end
template <bool Whole>
__device__ inline void decode_lanes(uint8_t* out, int len, int groups, const uint32_t* table,
                                    const uint16_t* in, uint32_t x) {
  const unsigned lane = threadIdx.x & 31;
  const uint32_t below = (1u << lane) - 1u;
  uint32_t* dst = reinterpret_cast<uint32_t*>(out) + lane;
  for (int g = 0; g < groups; ++g, dst += 32) {
    uint32_t quad = 0;
    int bytes = 4;
    if (!Whole) {
      const int left = len - (g * 128 + static_cast<int>(lane) * 4);
      bytes = left < 0 ? 0 : left < 4 ? left : 4;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const bool live = Whole || j < bytes;
      if (live) {
        const uint32_t e = table[x & (kTableSize - 1)];
        const uint32_t hi = x >> kProbBits;
        quad |= (e & 0xffu) << (8 * j);
        x = (e >> 8 & 0xfffu) * hi + (hi + (e >> 20));
      }
      const bool refill = live && x < 65536u;
      const uint32_t mask = __ballot_sync(0xffffffffu, refill);
      const uint32_t word = in[__popc(mask & below)];
      x = refill ? x << 16 | word : x;
      in += __popc(mask);
    }
    if (bytes == 4) *dst = quad;
    else
      for (int j = 0; j < bytes; ++j) reinterpret_cast<uint8_t*>(dst)[j] = static_cast<uint8_t>(quad >> (8 * j));
  }
}

// one chunk per warp
template <bool SharedTable>
__global__ void rans_decode_lanes(uint8_t* __restrict__ out, RansView s) {
  __shared__ uint32_t cached[SharedTable ? kTableSize : 1];
  if (SharedTable) {
    for (int k = threadIdx.x; k < kTableSize; k += blockDim.x) cached[k] = s.table[k];
    __syncthreads();
  }
  const uint32_t* const table = SharedTable ? cached : s.table;
  const unsigned warps = blockDim.x / 32;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * warps;
  const int groups = s.chunk / 128;
  for (int64_t c = static_cast<int64_t>(blockIdx.x) * warps + threadIdx.x / 32; c < s.nchunks; c += stride) {
    const int64_t first = c * s.chunk;
    const uint32_t x = s.states[c * 32 + (threadIdx.x & 31)];
    const uint16_t* const in = s.words + s.offsets[c];
    if (s.n - first >= s.chunk) decode_lanes<true>(out + first, s.chunk, groups, table, in, x);
    else decode_lanes<false>(out + first, static_cast<int>(s.n - first), groups, table, in, x);
  }
}

// blockDim.x must be a power of two, at most 512
template <class T>
__global__ void dot_blocks(const T* __restrict__ a, const T* __restrict__ b, int64_t n,
                           T* __restrict__ sums) {
  __shared__ T tree[512];
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  T acc = T(0);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
    acc += a[i] * b[i];
  tree[threadIdx.x] = acc;
  for (unsigned half = blockDim.x / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half) tree[threadIdx.x] += tree[threadIdx.x + half];
  }
  __syncthreads();
  if (threadIdx.x == 0) sums[blockIdx.x] = tree[0];
}

constexpr int kScanBlock = 256;
constexpr int kScanRun = 8;
constexpr int kScanTile = kScanBlock * kScanRun;

template <class T>
__global__ void scan_reduce(const T* __restrict__ in, int64_t n, T* __restrict__ sums) {
  __shared__ T tree[kScanBlock];
  const int64_t first = static_cast<int64_t>(blockIdx.x) * kScanTile + threadIdx.x * kScanRun;
  T acc = T(0);
  for (int64_t i = first; i < first + kScanRun && i < n; ++i) acc += in[i];
  tree[threadIdx.x] = acc;
  for (unsigned half = kScanBlock / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half) tree[threadIdx.x] += tree[threadIdx.x + half];
  }
  __syncthreads();
  if (threadIdx.x == 0) sums[blockIdx.x] = tree[0];
}

template <class T>
__global__ void scan_tiles(const T* __restrict__ in, int64_t n, const T* __restrict__ offsets,
                           T* __restrict__ out) {
  __shared__ T buf[2][kScanBlock];
  const unsigned t = threadIdx.x;
  const int64_t first = static_cast<int64_t>(blockIdx.x) * kScanTile + t * kScanRun;
  T run[kScanRun];
  T acc = T(0);
  for (int k = 0; k < kScanRun; ++k) {
    run[k] = first + k < n ? in[first + k] : T(0);
    acc += run[k];
  }
  buf[0][t] = acc;
  int src = 0;
  for (unsigned step = 1; step < kScanBlock; step *= 2) {
    __syncthreads();
    buf[1 - src][t] = t >= step ? buf[src][t - step] + buf[src][t] : buf[src][t];
    src = 1 - src;
  }
  __syncthreads();
  T sum = offsets[blockIdx.x] + (t > 0 ? buf[src][t - 1] : T(0));
  for (int k = 0; k < kScanRun; ++k) {
    if (first + k < n) out[first + k] = sum;
    sum += run[k];
  }
}

constexpr uint64_t kPartial = 1ull << 32, kComplete = 2ull << 32;

template <class T> __device__ inline uint64_t pack_status(uint64_t flag, T v) {
  uint32_t bits;
  memcpy(&bits, &v, 4);
  return flag | bits;
}
template <class T> __device__ inline T status_value(uint64_t s) {
  const uint32_t bits = static_cast<uint32_t>(s);
  T v;
  memcpy(&v, &bits, 4);
  return v;
}

template <class T>
__device__ inline T look_back(volatile uint64_t* status, int64_t tile, T total) {
  T before = T(0);
  if (tile > 0) {
    status[tile] = pack_status(kPartial, total);
    for (int64_t k = tile - 1;; --k) {
      uint64_t s = status[k];
      while (s < kPartial) {
        __nanosleep(256);
        s = status[k];
      }
      before = status_value<T>(s) + before;
      if (s >= kComplete) break;
    }
  }
  status[tile] = pack_status(kComplete, before + total);
  return before;
}

// status and next_tile must start at zero
template <class T, int Block, int Run>
__global__ void scan_lookback(const T* __restrict__ in, int64_t n, T* __restrict__ out,
                              volatile uint64_t* status, unsigned* next_tile) {
  static_assert(sizeof(T) == 4 && Block % 32 == 0, "4-byte values, whole warps");
  __shared__ T data[Block * Run];
  __shared__ T warp_sums[Block / 32];
  __shared__ T start;
  __shared__ unsigned claimed;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int64_t ntiles = (n + Block * Run - 1) / (Block * Run);
  for (;;) {
    if (t == 0) claimed = atomicAdd(next_tile, 1u);
    __syncthreads();
    const int64_t tile = claimed;
    if (tile >= ntiles) break;
    const int64_t first = tile * (Block * Run) + t;
    const bool whole = (tile + 1) * (Block * Run) <= n;
#pragma unroll
    for (int k = 0; k < Run; ++k)
      data[k * Block + t] = whole || first + k * Block < n ? in[first + k * Block] : T(0);
    __syncthreads();

    T sum = T(0);
#pragma unroll
    for (int k = 0; k < Run; ++k) sum += data[t * Run + k];
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
      const T left = __shfl_up_sync(0xffffffffu, sum, step);
      if (lane >= step) sum += left;
    }
    if (lane == 31) warp_sums[warp] = sum;
    sum = __shfl_up_sync(0xffffffffu, sum, 1);
    if (lane == 0) sum = T(0);
    __syncthreads();

    T before = T(0), total = T(0);
#pragma unroll
    for (int w = 0; w < Block / 32; ++w) {
      if (w == warp) before = total;
      total += warp_sums[w];
    }
    if (t == 0) start = look_back(status, tile, total);
    __syncthreads();

    sum += start + before;
#pragma unroll
    for (int k = 0; k < Run; ++k) {
      const T v = data[t * Run + k];
      data[t * Run + k] = sum;
      sum += v;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < Run; ++k)
      if (whole || first + k * Block < n) out[first + k * Block] = data[k * Block + t];
  }
}

constexpr uint64_t kLcgA = 2806196910506780709ull;
constexpr uint64_t kLcgMask = (1ull << 63) - 1;

__host__ __device__ inline uint64_t lcg_next(uint64_t s) { return (kLcgA * s + 1) & kLcgMask; }
__host__ __device__ inline uint64_t lcg_skip(uint64_t seed, uint64_t n) {
  uint64_t a = kLcgA, c = 1, an = 1, cn = 0;
  for (; n > 0; n >>= 1) {
    if (n & 1) { an *= a; cn = cn * a + c; }
    c *= a + 1;
    a *= a;
  }
  return (an * seed + cn) & kLcgMask;
}
__host__ __device__ inline double to_unit(uint64_t s) {
  return static_cast<double>(s) / 9223372036854775808.0;
}

template <bool Packed>
__host__ __device__ inline int index_at(const LookupView& v, int64_t row, int nuc) {
  if (!Packed) return v.raw[row * v.nuclides + nuc];
  const int64_t block = row >> v.log_rows;
  const int64_t r = row & ((1ll << v.log_rows) - 1);
  const int base = v.base[block * v.nuclides + nuc];
  if (v.width == 0) return base;
  return base + static_cast<int>(
      read_bits(v.words + block * v.block_words, (r * v.nuclides + nuc) * v.width, v.width));
}

template <bool Packed>
__host__ __device__ inline int lookup_event(const LookupView& v, int64_t i) {
  uint64_t seed = lcg_next(lcg_skip(1070, 2 * static_cast<uint64_t>(i)));
  const double e = to_unit(seed);
  const double roll = to_unit(lcg_next(seed));
  int mat = 0;
  for (int m = 1; m < 12; ++m)
    if (roll < v.cdf[m]) { mat = m; break; }

  int64_t row = static_cast<int64_t>(e * static_cast<double>(v.bins));
  if (row > v.bins - 1) row = v.bins - 1;
  double total[5] = {0, 0, 0, 0, 0};
  for (int j = 0; j < v.num_nucs[mat]; ++j) {
    const int nuc = v.mats[mat * v.max_nucs + j];
    const double conc = v.concs[mat * v.max_nucs + j];
    const GridPoint* g = v.grid + nuc * v.ngrid;
    int lo = index_at<Packed>(v, row, nuc);
    int hi = row == v.bins - 1 ? static_cast<int>(v.ngrid) - 1
                               : index_at<Packed>(v, row + 1, nuc) + 1;
    if (e <= g[lo].energy) {
      lo = 0;
    } else if (e >= g[hi].energy) {
      lo = static_cast<int>(v.ngrid) - 2;
    } else {
      while (hi - lo > 1) {
        const int mid = lo + (hi - lo) / 2;
        if (g[mid].energy > e) hi = mid; else lo = mid;
      }
    }
    const GridPoint& a = g[lo];
    const GridPoint& b = g[lo + 1];
    const double f = (b.energy - e) / (b.energy - a.energy);
    for (int k = 0; k < 5; ++k) total[k] += conc * (b.xs[k] - f * (b.xs[k] - a.xs[k]));
  }
  int best = 0;
  for (int k = 1; k < 5; ++k)
    if (total[k] > total[best]) best = k;
  return best + 1;
}

template <bool Packed>
__global__ void lookup_events(LookupView v, int64_t n, int32_t* __restrict__ sums) {
  __shared__ int32_t tree[256];
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  tree[threadIdx.x] = i < n ? lookup_event<Packed>(v, i) : 0;
  for (unsigned half = blockDim.x / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half) tree[threadIdx.x] += tree[threadIdx.x + half];
  }
  __syncthreads();
  if (threadIdx.x == 0) sums[blockIdx.x] = tree[0];
}
