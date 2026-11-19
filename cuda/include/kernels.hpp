#pragma once
#include "formats.hpp"

__host__ __device__ inline uint32_t low_mask(int w) {
  return w >= 32 ? 0xffffffffu : (1u << w) - 1u;
}

__host__ __device__ inline uint32_t read_bits(const uint32_t* p, int64_t bit, int w) {
  const int64_t k = bit >> 5;
  const int s = static_cast<int>(bit & 31);
  const uint64_t pair = static_cast<uint64_t>(p[k + 1]) << 32 | p[k];
  return static_cast<uint32_t>(pair >> s) & low_mask(w);
}

// launch with blockDim.x == frame
__global__ void unpack_frames(uint32_t* __restrict__ out, PackedView p) {
  const int64_t f = blockIdx.x;
  const int t = threadIdx.x;
  const int64_t i = f * p.frame + t;
  if (i >= p.n) return;
  const int w = p.widths[f];
  const uint32_t lo = p.minima[f];
  out[i] = w == 0 ? lo : lo + read_bits(p.words + p.offsets[f], static_cast<int64_t>(t) * w, w);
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
