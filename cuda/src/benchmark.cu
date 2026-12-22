#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <memory>
#include <numeric>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include "kernels.hpp"
#ifdef WITH_NVCOMP
#include <nvcomp/ans.h>
#endif

#define CUDA_CHECK(call)                                                             \
  do {                                                                               \
    const cudaError_t err_ = (call);                                                 \
    if (err_ != cudaSuccess) {                                                       \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)

template <class T> class Buffer {
 public:
  explicit Buffer(size_t n) : n_(n) { CUDA_CHECK(cudaMalloc(&p_, std::max<size_t>(n, 1) * sizeof(T))); }
  explicit Buffer(const std::vector<T>& h) : Buffer(h.size()) {
    CUDA_CHECK(cudaMemcpy(p_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~Buffer() { cudaFree(p_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  T* get() const { return p_; }
  size_t bytes() const { return n_ * sizeof(T); }
  std::vector<T> host() const {
    std::vector<T> h(n_);
    CUDA_CHECK(cudaMemcpy(h.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }

 private:
  T* p_ = nullptr;
  size_t n_;
};

static int reps = 20;
static double copy_rate = 0;
static bool all_ok = true;

template <class F> static double best_seconds(F run) {
  double best = 1e30;
  for (int r = 0; r <= reps; ++r) {
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    run();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
    if (r > 0) best = std::min(best, dt.count());
  }
  return best;
}

static void report(const char* name, double seconds, double output_bytes, double moved_bytes, bool ok) {
  std::printf("%-38s %10.3f ms %9.1f GB/s out", name, seconds * 1e3, output_bytes / seconds / 1e9);
  if (moved_bytes > 0) std::printf(" %6.1f%% of copy", 100 * moved_bytes / seconds / copy_rate);
  std::printf("  %s\n", ok ? "ok" : "WRONG RESULT");
  all_ok &= ok;
}

static unsigned blocks_for(int64_t n, int64_t per) { return static_cast<unsigned>((n + per - 1) / per); }

// enough blocks to fill every SM once
static unsigned resident_blocks(int threads, int64_t most) {
  int dev; cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  return static_cast<unsigned>(std::min<int64_t>(most, int64_t(prop.multiProcessorCount) * (2048 / threads)));
}

static void bench_copy() {
  const size_t n = size_t(1) << 27;
  Buffer<double> a(n), b(n);
  CUDA_CHECK(cudaMemset(a.get(), 1, a.bytes()));
  const double t = best_seconds([&] {
    CUDA_CHECK(cudaMemcpyAsync(b.get(), a.get(), a.bytes(), cudaMemcpyDeviceToDevice)); });
  copy_rate = 2.0 * a.bytes() / t;
  std::printf("device copy (read + write): %.0f GB/s\n\n", copy_rate / 1e9);
}

static void bench_unpack(const std::string& path) {
  const PackedFile f(path);
  Buffer<uint32_t> minima(f.minima), words(f.words), out(f.expected.size());
  Buffer<int32_t> widths(f.widths), offsets(f.offsets);
  const PackedView v{f.n, static_cast<int32_t>(f.frame), minima.get(), widths.get(),
                     offsets.get(), words.get()};
  const double in = minima.bytes() + words.bytes() + widths.bytes() + offsets.bytes();
  std::printf("bit-packing ratio %.2f\n", out.bytes() / in);
  const unsigned frames = blocks_for(f.n, f.frame), resident = resident_blocks(v.frame, frames);
  const auto run = [&](const char* name, auto launch) {
    CUDA_CHECK(cudaMemset(out.get(), 0, out.bytes()));
    const double t = best_seconds(launch);
    report(name, t, out.bytes(), in + out.bytes(), out.host() == f.expected);
  };
  run("bit-unpack, block per frame", [&] { unpack_frames<1><<<frames, v.frame>>>(out.get(), v); });
  run("bit-unpack, persistent", [&] { unpack_frames<1><<<resident, v.frame>>>(out.get(), v); });
  run("bit-unpack, persistent, 2 frames", [&] { unpack_frames<2><<<resident, v.frame>>>(out.get(), v); });
  run("bit-unpack, persistent, 3 frames", [&] { unpack_frames<3><<<resident, v.frame>>>(out.get(), v); });
  run("bit-unpack, persistent, 4 frames", [&] { unpack_frames<4><<<resident, v.frame>>>(out.get(), v); });
}

#ifdef WITH_NVCOMP
static void bench_nvcomp_ans(const std::vector<uint8_t>& data) {
  const auto ok = [](nvcompStatus_t s) {
    if (s != nvcompSuccess) { std::fprintf(stderr, "nvCOMP status %d\n", s); std::exit(1); } };
  const size_t chunk = 1 << 16, n = (data.size() + chunk - 1) / chunk;
  const auto copts = nvcompBatchedANSCompressDefaultOpts;
  const auto dopts = nvcompBatchedANSDecompressDefaultOpts;
  size_t bound, ctemp, dtemp;
  ok(nvcompBatchedANSCompressGetMaxOutputChunkSize(chunk, copts, &bound));
  bound = (bound + 63) / 64 * 64;
  ok(nvcompBatchedANSCompressGetTempSize(n, chunk, copts, &ctemp, data.size(), 0));
  ok(nvcompBatchedANSDecompressGetTempSize(n, chunk, dopts, &dtemp, data.size(), 0));

  Buffer<uint8_t> in(data), packed(n * bound), out(data.size()), temp(std::max(ctemp, dtemp));
  std::vector<void*> hin(n), hpacked(n), hout(n);
  std::vector<size_t> hsize(n, chunk);
  hsize[n - 1] = data.size() - (n - 1) * chunk;
  for (size_t i = 0; i < n; ++i) {
    hin[i] = in.get() + i * chunk; hpacked[i] = packed.get() + i * bound; hout[i] = out.get() + i * chunk;
  }
  Buffer<void*> pin(hin), ppacked(hpacked), pout(hout);
  Buffer<size_t> size(hsize), csize(n), dsize(n);
  Buffer<nvcompStatus_t> status(n);
  ok(nvcompBatchedANSCompressAsync(pin.get(), size.get(), chunk, n, temp.get(), temp.bytes(),
                                   ppacked.get(), csize.get(), copts, status.get(), 0));
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto sizes = csize.host();
  const double total = std::accumulate(sizes.begin(), sizes.end(), 0.0);
  const double t = best_seconds([&] {
    ok(nvcompBatchedANSDecompressAsync(ppacked.get(), csize.get(), size.get(), dsize.get(), n,
                                       temp.get(), temp.bytes(), pout.get(), dopts, status.get(), 0)); });
  std::printf("nvCOMP ANS ratio %.3f\n", data.size() / total);
  report("nvCOMP ANS decode, 64 KiB chunks", t, out.bytes(), total + out.bytes(), out.host() == data);
}
#endif

static void bench_rans(const std::string& path, const std::vector<uint8_t>& data) {
  const RansFile f(path);
  Buffer<uint32_t> table(f.table), states(f.states);
  Buffer<int32_t> offsets(f.offsets);
  Buffer<uint16_t> words(f.words);
  Buffer<uint8_t> out(data.size());
  const RansView v{f.n, static_cast<int32_t>(f.chunk), static_cast<int32_t>(f.offsets.size()),
                   table.get(), states.get(), offsets.get(), words.get()};
  const double in = 512 + states.bytes() + offsets.bytes() + words.bytes();
  std::printf("rANS ratio %.3f, %d chunks of %d, %d lanes\n", out.bytes() / in, v.nchunks, v.chunk,
              static_cast<int>(f.lanes));
  for (const int threads : {128, 256, 512}) {
    const auto run = [&](const char* name, auto launch) {
      CUDA_CHECK(cudaMemset(out.get(), 0, out.bytes()));
      const double t = best_seconds(launch);
      report((name + std::to_string(threads)).c_str(), t, out.bytes(), in + out.bytes(), out.host() == data);
    };
    if (f.lanes == 1) {
      const unsigned blocks = blocks_for(v.nchunks, threads);
      run("rANS decode, global table, ", [&] { rans_decode<false><<<blocks, threads>>>(out.get(), v); });
      run("rANS decode, shared table, ", [&] { rans_decode<true><<<blocks, threads>>>(out.get(), v); });
    } else {
      const unsigned blocks = resident_blocks(threads, blocks_for(v.nchunks, threads / 32));
      run("rANS, global table, direct, ", [&] { rans_decode_lanes<false, false><<<blocks, threads>>>(out.get(), v); });
      run("rANS, shared table, direct, ", [&] { rans_decode_lanes<true, false><<<blocks, threads>>>(out.get(), v); });
      run("rANS, global table, read-ahead, ", [&] { rans_decode_lanes<false, true><<<blocks, threads>>>(out.get(), v); });
      run("rANS, shared table, read-ahead, ", [&] { rans_decode_lanes<true, true><<<blocks, threads>>>(out.get(), v); });
    }
  }
}

static void bench_dot() {
  const int64_t n = int64_t(1) << 27;
  std::vector<double> ha(n), hb(n);
  for (int64_t i = 0; i < n; ++i) { ha[i] = i % 16; hb[i] = i % 4; }
  const double want = std::inner_product(ha.begin(), ha.end(), hb.begin(), 0.0);
  Buffer<double> a(ha), b(hb);
  int dev; cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  const unsigned threads = 512, blocks = 4 * prop.multiProcessorCount;
  Buffer<double> sums(blocks), total(1);
  double got = 0;
  double t = best_seconds([&] {
    dot_blocks<double><<<blocks, threads>>>(a.get(), b.get(), n, sums.get());
    const auto h = sums.host();
    got = std::accumulate(h.begin(), h.end(), 0.0); });
  report("dot, register accumulation", t, sizeof(double), 2.0 * a.bytes(), got == want);

  size_t bytes = 0;
  const double *pa = a.get(), *pb = b.get();
  auto product = thrust::make_transform_iterator(
      thrust::make_counting_iterator<int64_t>(0),
      [pa, pb] __device__(int64_t i) -> double { return pa[i] * pb[i]; });
  CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, bytes, product, total.get(), n));
  Buffer<uint8_t> temp(bytes);
  t = best_seconds([&] {
    CUDA_CHECK(cub::DeviceReduce::Sum(temp.get(), bytes, product, total.get(), n));
    got = total.host()[0]; });
  report("dot, cub::DeviceReduce", t, sizeof(double), 2.0 * a.bytes(), got == want);
}

template <class T> static void launch_scan(const T* in, int64_t n, T* out,
                                           const std::vector<std::unique_ptr<Buffer<T>>>& levels, size_t k = 0) {
  const unsigned tiles = blocks_for(n, kScanTile);
  T* sums = levels[k]->get();
  if (tiles > 1) {
    scan_reduce<T><<<tiles, kScanBlock>>>(in, n, sums);
    launch_scan(sums, tiles, sums, levels, k + 1);
  }
  scan_tiles<T><<<tiles, kScanBlock>>>(in, n, sums, out);
}

template <int Block, int Run>
static void bench_lookback(const Buffer<int32_t>& in, int64_t n, Buffer<int32_t>& out,
                           const std::vector<int32_t>& want, unsigned delay) {
  const unsigned tiles = blocks_for(n, Block * Run), blocks = resident_blocks(Block, tiles);
  Buffer<uint64_t> state(tiles + 1);
  CUDA_CHECK(cudaMemset(out.get(), 0, out.bytes()));
  const double t = best_seconds([&] {
    CUDA_CHECK(cudaMemsetAsync(state.get(), 0, state.bytes()));
    scan_lookback<int32_t, Block, Run><<<blocks, Block>>>(
        in.get(), n, out.get(), state.get(), reinterpret_cast<unsigned*>(state.get() + tiles), delay); });
  report(("scan, look-back, " + std::to_string(Block) + "x" + std::to_string(Run) + ", " +
          std::to_string(delay) + " ns").c_str(), t,
         out.bytes(), 2.0 * out.bytes(), out.host() == want);
}

static void bench_scan() {
  const int64_t n = int64_t(1) << 27;
  std::vector<int32_t> h(n), want(n);
  for (int64_t i = 0; i < n; ++i) h[i] = static_cast<int32_t>((i * 7919) % 13);
  std::exclusive_scan(h.begin(), h.end(), want.begin(), 0);
  Buffer<int32_t> in(h), out(n);
  std::vector<std::unique_ptr<Buffer<int32_t>>> levels;
  for (int64_t m = n;;) {
    m = blocks_for(m, kScanTile);
    levels.push_back(std::make_unique<Buffer<int32_t>>(m));
    CUDA_CHECK(cudaMemset(levels.back()->get(), 0, levels.back()->bytes()));
    if (m == 1) break;
  }
  double t = best_seconds([&] { launch_scan(in.get(), n, out.get(), levels); });
  report("scan, reduce-then-scan", t, out.bytes(), 3.0 * out.bytes(), out.host() == want);

  for (const unsigned delay : {0, 100, 300}) {
    bench_lookback<256, 15>(in, n, out, want, delay);
    bench_lookback<320, 12>(in, n, out, want, delay);
    bench_lookback<320, 15>(in, n, out, want, delay);
    bench_lookback<384, 11>(in, n, out, want, delay);
    bench_lookback<512, 15>(in, n, out, want, delay);
  }

  size_t bytes = 0;
  CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, in.get(), out.get(), n));
  Buffer<uint8_t> temp(bytes);
  CUDA_CHECK(cudaMemset(out.get(), 0, out.bytes()));
  t = best_seconds([&] {
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temp.get(), bytes, in.get(), out.get(), n)); });
  report("scan, cub::DeviceScan", t, out.bytes(), 2.0 * out.bytes(), out.host() == want);
}

static void bench_lookup(const std::string& path) {
  const LookupFile f(path);
  Buffer<GridPoint> grid(f.grid);
  Buffer<int32_t> num_nucs(f.num_nucs), mats(f.mats), raw(f.raw);
  Buffer<double> concs(f.concs), cdf(f.cdf);
  Buffer<uint16_t> base(f.base);
  Buffer<uint32_t> words(f.words);
  const LookupView v{f.ngrid, f.bins, f.nuclides, f.max_nucs, grid.get(), num_nucs.get(), mats.get(),
                     concs.get(), cdf.get(), raw.get(), static_cast<int32_t>(f.log_rows),
                     static_cast<int32_t>(f.width), f.block_words, base.get(), words.get()};
  const int threads = 256;
  const unsigned blocks = blocks_for(f.lookups, threads);
  Buffer<int32_t> sums(blocks);
  const auto run = [&](const char* name, double index_bytes, auto launch) {
    const double t = best_seconds(launch);
    const auto h = sums.host();
    const bool ok = std::accumulate(h.begin(), h.end(), int64_t(0)) % 999983 == f.checksum;
    std::printf("%-38s %10.3f ms %9.1f M lookups/s, index %.1f MB  %s\n", name, t * 1e3,
                f.lookups / t / 1e6, index_bytes / 1e6, ok ? "ok" : "WRONG RESULT");
    all_ok &= ok;
  };
  run("XSBench hash, raw index", raw.bytes(), [&] {
    lookup_events<false><<<blocks, threads>>>(v, f.lookups, sums.get()); });
  run("XSBench hash, packed index", base.bytes() + words.bytes(), [&] {
    lookup_events<true><<<blocks, threads>>>(v, f.lookups, sums.get()); });
}

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s <export directory> [repetitions]\n", argv[0]); return 2; }
  const std::string dir = std::string(argv[1]) + "/";
  if (argc > 2) reps = std::max(1, std::atoi(argv[2]));
  bench_copy();
  bench_unpack(dir + "bitpack.bin");
  {
    const auto data = Reader(dir + "bytes.bin").array<uint8_t>();
    for (int k = 1; k <= 5; ++k) bench_rans(dir + "rans" + std::to_string(k) + ".bin", data);
#ifdef WITH_NVCOMP
    bench_nvcomp_ans(data);
#endif
  }
  bench_dot();
  bench_scan();
  bench_lookup(dir + "lookup.bin");
  return all_ok ? 0 : 1;
}
