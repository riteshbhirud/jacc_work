#include <cmath>
#include <numeric>

#include "cuda_emu.hpp"
#include "kernels.hpp"

static int failures = 0;
static void check(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  failures += !ok;
}
static unsigned blocks_for(int64_t n, int64_t per) { return static_cast<unsigned>((n + per - 1) / per); }

template <class T> static std::vector<T> scan(const std::vector<T>& in) {
  const int64_t n = static_cast<int64_t>(in.size());
  const unsigned tiles = blocks_for(n, kScanTile);
  std::vector<T> sums(tiles), offsets(tiles, T(0)), out(in.size());
  if (tiles > 1) {
    emu_launch(tiles, kScanBlock, [&] { scan_reduce<T>(in.data(), n, sums.data()); });
    offsets = scan(sums);
  }
  emu_launch(tiles, kScanBlock, [&] { scan_tiles<T>(in.data(), n, offsets.data(), out.data()); });
  return out;
}

template <int Block, int Run>
static bool lookback_matches(const std::vector<int32_t>& in, const std::vector<int32_t>& want) {
  const int64_t n = static_cast<int64_t>(in.size());
  SharedBuffer<int32_t> out(in.size() + 1);
  SharedBuffer<uint64_t> status(blocks_for(n, Block * Run));
  SharedBuffer<unsigned> next(1);
  out.get()[n] = 12345;
  const bool ran = emu_launch_concurrent(4, Block, [&] {
    scan_lookback<int32_t, Block, Run>(in.data(), n, out.get(), status.get(), next.get(), 1); });
  return ran && std::equal(want.begin(), want.end(), out.get()) && out.get()[n] == 12345;
}

int main(int argc, char** argv) {
  if (argc != 2) { std::fprintf(stderr, "usage: %s <export directory>\n", argv[0]); return 2; }
  const std::string dir = std::string(argv[1]) + "/";
  {
    PackedFile p(dir + "bitpack.bin");
    PackedView v{p.n, static_cast<int32_t>(p.frame), p.minima.data(), p.widths.data(),
                 p.offsets.data(), p.words.data()};
    std::vector<uint32_t> a(p.expected.size()), b(p.expected.size());
    emu_launch(blocks_for(p.n, p.frame), v.frame, [&] { unpack_frames<1>(a.data(), v); });
    emu_launch(3, v.frame, [&] { unpack_frames<4>(b.data(), v); });
    check(a == p.expected, "bit-unpacking, one frame per block");
    check(b == p.expected, "bit-unpacking, persistent blocks");
  }
  const auto bytes = Reader(dir + "bytes.bin").array<uint8_t>();
  for (const char* name : {"rans1.bin", "rans2.bin", "rans3.bin"}) {
    RansFile r(dir + name);
    RansView v{r.n, static_cast<int32_t>(r.chunk), static_cast<int32_t>(r.offsets.size()),
               r.table.data(), r.states.data(), r.offsets.data(), r.words.data()};
    std::vector<uint8_t> a(bytes.size()), b(bytes.size());
    if (r.lanes == 1) {
      emu_launch(blocks_for(v.nchunks, 64), 64, [&] { rans_decode<true>(a.data(), v); });
      emu_launch(blocks_for(v.nchunks, 64), 64, [&] { rans_decode<false>(b.data(), v); });
    } else {
      emu_launch(3, 64, [&] { rans_decode_lanes<true, true>(a.data(), v); });
      emu_launch(blocks_for(v.nchunks, 2), 64, [&] { rans_decode_lanes<false, false>(b.data(), v); });
      check(a == bytes, "rANS, read-ahead");
      std::fill(a.begin(), a.end(), 0);
      emu_launch(3, 64, [&] { rans_decode_lanes<true, false>(a.data(), v); });
    }
    const std::string what = "rANS, " + std::to_string(r.lanes) + " lanes, chunk " + std::to_string(r.chunk);
    check(a == bytes, (what + ", shared table").c_str());
    check(b == bytes, (what + ", global table").c_str());
  }
  {
    const int64_t n = 100003;
    std::vector<double> x(n), y(n);
    for (int64_t i = 0; i < n; ++i) { x[i] = i % 17; y[i] = i % 5 - 2; }
    std::vector<double> sums(6);
    emu_launch(6, 64, [&] { dot_blocks<double>(x.data(), y.data(), n, sums.data()); });
    check(std::accumulate(sums.begin(), sums.end(), 0.0) ==
              std::inner_product(x.begin(), x.end(), y.begin(), 0.0), "dot product");
  }
  for (int64_t n : {1, 7, 2048, 2049, 3840, 100003}) {
    std::vector<int32_t> in(n), want(n);
    for (int64_t i = 0; i < n; ++i) in[i] = static_cast<int32_t>((i * 7919) % 101) - 50;
    std::exclusive_scan(in.begin(), in.end(), want.begin(), 0);
    check(scan(in) == want, ("scan of " + std::to_string(n)).c_str());
    check(lookback_matches<64, 5>(in, want) && lookback_matches<320, 15>(in, want),
          ("look-back scan of " + std::to_string(n)).c_str());
  }
  for (int complete : {-1, 5, 67, 98, 99}) {
    std::vector<uint64_t> status(101);
    int32_t want = 0, got = 0;
    for (int k = 0; k < 100; ++k) {
      status[k] = pack_status(k == complete ? kComplete : kPartial, k * k - 50);
      if (k >= complete) want += k * k - 50;
    }
    emu_launch(1, 32, [&] {
      const int32_t s = look_back(status.data(), 100, int32_t(7), 0u);
      if (threadIdx.x == 0) got = s; });
    check(got == want && status[100] == pack_status(kComplete, want + 7),
          ("look-back to tile " + std::to_string(complete)).c_str());
  }
  {
    LookupFile f(dir + "lookup.bin");
    LookupView v{f.ngrid, f.bins, f.nuclides, f.max_nucs, f.grid.data(), f.num_nucs.data(),
                 f.mats.data(), f.concs.data(), f.cdf.data(), f.raw.data(),
                 static_cast<int32_t>(f.log_rows), static_cast<int32_t>(f.width), f.block_words,
                 f.base.data(), f.words.data()};
    const unsigned blocks = blocks_for(f.lookups, 64);
    std::vector<int32_t> raw(blocks), packed(blocks);
    emu_launch(blocks, 64, [&] { lookup_events<false>(v, f.lookups, raw.data()); });
    emu_launch(blocks, 64, [&] { lookup_events<true>(v, f.lookups, packed.data()); });
    auto sum = [](const std::vector<int32_t>& s) {
      return std::accumulate(s.begin(), s.end(), int64_t(0)) % 999983; };
    check(sum(raw) == f.checksum, "XSBench lookups, raw index");
    check(sum(packed) == f.checksum, "XSBench lookups, packed index");
  }
  std::printf("%d failure(s)\n", failures);
  return failures != 0;
}
