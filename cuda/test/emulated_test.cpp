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

int main(int argc, char** argv) {
  if (argc != 2) { std::fprintf(stderr, "usage: %s <export directory>\n", argv[0]); return 2; }
  const std::string dir = std::string(argv[1]) + "/";
  {
    PackedFile p(dir + "bitpack.bin");
    PackedView v{p.n, static_cast<int32_t>(p.frame), p.minima.data(), p.widths.data(),
                 p.offsets.data(), p.words.data()};
    std::vector<uint32_t> out(p.expected.size());
    emu_launch(blocks_for(p.n, p.frame), v.frame, [&] { unpack_frames(out.data(), v); });
    check(out == p.expected, "bit-unpacking");
  }
  {
    RansFile r(dir + "rans.bin");
    RansView v{r.n, static_cast<int32_t>(r.chunk), static_cast<int32_t>(r.states.size()),
               r.table.data(), r.states.data(), r.offsets.data(), r.words.data()};
    std::vector<uint8_t> a(r.expected.size()), b(r.expected.size());
    emu_launch(blocks_for(v.nchunks, 64), 64, [&] { rans_decode<true>(a.data(), v); });
    emu_launch(blocks_for(v.nchunks, 64), 64, [&] { rans_decode<false>(b.data(), v); });
    check(a == r.expected, "rANS decoding, table in shared memory");
    check(b == r.expected, "rANS decoding, table in global memory");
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
  for (int64_t n : {1, 7, 2048, 2049, 100003}) {
    std::vector<int32_t> in(n), want(n);
    for (int64_t i = 0; i < n; ++i) in[i] = static_cast<int32_t>((i * 7919) % 101) - 50;
    std::exclusive_scan(in.begin(), in.end(), want.begin(), 0);
    check(scan(in) == want, ("scan of " + std::to_string(n)).c_str());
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
