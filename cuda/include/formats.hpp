#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct PackedView {
  int64_t n;
  int32_t frame;
  const uint32_t* minima;
  const int32_t* widths;
  const int32_t* offsets;
  const uint32_t* words;
};

struct RansView {
  int64_t n;
  int32_t chunk;
  int32_t nchunks;
  const uint32_t* table;  // symbol | (freq-1) << 8 | bias << 20
  const uint32_t* states;  // one per chunk and lane
  const int32_t* offsets;
  const uint16_t* words;
};

struct GridPoint { double energy, xs[5]; };

struct LookupView {
  int64_t ngrid, bins, nuclides, max_nucs;
  const GridPoint* grid;
  const int32_t* num_nucs;
  const int32_t* mats;
  const double* concs;
  const double* cdf;
  const int32_t* raw;
  int32_t log_rows, width;
  int64_t block_words;
  const uint16_t* base;
  const uint32_t* words;
};

class Reader {
 public:
  explicit Reader(const std::string& path) : f_(std::fopen(path.c_str(), "rb")) {
    if (!f_) { std::perror(path.c_str()); std::exit(1); }
  }
  ~Reader() { std::fclose(f_); }
  Reader(const Reader&) = delete;
  Reader& operator=(const Reader&) = delete;

  int64_t scalar() { int64_t v; read(&v, sizeof v); return v; }
  template <class T> std::vector<T> array() {
    std::vector<T> v(static_cast<size_t>(scalar()));
    read(v.data(), v.size() * sizeof(T));
    return v;
  }

 private:
  void read(void* p, size_t bytes) {
    if (bytes && std::fread(p, 1, bytes, f_) != bytes) {
      std::fprintf(stderr, "truncated input file\n"); std::exit(1);
    }
  }
  std::FILE* f_;
};

struct PackedFile {
  int64_t n, frame;
  std::vector<uint32_t> minima; std::vector<int32_t> widths, offsets;
  std::vector<uint32_t> words, expected;
  explicit PackedFile(const std::string& p) {
    Reader r(p);
    n = r.scalar(); frame = r.scalar();
    minima = r.array<uint32_t>(); widths = r.array<int32_t>(); offsets = r.array<int32_t>();
    words = r.array<uint32_t>(); expected = r.array<uint32_t>();
  }
};

struct RansFile {
  int64_t n, chunk, lanes;
  std::vector<uint32_t> table, states; std::vector<int32_t> offsets;
  std::vector<uint16_t> words;
  explicit RansFile(const std::string& p) {
    Reader r(p);
    n = r.scalar(); chunk = r.scalar(); lanes = r.scalar();
    table = r.array<uint32_t>(); states = r.array<uint32_t>(); offsets = r.array<int32_t>();
    words = r.array<uint16_t>();
    words.resize(words.size() + 448);  // the decoder reads ahead
  }
};

struct LookupFile {
  int64_t ngrid, bins, nuclides, max_nucs, log_rows, width, block_words, lookups, checksum;
  std::vector<GridPoint> grid; std::vector<int32_t> num_nucs, mats;
  std::vector<double> concs, cdf; std::vector<int32_t> raw;
  std::vector<uint16_t> base; std::vector<uint32_t> words;
  explicit LookupFile(const std::string& p) {
    Reader r(p);
    for (int64_t* v : {&ngrid, &bins, &nuclides, &max_nucs, &log_rows, &width,
                       &block_words, &lookups, &checksum}) *v = r.scalar();
    grid = r.array<GridPoint>(); num_nucs = r.array<int32_t>(); mats = r.array<int32_t>();
    concs = r.array<double>(); cdf = r.array<double>(); raw = r.array<int32_t>();
    base = r.array<uint16_t>(); words = r.array<uint32_t>();
  }
};
