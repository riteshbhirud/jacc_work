# Results

## A100 (native CUDA)

| | first version | now | library |
|---|---|---|---|
| exclusive scan, 2^27 int32 | 2.21 ms | 0.67 ms | CUB 0.68 ms |
| dot, 2^27 doubles | 1.18 ms | 1.18 ms | CUB 1.18 ms |
| rANS decode, 8 KB chunks | - | 592 GB/s, ratio 1.548 | |
| rANS decode, 64 KB chunks | - | 511 GB/s, ratio 1.574 | nvCOMP ANS 609 GB/s, ratio 1.515 |
| rANS decode, one lane, 4 KB chunks | 65 GB/s | 68 GB/s, ratio 1.574 | |
| bit-unpack, 2^28 uint32 | 429 GB/s | 953 GB/s | |

Device copy is 1757 GB/s (read + write). Best of 20 runs.

- Scan: one pass with look-back over 32 tiles at a time. 15 values per thread instead of 16, since a stride of 16 only hits 2 of the 32 shared memory banks.
- rANS: 32 lanes share one stream per chunk, and the stream is loaded into shared memory ahead of the decoder. Read-ahead alone took 8 KB chunks from 382 to 592 GB/s.
- Bit-unpack: blocks loop over frames instead of one launch per frame.

## A100 (JACC)

| | |
|---|---|
| Copy / Triad / Dot | 1664 / 1679 / 1440 GB/s |
| bit-unpack, 10-bit | 419 GB/s |
| LULESH 90^3 | 346 Mz/s |
| HF, 128 atoms | 34 ms |
| scan patch | 2.0x faster at 4M, 2.6x at 34M, same at 1M |

| XSBench index | MB | M/s |
|---|---|---|
| hash, raw | 14.2 | 50.8 |
| hash, packed | 3.1 | 47.1 |
| unionized (full), raw | 5730 | 127.7 |
| unionized (full), packed | 611 | 130.4 |

XSBench with the hash index runs at about 70% of the native CUDA version (73.9 M/s).

## M4 Pro

10 CPU threads (Float64) or the 20-core GPU (Float32).

### Bandwidth (GB/s)

| | Copy | Triad | Dot |
|---|---|---|---|
| GPU | 209 | 216 | 215 |
| CPU | 239 | 224 | 237 |

### JACC scan patch (Metal)

| n | before | after |
|---|---|---|
| 2^20 | 0.77 ms | 0.43 ms |
| 2^22 | 1.9 ms | 0.45 ms |
| 2^25 | 14.4 ms | 1.9 ms |

Block totals were scanned by a single work-item, and each work-item only handled one element. At 2^25 it now runs at copy bandwidth. The patch also adds the missing CPU scan. The AMD/oneAPI changes haven't been run.

### Bit-unpacking (GB/s out, 10-bit values, frame 256)

| | division | shift |
|---|---|---|
| GPU | 21 | 121 |
| CPU | 16 | 30 |

Finding the frame needed a 64-bit division per value. Frames are now powers of two.

### Histogram (Gelem/s, 16 copies)

| | 1 copy | interleaved | blocked |
|---|---|---|---|
| GPU, one bin | 1.4 | 13.4 | 1.4 |
| CPU, one bin | 0.04 | 0.10 | 5.5 |

### Entropy decoding (GPU)

| | ratio | GB/s |
|---|---|---|
| rANS, 256 B chunks | 1.516 | 39.6 |
| rANS, 1 KB | 1.564 | 31.9 |
| rANS, 16 KB | 1.580 | 5.1 |
| self-sync tANS, 16 Kbit | 1.569 | 4.3 |

Entropy bound is 1.591.

### XSBench index

| | MB | CPU M/s | GPU M/s |
|---|---|---|---|
| hash, raw | 14.2 | 7.6 | 18.1 |
| hash, packed | 3.1 | 6.1 | 16.3 |
| unionized (5000 levels), raw | 2535 | 6.7 | 44.8 |
| unionized (5000 levels), packed | 270 | 6.5 | 37.6 |
| unionized (full), packed | 611 | 4.7 | - |

Worth it for the unionized grid, not for hash.

### LULESH

| size | GPU Mz/s | CPU Mz/s |
|---|---|---|
| 30 | 25 | 32 |
| 60 | 130 | 29 |
| 90 | 199 | 28 |

Launch overhead dominates on the GPU at 30^3. In the generated sm_90 code, `corner_forces` uses 220 registers and spills to the stack, so it's the first thing to look at on NVIDIA.

### vs. original codes

| | threads | original | JACC |
|---|---|---|---|
| XSBench hash (M/s) | 1 | 0.82 | 0.82 |
| LULESH 60^3 (Mz/s) | 1 | 4.6 | 4.0 |
| HF, 128 atoms (s) | 10 | 2.1 (whole run) | 1.0 (Fock build) |
