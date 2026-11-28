backend: MetalBackend, Float32, Julia 1.12.3, 4 threads, Apple M4 Pro
entropy bound on the ratio: 1.591

## rANS, 33554432 bytes

| chunk | ratio | % of bound | encode GB/s | decode GB/s |
|---|---|---|---|---|
| 256 | 1.516 | 95.3 | 5.0 | 39.6 |
| 1024 | 1.564 | 98.3 | 5.3 | 31.9 |
| 4096 | 1.577 | 99.1 | 4.2 | 18.2 |
| 16384 | 1.58 | 99.3 | 2.1 | 5.1 |

## Self-synchronizing tANS, ratio 1.569 (98.6% of bound)

| subsequence bits | rounds | decode GB/s |
|---|---|---|
| 512 | 117 | 0.8 |
| 1024 | 58 | 1.4 |
| 4096 | 16 | 3.1 |
| 16384 | 5 | 4.3 |
