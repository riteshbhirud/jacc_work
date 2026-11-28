backend: ThreadsBackend, Float64, Julia 1.12.3, 10 threads, Apple M4 Pro
entropy bound on the ratio: 1.591

## rANS, 33554432 bytes

| chunk | ratio | % of bound | encode GB/s | decode GB/s |
|---|---|---|---|---|
| 256 | 1.516 | 95.3 | 1.7 | 2.5 |
| 1024 | 1.564 | 98.3 | 1.7 | 2.4 |
| 4096 | 1.577 | 99.1 | 1.8 | 2.5 |
| 16384 | 1.58 | 99.3 | 1.7 | 2.4 |

## Self-synchronizing tANS, ratio 1.569 (98.6% of bound)

| subsequence bits | rounds | decode GB/s |
|---|---|---|
| 512 | 117 | 0.3 |
| 1024 | 58 | 0.5 |
| 4096 | 16 | 1.0 |
| 16384 | 5 | 1.2 |
