backend: ThreadsBackend, Float64, Julia 1.12.3, 10 threads, Apple M4 Pro
copy: 238.7 GB/s (read + write)

## Bit-packing, 33554432 Int32

| data | frame | ratio | pack GB/s in | unpack by value GB/s out | % of copy | unpack by group GB/s out |
|---|---|---|---|---|---|---|
| 10-bit uniform | whole array | 3.2 | 12.0 | 31.3 | 17.2 | 64.5 |
| 10-bit uniform | 32 | 2.46 | 16.0 | 30.4 | 17.9 | 63.7 |
| 10-bit uniform | 256 | 3.08 | 32.4 | 29.6 | 16.4 | 63.3 |
| 10-bit uniform | 1024 | 3.17 | 29.1 | 30.6 | 16.9 | 63.6 |
| clustered | whole array | 1.19 | 19.1 | 31.3 | 24.2 | 48.4 |
| clustered | 32 | 2.88 | 22.7 | 29.9 | 16.9 | 66.2 |
| clustered | 256 | 3.51 | 35.1 | 29.4 | 15.8 | 62.6 |
| clustered | 1024 | 2.88 | 32.1 | 30.1 | 17.0 | 60.1 |
