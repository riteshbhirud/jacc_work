backend: MetalBackend, Float32, Julia 1.12.3, 4 threads, Apple M4 Pro
copy: 203.1 GB/s (read + write)

## Bit-packing, 33554432 Int32

| data | frame | ratio | pack GB/s in | unpack by value GB/s out | % of copy | unpack by group GB/s out |
|---|---|---|---|---|---|---|
| 10-bit uniform | whole array | 3.2 | 19.9 | 127.8 | 82.6 | 116.0 |
| 10-bit uniform | 32 | 2.46 | 29.3 | 119.4 | 82.7 | 110.7 |
| 10-bit uniform | 256 | 3.08 | 31.7 | 121.3 | 79.1 | 114.9 |
| 10-bit uniform | 1024 | 3.17 | 24.0 | 126.8 | 82.2 | 114.7 |
| clustered | whole array | 1.19 | 16.9 | 105.7 | 96.0 | 70.8 |
| clustered | 32 | 2.88 | 35.6 | 123.8 | 82.1 | 119.0 |
| clustered | 256 | 3.51 | 36.5 | 122.7 | 77.7 | 120.1 |
| clustered | 1024 | 2.88 | 36.7 | 125.1 | 83.0 | 112.8 |
