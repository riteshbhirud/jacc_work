backend: MetalBackend, Float32, Julia 1.12.3, 4 threads, Apple M4 Pro

## Exclusive scan, UInt32

| elements | ms | Gelem/s |
|---|---|---|
| 1048576 | 0.883 | 1.19 |
| 4194304 | 0.779 | 5.38 |
| 16777216 | 1.689 | 9.93 |

## Histogram, 16777216 bytes, 256 bins: Gelem/s by number of copies

| data | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| uniform | 10.61 | 14.19 | 13.87 | 13.51 |
| skewed | 4.09 | 10.51 | 17.31 | 13.76 |
| one bin | 1.35 | 4.96 | 13.86 | 13.96 |

## Radix sort, UInt32 keys with UInt32 values

| elements | ms | Mkeys/s |
|---|---|---|
| 1048576 | 13.23 | 79.2 |
| 4194304 | 31.62 | 132.6 |
