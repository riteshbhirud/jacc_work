backend: ThreadsBackend, Float64, Julia 1.12.3, 10 threads, Apple M4 Pro

## Exclusive scan, UInt32

| elements | ms | Gelem/s |
|---|---|---|
| 1048576 | 0.044 | 23.92 |
| 4194304 | 0.162 | 25.81 |
| 16777216 | 0.858 | 19.55 |

## Histogram, 16777216 bytes, 256 bins: Gelem/s by number of copies

| data | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| uniform | 0.07 | 0.21 | 9.35 | 9.31 |
| skewed | 0.03 | 0.31 | 7.66 | 7.89 |
| one bin | 0.04 | 0.26 | 5.48 | 5.41 |

## Radix sort, UInt32 keys with UInt32 values

| elements | ms | Mkeys/s |
|---|---|---|
| 1048576 | 4.52 | 231.9 |
| 4194304 | 15.41 | 272.1 |
