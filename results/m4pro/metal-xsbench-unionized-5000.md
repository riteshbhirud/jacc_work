backend: MetalBackend, Float32, Julia 1.12.3, 10 threads, Apple M4 Pro

## XSBench large, 5000 levels, Float32, 17000000 lookups

| method | index | index MB | M lookups/s | checksum |
|---|---|---|---|---|
| unionized | raw | 2527.6 | 44.8 | 739530 |
| unionized | packed, 16 rows/block | 322.4 | 37.4 | 739530 |
| unionized | packed, 64 rows/block | 263.1 | 37.6 | 739530 |
