backend: ThreadsBackend, Float64, Julia 1.12.3, 10 threads, Apple M4 Pro

## XSBench large, 5000 levels, Float64, 17000000 lookups

| method | index | index MB | M lookups/s | checksum |
|---|---|---|---|---|
| unionized | raw | 2534.7 | 6.7 | 739526 |
| unionized | packed, 16 rows/block | 329.5 | 6.5 | 739526 |
| unionized | packed, 64 rows/block | 270.2 | 6.5 | 739526 |
