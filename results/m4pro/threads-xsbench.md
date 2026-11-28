backend: ThreadsBackend, Float64, Julia 1.12.3, 10 threads, Apple M4 Pro

## XSBench large, Float64, 17000000 lookups

| method | index | index MB | M lookups/s | checksum |
|---|---|---|---|---|
| hash | raw | 14.2 | 7.6 | 952131 |
| hash | packed, 1 rows/block | 7.1 | 7.4 | 952131 |
| hash | packed, 8 rows/block | 3.1 | 6.1 | 952131 |
| hash | packed, 32 rows/block | 3.3 | 6.0 | 952131 |
