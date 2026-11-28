backend: MetalBackend, Float32, Julia 1.12.3, 4 threads, Apple M4 Pro

## XSBench large, Float32, 17000000 lookups

| method | index | index MB | M lookups/s | checksum |
|---|---|---|---|---|
| hash | raw | 14.2 | 18.1 | 951913 |
| hash | packed, 1 rows/block | 7.1 | 17.9 | 951913 |
| hash | packed, 8 rows/block | 3.1 | 16.3 | 951913 |
| hash | packed, 32 rows/block | 3.3 | 16.6 | 951913 |
