backend: MetalBackend, Float32, Julia 1.12.3, 4 threads, Apple M4 Pro

## BabelStream, 33554432 Float32

| kernel | ms | GB/s |
|---|---|---|
| Copy | 1.283 | 209.2 |
| Mul | 1.29 | 208.0 |
| Add | 1.882 | 214.0 |
| Triad | 1.863 | 216.2 |
| Dot | 1.247 | 215.3 |
