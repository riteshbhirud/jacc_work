backend: MetalBackend, Float32, Julia 1.12.3, 4 threads, Apple M4 Pro

## Hartree-Fock, Float32: ms by number of copies

| atoms | integrals | 1 | 4 | 16 | 64 |
|---|---|---|---|---|---|
| 8 | 666 | 1.23 | 1.22 | 0.53 | 0.56 |
| 32 | 139656 | 1.18 | 1.12 | 1.18 | 1.13 |
| 64 | 2164240 | 5.86 | 5.86 | 5.94 | 5.83 |
| 128 | 34084896 | 53.37 | 52.51 | 52.04 | 52.61 |
