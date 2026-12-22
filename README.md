# jacc_work

Compression kernels and HPC proxy apps in Julia with [JACC.jl](https://github.com/JuliaGPU/JACC.jl), plus CUDA versions of the main kernels.

- bit-packing, rANS, self-synchronizing tANS
- scan, histogram, radix sort
- XSBench with a compressed lookup index
- BabelStream, Hartree-Fock, LULESH (with MPI)
- `cuda/`: C++/CUDA kernels, benchmarked against CUB and nvCOMP
- `patches/`: faster `parallel_scan` for JACC
