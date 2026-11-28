# jacc_work

Compression kernels and HPC proxy apps in Julia with [JACC.jl](https://github.com/JuliaGPU/JACC.jl), plus CUDA versions of the main kernels.

- bit-packing, rANS, self-synchronizing tANS
- scan, histogram, radix sort
- XSBench with a compressed lookup index
- BabelStream, Hartree-Fock, LULESH (with MPI)
- `cuda/`: C++/CUDA kernels, benchmarked against CUB and nvCOMP
- `patches/`: faster `parallel_scan` for JACC

## Usage

Environments are in `envs/` (`threads`, `metal`, `cuda`, `amdgpu`).

```sh
julia --project=envs/threads -e 'using Pkg; Pkg.instantiate()'
julia -t auto --project=envs/threads test/runtests.jl
scripts/run_benchmarks.sh threads results/mine
scripts/mpiexec.sh threads 8 test/mpi_lulesh.jl 5
```

On an NVIDIA machine: `scripts/run_cuda.sh results/gpu [nvcomp dir]`

With the patched JACC: `scripts/patched_jacc.sh ../JACC-patched metal`, then use `envs/metal-patched`.

## Status

Tested on an M4 Pro (CPU and Metal), see [docs/results.md](docs/results.md). The CUDA code compiles and passes under CPU emulation but hasn't been run on a GPU yet. `amdgpu` is untested.

Licenses for the original apps are in `THIRD_PARTY_NOTICES.txt`.
