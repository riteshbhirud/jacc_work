#!/bin/bash
# usage: run_cuda.sh <outdir> [nvcomp dir]
set -eo pipefail
cd "$(dirname "$0")/.."
out=$1; nvcomp=$2; [ -n "$out" ] || { echo "usage: $0 <output directory> [nvCOMP directory]"; exit 1; }
mkdir -p "$out/data"
nvidia-smi --query-gpu=name,driver_version,clocks.max.memory --format=csv | tee "$out/gpu.txt"
julia --project=envs/cuda -e 'using Pkg; Pkg.instantiate()'
julia -t auto --project=envs/cuda test/runtests.jl | tee "$out/tests.txt"
scripts/run_benchmarks.sh cuda "$out"
julia -t auto --project=envs/cuda scripts/export.jl "$out/data" large
make -C cuda ${nvcomp:+NVCOMP="$nvcomp"}
cuda/build/benchmark "$out/data" | tee "$out/native.txt"
