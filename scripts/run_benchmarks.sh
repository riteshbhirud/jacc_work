#!/bin/bash
# usage: run_benchmarks.sh <backend> <outdir> [threads]
cd "$(dirname "$0")/.." || exit 1
backend=$1; out=$2; threads=${3:-auto}; mkdir -p "$out"; bad=0
for b in stream primitives bitpacking entropy xsbench hartreefock lulesh; do
  start=$SECONDS
  if julia -t "$threads" --project="envs/$backend" "bench/$b.jl" > "$out/$backend-$b.md" 2> "$out/$backend-$b.err"; then
    echo "$backend $b: ok, $((SECONDS - start)) s"; rm "$out/$backend-$b.err"
  else
    echo "$backend $b: FAILED, see $out/$backend-$b.err"; bad=1
  fi
done
exit $bad
