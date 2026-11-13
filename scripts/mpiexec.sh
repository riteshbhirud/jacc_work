#!/bin/bash
# usage: mpiexec.sh <backend> <ranks> <script> [args...]
cd "$(dirname "$0")/.." || exit 1
backend=$1; ranks=$2; shift 2
exec julia --project="envs/$backend" -e '
    using MPI
    run(`$(MPI.mpiexec()) -n $(ARGS[1]) $(Base.julia_cmd()) -t 1 --project=$(ARGS[2]) $(ARGS[3:end])`)
' "$ranks" "envs/$backend" "$@"
