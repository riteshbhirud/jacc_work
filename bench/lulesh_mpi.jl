# scripts/mpiexec.sh <backend> <ranks> bench/lulesh_mpi.jl <size> [cycles]
import JACC, MPI
JACC.@init_backend
using JACCWork.LULESH

MPI.Init()
comm = MPI.COMM_WORLD
ranks = MPI.Comm_size(comm)
nx = parse(Int, ARGS[1])
cycles = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 100
T = JACC.default_float()

d = Domain(nx, T; comm = cube_communicator(comm))
run!(d; cycles = 10)
foreach(k -> d.seconds[k] = 0.0, collect(keys(d.seconds)))
MPI.Barrier(comm)
t = @elapsed (run!(d; cycles); MPI.Barrier(comm))
busy = sum(values(d.seconds))
moved = d.seconds[:exchange_forces] + d.seconds[:exchange_gradients]
share = MPI.Allreduce(moved / busy, MPI.MAX, comm)
if MPI.Comm_rank(comm) == 0
    fom = ranks * nx^3 * cycles / t / 1e3
    println("ranks $ranks, $nx^3 each, $T: $(round(t; digits = 3)) s, ",
        "FOM $(round(Int, fom)) thousand zones/s, ",
        "exchange at most $(round(100 * share; digits = 1))% of a rank's time")
end
MPI.Finalize()
