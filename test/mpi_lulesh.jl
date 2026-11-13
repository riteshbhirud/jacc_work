# compare N ranks with a single rank of the same total size
import JACC, MPI
JACC.@init_backend
using JACCWork.LULESH

MPI.Init()
comm = MPI.COMM_WORLD
rank, ranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
n = isempty(ARGS) ? 5 : parse(Int, ARGS[1])
T = JACC.default_float()

d = run!(Domain(n, T; comm = cube_communicator(comm)))
if rank == 0
    side = round(Int, cbrt(ranks))
    one = run!(Domain(n * side, T))
    e, e1 = origin_energy(d), origin_energy(one)
    println("$ranks ranks of $n^3: energy $e, $(d.cycle) cycles")
    println("1 rank of $(n * side)^3: energy $e1, $(one.cycle) cycles")
    tol = T === Float64 ? 1e-9 : 1e-3
    ok = abs(e - e1) <= tol * e1 && abs(d.cycle - one.cycle) <= (T === Float64 ? 0 : 2)
    println(ok ? "PASS" : "FAIL")
    ok || MPI.Abort(comm, 1)
end
MPI.Finalize()
