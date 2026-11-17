include("common.jl")
using JACCWork.HartreeFock
cut = F === Float64 ? 1e-12 : 1e-9
header("Hartree-Fock, $F: ms by number of copies", "atoms", "integrals", "1", "4", "16", "64")
for dims in (SMALL ? ((2, 2, 2), (4, 2, 2)) : ((2, 2, 2), (4, 4, 2), (4, 4, 4), (8, 4, 4)))
    mol = helium_grid(dims...)
    n = prod(dims)
    want = Array(fock_matrix(mol, F; cut)[1])
    times = map((1, 4, 16, 64)) do copies
        got = Array(fock_matrix(mol, F; cut, copies)[1])
        isapprox(got, want; rtol = sqrt(eps(F))) || error("wrong matrix")
        fix(1e3 * best_time(() -> fock_matrix(mol, F; cut, copies); n = 3), 2)
    end
    pairs = n * (n + 1) ÷ 2
    row(n, pairs * (pairs + 1) ÷ 2, times...)
end
