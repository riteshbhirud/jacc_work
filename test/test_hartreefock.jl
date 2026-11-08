using JACCWork.HartreeFock

# from basic-hf-proxy-omp.f90
const REFERENCE = [("he4", 4.0501764109909928), ("he8", 11.585212609248130)]

@testset "$name" for (name, want) in REFERENCE
    mol = read_molecule(joinpath(@__DIR__, "data", name))
    HAS_F64 && @test energy(mol) ≈ want rtol = 1e-12
    @test energy(mol, Float32; cut = 1e-9) ≈ want rtol = 1e-5
end

@testset "replicated updates give the same matrix" begin
    mol = helium_grid(3, 3, 2)
    T = HAS_F64 ? Float64 : Float32
    f1 = Array(fock_matrix(mol, T; cut = 1e-9)[1])
    f8 = Array(fock_matrix(mol, T; copies = 8, cut = 1e-9)[1])
    @test f1 ≈ f8 rtol = sqrt(eps(T))
end

@testset "triangular index inverts" begin
    tri(i, j) = i * (i - 1) ÷ 2 + j
    @test all(HartreeFock.triangle(T, tri(i, j)) == (i, j)
              for T in (Float32, Float64) for i in (1, 2, 3, 1000, 524_800) for j in (1, i))
end
