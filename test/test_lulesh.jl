using JACCWork.LULESH

# size, cycles, energy from the C++ version
const CASES = [(5, 72, 7.853665e3), (10, 231, 2.720531e4)]
const WITH_30 = get(ENV, "FULL", "0") == "1" ? [CASES; (30, 932, 2.025075e5)] : CASES

@testset "size $nx" for (nx, cycles, energy) in WITH_30
    if HAS_F64
        d = run!(Domain(nx))
        @test d.cycle == cycles
        @test origin_energy(d) ≈ energy rtol = 1e-6
        @test LULESH.asymmetry(d) < 1e-9
    end
    d = run!(Domain(nx, Float32))
    @test abs(d.cycle - cycles) <= 2
    @test origin_energy(d) ≈ energy rtol = 2e-3
end
