import JACC
JACC.@init_backend
using JACCWork, Random, Test

# no Float64 on Metal
const HAS_F64 = JACC.default_float() === Float64
const GROUPS = isempty(ARGS) ?
               ["primitives", "bitpacking", "entropy", "stream", "xsbench", "hartreefock", "lulesh"] : ARGS

@testset "$(nameof(typeof(JACC.default_backend())))" begin
    for g in GROUPS
        @testset "$g" begin
            include("test_$g.jl")
        end
    end
end
