using JACCWork.BabelStream

@test length(run_stream(Float32, 1 << 18; reps = 3)) == 5
HAS_F64 && @test length(run_stream(Float64, 100_003; reps = 3)) == 5
