include("common.jl")
using JACCWork.BabelStream
n = SMALL ? 2^20 : 2^25
header("BabelStream, $n $F", "kernel", "ms", "GB/s")
for r in run_stream(F, n; reps = 20)
    row(r.name, fix(1e3 * r.seconds, 3), fix(r.gbps))
end
