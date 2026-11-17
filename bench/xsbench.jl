# raw unionized index is 5.7 GB, use GRID=5000 or PACKED=1 if short on memory
include("common.jl")
using JACCWork.XSBench
methods_ = isempty(ARGS) ? [:hash] : Symbol.(ARGS)
size_ = SMALL ? :small : :large
lookups = SMALL ? 10^6 : 17_000_000
ngrid = parse(Int, get(ENV, "GRID", "11303"))
header("XSBench $size_, $ngrid levels, $F, $lookups lookups", "method", "index", "index MB",
    "M lookups/s", "checksum")
for method in methods_
    sums = Int[]
    configs = method === :hash ? [(false, 0), (true, 0), (true, 3), (true, 5)] :
              [(false, 0), (true, 4), (true, 6)]
    get(ENV, "PACKED", "0") == "1" && filter!(first, configs)
    for (packed, log_rows) in configs
        p = Problem(F; size = size_, method, packed, log_rows, ngrid)
        push!(sums, simulate(p, lookups))
        t = best_time(() -> simulate(p, lookups); n = 3)
        row(method, packed ? "packed, $(1 << log_rows) rows/block" : "raw",
            fix(index_bytes(p) / 1e6), fix(lookups / t / 1e6), last(sums))
        p = nothing
        GC.gc()
    end
    allequal(sums) || error("packed and raw lookups differ")
    F === Float64 && !SMALL && ngrid == 11303 && sums[1] != REFERENCE_CHECKSUM && error("wrong checksum")
end
