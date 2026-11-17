include("common.jl")
using JACCWork.Primitives
n = SMALL ? 2^20 : 2^24
Random.seed!(2)

header("Exclusive scan, UInt32", "elements", "ms", "Gelem/s")
for m in (n >> 4, n >> 2, n)
    host = rand(UInt32(0):UInt32(9), m)
    a = JACC.array(copy(host))
    exclusive_scan!(a)
    Array(a) == [0; accumulate(+, host)[1:(end - 1)]] || error("wrong scan")
    t = best_time(() -> exclusive_scan!(a))
    row(m, fix(1e3t, 3), fix(m / t / 1e9, 2))
end

header("Histogram, $n bytes, 256 bins: Gelem/s by number of copies",
    "data", "1", "4", "16", "64")
for (name, host) in (("uniform", rand(UInt8, n)),
    ("skewed", UInt8.(min.(255, floor.(Int, 4 .* randexp(n))))), ("one bin", fill(0x07, n)))
    a = JACC.array(copy(host))
    want = zeros(Int32, 256)
    foreach(b -> want[b + 1] += 1, host)
    rates = map((1, 4, 16, 64)) do copies
        Array(histogram(a, 256; copies)) == want || error("wrong histogram")
        fix(n / best_time(() -> histogram(a, 256; copies); n = 5) / 1e9, 2)
    end
    row(name, rates...)
end

header("Radix sort, UInt32 keys with UInt32 values", "elements", "ms", "Mkeys/s")
for m in (n >> 4, n >> 2)
    keys = rand(UInt32, m)
    vals = UInt32.(1:m)
    k, v = JACC.array(copy(keys)), JACC.array(copy(vals))
    radix_sort!(k, v)
    order = sortperm(keys; alg = MergeSort)
    (Array(k) == keys[order] && Array(v) == vals[order]) || error("wrong sort")
    t = best_time(() -> radix_sort!(k, v); n = 5)
    row(m, fix(1e3t, 2), fix(m / t / 1e6))
end
