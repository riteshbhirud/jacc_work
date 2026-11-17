include("common.jl")
using JACCWork.BitPacking

n = SMALL ? 2^20 : 2^25
Random.seed!(1)
uniform = rand(Int32(0):Int32(1023), n)
clustered = Int32[1_000_000 * ((i >> 12) % 100) + (i * 7919) % 200 for i in 1:n]
ceiling = copy_rate(n)
println("copy: ", fix(ceiling / 1e9), " GB/s (read + write)")

header("Bit-packing, $n Int32", "data", "frame", "ratio", "pack GB/s in",
    "unpack by value GB/s out", "% of copy", "unpack by group GB/s out")
for (name, host) in (("10-bit uniform", uniform), ("clustered", clustered)),
    frame in (0, 32, 256, 1024)

    a = JACC.array(copy(host))
    p = pack(a; frame)
    out = JACC.zeros(Int32, n)
    t_pack = best_time(() -> pack(a; frame); n = 5)
    t_value = best_time(() -> unpack!(out, p))
    Array(out) == host || error("wrong result")
    t_group = best_time(() -> unpack!(out, p; by = :group))
    Array(out) == host || error("wrong result")
    moved = 4n + compressed_bytes(p)
    row(name, frame == 0 ? "whole array" : frame, fix(ratio(p), 2), gbps(4n, t_pack),
        gbps(4n, t_value), fix(100 * moved / t_value / ceiling), gbps(4n, t_group))
end
