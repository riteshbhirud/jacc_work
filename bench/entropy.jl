include("common.jl")
using JACCWork: RANS, SelfSyncTANS
n = SMALL ? 2^20 : 2^25
Random.seed!(3)
host = UInt8.(min.(255, floor.(Int, 12 .* randexp(n))))
counts = zeros(Int, 256)
foreach(b -> counts[b + 1] += 1, host)
bound = 8 / RANS.entropy_bits(counts)
println("entropy bound on the ratio: ", fix(bound, 3))
a = JACC.array(copy(host))

header("rANS, $n bytes", "chunk", "ratio", "% of bound", "encode GB/s", "decode GB/s")
for chunk in (256, 1024, 4096, 16384)
    s = RANS.encode(a; chunk)
    out = JACC.zeros(UInt8, n)
    t_enc = best_time(() -> RANS.encode(a; chunk); n = 3)
    t_dec = best_time(() -> RANS.decode!(out, s); n = 5)
    Array(out) == host || error("wrong result")
    r = n / RANS.compressed_bytes(s)
    row(chunk, fix(r, 3), fix(100r / bound), gbps(n, t_enc), gbps(n, t_dec))
end

s = SelfSyncTANS.encode(host; table_log = 11)
r = n / SelfSyncTANS.compressed_bytes(s)
header("Self-synchronizing tANS, ratio $(fix(r, 3)) ($(fix(100r / bound))% of bound)",
    "subsequence bits", "rounds", "decode GB/s")
for sub in (512, 1024, 4096, 16384)
    out, rounds = SelfSyncTANS.decode(s; sub)
    Array(out) == host || error("wrong result")
    row(sub, rounds, gbps(n, best_time(() -> SelfSyncTANS.decode(s; sub); n = 5)))
end
