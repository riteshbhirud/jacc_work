# julia --project=envs/threads scripts/export.jl <dir> [small|large]
import JACC
JACC.@init_backend
using JACCWork: BitPacking, RANS, XSBench
using Random

put(io, x::Integer) = write(io, Int64(x))
put(io, a::AbstractArray) = (write(io, Int64(length(a))); write(io, Array(a)))
save(path, fields...) = open(io -> foreach(f -> put(io, f), fields), path, "w")

function main(dir, size)
    mkpath(dir)
    Random.seed!(7)
    large = size == "large"

    n = large ? 1 << 28 : 50_001
    values = Vector{UInt32}(undef, n)
    for chunk in Iterators.partition(1:n, 256)
        lo, w = rand(UInt32(0):UInt32(1 << 20)), rand(0:20)
        for i in chunk
            values[i] = lo + (rand(UInt32) & ((UInt32(1) << w) - UInt32(1)))
        end
    end
    p = BitPacking.pack(JACC.array(values); frame = 256)
    save(joinpath(dir, "bitpack.bin"), p.n, BitPacking.frame_length(p), p.minima, p.widths, p.offsets,
        p.words, values)

    n = large ? 1 << 28 : 50_001
    bytes = UInt8.(min.(255, floor.(Int, 12 .* randexp(n))))
    save(joinpath(dir, "bytes.bin"), bytes)
    dev = JACC.array(bytes)
    streams = large ? [(4096, 1), (1024, 1), (8192, 32), (16384, 32), (65536, 32)] :
              [(512, 1), (1024, 32), (4096, 32)]
    for (k, (chunk, lanes)) in enumerate(streams)
        s = RANS.encode(dev; chunk, lanes)
        save(joinpath(dir, "rans$k.bin"), s.n, s.chunk, s.lanes, s.table, s.states,
            s.offsets, s.words)
    end

    kw = large ? (;) : (; size = :small, ngrid = 500, bins = 1000)
    lookups = large ? 17_000_000 : 10_000
    raw = XSBench.Problem(Float64; method = :hash, kw...)
    packed = XSBench.Problem(Float64; method = :hash, packed = true, kw...)
    ix = packed.method.index
    save(joinpath(dir, "lookup.bin"), raw.ngrid, raw.method.bins, ix.nuclides, raw.max_nucs,
        ix.log_rows, ix.width, ix.block_words, lookups, XSBench.simulate(raw, lookups),
        raw.grid, raw.num_nucs, raw.mats, raw.concs, raw.cdf, raw.method.index.data,
        ix.base, ix.words)
    println("wrote test data to $dir")
end

main(ARGS[1], get(ARGS, 2, "small"))
