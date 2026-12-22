using JACCWork: RANS, SelfSyncTANS

Random.seed!(13)
skewed(n, scale) = UInt8.(min.(255, floor.(Int, scale .* randexp(n))))
inputs = Dict(
    "one byte" => UInt8[9],
    "one symbol" => fill(UInt8(200), 10_000),
    "two symbols, very skewed" => UInt8.(rand(100_000) .< 0.001),
    "uniform" => rand(UInt8, 100_001),
    "skewed" => skewed(300_007, 12.0),
    "highly skewed" => skewed(300_000, 0.4),
    "text-like" => repeat(Vector{UInt8}("a stitch in time saves nine; "), 3000))

@testset "rANS: $name, chunk $chunk" for (name, h) in inputs, chunk in (64, 1000, 4096)
    s = RANS.encode(JACC.array(copy(h)); chunk)
    @test Array(RANS.decode(s)) == h
end

@testset "interleaved rANS: $name, chunk $chunk" for (name, h) in inputs, chunk in (128, 4096)
    s = RANS.encode(JACC.array(copy(h)); chunk, lanes = 32)
    @test Array(RANS.decode(s)) == h
end

@testset "self-synchronizing tANS: $name, 2^$table_log states" for (name, h) in inputs,
    table_log in (8, 11)

    s = SelfSyncTANS.encode(h; table_log)
    @testset "subsequence $sub" for sub in (128, 4096)
        out, _ = SelfSyncTANS.decode(s; sub)
        @test Array(out) == h
    end
end

@testset "compression is close to the entropy" begin
    h = skewed(1 << 20, 12.0)
    counts = [count(==(UInt8(b)), h) for b in 0:255]
    limit = RANS.entropy_bits(counts) * length(h) / 8
    rans = RANS.encode(JACC.array(h); chunk = 4096)
    payload = RANS.compressed_bytes(rans) - 512 - 8 * length(rans.states)
    @test limit <= payload + 4 * length(rans.states)
    @test payload < 1.005 * limit
    @test SelfSyncTANS.compressed_bytes(SelfSyncTANS.encode(h; table_log = 11)) < 1.01 * limit
end

@testset "frequency model" begin
    f = RANS.normalize_counts([10^9; ones(Int, 255)], 4096)
    @test sum(f) == 4096 && minimum(f) == 1
    @test_throws ArgumentError RANS.normalize_counts(zeros(Int, 256), 4096)
end
