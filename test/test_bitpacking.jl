using JACCWork.BitPacking

Random.seed!(12)
roundtrip(h; frame) = begin
    p = pack(JACC.array(copy(h)); frame)
    Array(unpack(p)) == h && Array(unpack(p; by = :group)) == h
end

@testset "every width" begin
    @test all(0:32) do w
        top = w == 32 ? typemax(UInt32) : (UInt32(1) << w) - UInt32(1)
        h = rand(UInt32(0):top, 1000)
        h[1], h[end] = 0, top
        roundtrip(h; frame = 256) && roundtrip(h; frame = 0)
    end
end

@testset "length $n, frame $frame" for n in (1, 31, 32, 33, 1023, 1025, 70_001),
    frame in (0, 32, 256, 1024)

    @test roundtrip(rand(Int32(-500):Int32(900), n); frame)
end

@testset "signed extremes" begin
    @test roundtrip(Int32[typemin(Int32), typemax(Int32), 0, -1, 1]; frame = 32)
end

@testset "mixed widths and constant frames" begin
    h = [fill(Int32(7), 256); rand(Int32, 256); fill(Int32(-3), 256); Int32.(1:100)]
    @test roundtrip(h; frame = 256)
end

@testset "size" begin
    h = rand(UInt32(0):UInt32(1023), 1 << 20)
    p = pack(JACC.array(h); frame = 256)
    @test compressed_bytes(p) == (1 << 20) * 10 ÷ 8 + 4096 * 12 + 4
    @test_throws ArgumentError pack(JACC.array(h); frame = 100)
end
