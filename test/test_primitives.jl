using JACCWork.Primitives

const SIZES = (1, 2, 255, 256, 257, 65536, 65537, 300_001)
Random.seed!(11)

@testset "exclusive scan n=$n" for n in SIZES
    h = rand(Int32(0):Int32(50), n)
    d = JACC.array(copy(h))
    @test exclusive_scan!(d) == sum(h)
    @test Array(d) == [Int32(0); cumsum(h)[1:(end - 1)]]
end

@testset "histogram copies=$copies" for copies in (1, 8, 16)
    h = UInt8.(min.(255, floor.(Int, 20 .* randexp(100_003))))
    want = zeros(Int32, 256)
    foreach(x -> want[x + 1] += 1, h)
    @test Array(histogram(JACC.array(h), 256; copies)) == want
    @test Array(histogram(JACC.array(h), 256; copies, block = 3)) == want
end

@testset "radix sort n=$n" for n in SIZES
    k = rand(UInt32, n)
    v = UInt32.(1:n)
    dk, dv = radix_sort!(JACC.array(copy(k)), JACC.array(copy(v)))
    p = sortperm(k)
    @test Array(dk) == k[p]
    @test Array(dv) == v[p]
end

@testset "radix sort is stable and honours bits" begin
    k = rand(UInt32(0):UInt32(15), 50_000)
    dk, dv = radix_sort!(JACC.array(copy(k)), JACC.array(UInt32.(1:50_000)); bits = 4)
    p = sortperm(k; alg = MergeSort)
    @test Array(dk) == k[p]
    @test Array(dv) == p
end

@test_throws ArgumentError histogram(JACC.array(UInt8[1, 2]), 256; copies = 7)
