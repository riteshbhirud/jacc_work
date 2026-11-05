using JACCWork.XSBench

const LOOKUPS = 100_000

@testset "all methods agree, $T" for T in (HAS_F64 ? (Float64, Float32) : (Float32,))
    sums = [simulate(Problem(T; size = :small, ngrid = 1000, method, packed), LOOKUPS)
            for (method, packed) in ((:nuclide, false), (:hash, false), (:hash, true),
        (:unionized, false), (:unionized, true))]
    @test allequal(sums)
end

@testset "packed index equals raw index" for method in (:hash, :unionized), log_rows in (0, 3, 5)
    get_index(p) = p.method.index
    raw = get_index(Problem(Float32; size = :small, ngrid = 300, method, bins = 777))
    pk = get_index(Problem(Float32; size = :small, ngrid = 300, method, bins = 777,
        packed = true, log_rows))
    host(x::XSBench.RawIndex) = XSBench.RawIndex(x.nuclides, Array(x.data))
    host(x::XSBench.PackedIndex) = XSBench.PackedIndex(x.nuclides, x.log_rows, x.width,
        x.block_words, Array(x.base), Array(x.words))
    a, b = host(raw), host(pk)
    rows = length(a.data) ÷ a.nuclides
    @test all(XSBench.index_at(a, r, n) == XSBench.index_at(b, r, n)
              for r in 0:(rows - 1), n in 0:(a.nuclides - 1))
end

if HAS_F64
    # XSBench -m event -s small -l 1000000
    @testset "matches the C program (small)" begin
        @test simulate(Problem(Float64; size = :small, method = :hash), 1_000_000) == 999388 % 999983
    end
    if get(ENV, "FULL", "0") == "1"
        @testset "published checksum (large, 17M lookups)" begin
            for packed in (false, true)
                @test simulate(Problem(Float64; packed), 17_000_000) == REFERENCE_CHECKSUM
            end
        end
    end
end
