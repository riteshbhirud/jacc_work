module XSBench

import JACC
using Adapt: Adapt
using ..BitPacking: read_bits

export Problem, simulate, index_bytes, REFERENCE_CHECKSUM

const N_MATERIALS = 12
const CHECKSUM_MODULUS = 999983
const REFERENCE_CHECKSUM = 952131
const STARTING_SEED = UInt64(1070)

struct GridPoint{T}
    energy::T
    xs::NTuple{5, T}
end

const LCG_A = UInt64(2806196910506780709)
const LCG_MASK = (UInt64(1) << 63) - UInt64(1)

@inline lcg_next(seed) = (LCG_A * seed + UInt64(1)) & LCG_MASK
@inline to_unit(::Type{T}, seed) where {T} = T(seed) / T(9.223372036854775808e18)

mutable struct Stream
    seed::UInt64
end
function draw!(s::Stream)
    s.seed = lcg_next(s.seed)
    return to_unit(Float64, s.seed)
end

@inline function lcg_skip(seed::UInt64, n::UInt64)
    a, c = LCG_A, UInt64(1)
    an, cn = UInt64(1), UInt64(0)
    while n > 0
        if n & 1 != 0
            an *= a
            cn = cn * a + c
        end
        c *= a + UInt64(1)
        a *= a
        n >>= 1
    end
    return (an * seed + cn) & LCG_MASK
end

struct RawIndex{V}
    nuclides::Int
    data::V
end
Adapt.adapt_structure(to, x::RawIndex) = RawIndex(x.nuclides, Adapt.adapt(to, x.data))
@inline index_at(x::RawIndex, row, nuc) = @inbounds Int(x.data[row * x.nuclides + nuc + 1])

struct PackedIndex{VB, VW}
    nuclides::Int
    log_rows::Int
    width::Int
    block_words::Int
    base::VB
    words::VW
end
Adapt.adapt_structure(to, x::PackedIndex) = PackedIndex(x.nuclides, x.log_rows,
    x.width, x.block_words, Adapt.adapt(to, x.base), Adapt.adapt(to, x.words))
@inline function index_at(x::PackedIndex, row, nuc)
    block = row >> x.log_rows
    r = row & ((1 << x.log_rows) - 1)
    @inbounds base = Int(x.base[block * x.nuclides + nuc + 1])
    x.width == 0 && return base
    bit = (r * x.nuclides + nuc) * x.width
    return base + Int(read_bits(x.words, block * x.block_words, bit, x.width))
end

index_bytes(x::RawIndex) = sizeof(x.data)
index_bytes(x::PackedIndex) = sizeof(x.base) + sizeof(x.words)

function build_index(row_energy, nrows, sorted_energies, ngrid, niso, log_rows, packed)
    top = ngrid - 2
    column(i) = @view sorted_energies[:, i]
    seed_row(E) = Int32[clamp(searchsortedlast(column(i), E) - 1, 0, top) for i in 1:niso]
    function advance!(cur, E)
        for i in 1:niso
            @inbounds while cur[i] < top && sorted_energies[cur[i] + 2, i] <= E
                cur[i] += Int32(1)
            end
        end
    end
    rows_per_block = 1 << log_rows
    nblocks = cld(nrows, rows_per_block)
    tasks = collect(Iterators.partition(0:(nblocks - 1), cld(nblocks, 4 * Threads.nthreads())))

    if !packed
        data = Vector{Int32}(undef, nrows * niso)
        Threads.@threads for blocks in tasks
            cur = seed_row(row_energy(first(blocks) * rows_per_block))
            for b in blocks, row in (b * rows_per_block):(min((b + 1) * rows_per_block, nrows) - 1)
                advance!(cur, row_energy(row))
                copyto!(data, row * niso + 1, cur, 1, niso)
            end
        end
        return RawIndex(niso, data)
    end

    ngrid <= 65536 || throw(ArgumentError("grid too large for 16-bit block bases"))
    base = Vector{UInt16}(undef, nblocks * niso)
    widest = zeros(Int32, length(tasks))
    Threads.@threads for t in eachindex(tasks)
        blocks = tasks[t]
        cur = seed_row(row_energy(first(blocks) * rows_per_block))
        for b in blocks
            advance!(cur, row_energy(b * rows_per_block))
            for i in 1:niso
                base[b * niso + i] = cur[i]
            end
            advance!(cur, row_energy(min((b + 1) * rows_per_block, nrows) - 1))
            for i in 1:niso
                widest[t] = max(widest[t], cur[i] - Int32(base[b * niso + i]))
            end
        end
    end
    width = 32 - leading_zeros(maximum(widest))
    block_words = cld(rows_per_block * niso * width, 32)
    words = zeros(UInt32, nblocks * block_words + 1)
    Threads.@threads for blocks in tasks
        cur = seed_row(row_energy(first(blocks) * rows_per_block))
        for b in blocks, row in (b * rows_per_block):(min((b + 1) * rows_per_block, nrows) - 1)
            advance!(cur, row_energy(row))
            bit = (row - b * rows_per_block) * niso * width
            for i in 1:niso
                delta = UInt64(cur[i] - Int32(base[b * niso + i])) << (bit & 31)
                k = b * block_words + bit >> 5 + 1
                words[k] |= delta % UInt32
                spill = (delta >> 32) % UInt32
                spill == 0 || (words[k + 1] |= spill)
                bit += width
            end
        end
    end
    return PackedIndex(niso, log_rows, width, block_words, base, words)
end

struct NuclideLookup end
struct HashLookup{I}
    bins::Int
    index::I
end
struct UnionizedLookup{V, I}
    energies::V
    index::I
end
Adapt.adapt_structure(to, m::HashLookup) = HashLookup(m.bins, Adapt.adapt(to, m.index))
Adapt.adapt_structure(to, m::UnionizedLookup) =
    UnionizedLookup(Adapt.adapt(to, m.energies), Adapt.adapt(to, m.index))

index_bytes(::NuclideLookup) = 0
index_bytes(m::HashLookup) = index_bytes(m.index)
index_bytes(m::UnionizedLookup) = index_bytes(m.index) + sizeof(m.energies)

@inline function bisect(energy::F, E, lo, hi) where {F}
    while hi - lo > 1
        mid = lo + ((hi - lo) >> 1)
        if energy(mid) > E
            hi = mid
        else
            lo = mid
        end
    end
    return lo
end

@inline locate(::NuclideLookup, E) = 0
@inline locate(m::HashLookup, E) = min(unsafe_trunc(Int, E * m.bins), m.bins - 1)
@inline locate(m::UnionizedLookup, E) =
    bisect(k -> (@inbounds m.energies[k + 1]), E, 0, length(m.energies))

@inline function lower_point(::NuclideLookup, row, nuc, E, grid, ngrid)
    energy = k -> @inbounds grid[nuc * ngrid + k + 1].energy
    return bisect(energy, E, 0, ngrid - 1)
end
@inline function lower_point(m::HashLookup, row, nuc, E, grid, ngrid)
    energy = k -> @inbounds grid[nuc * ngrid + k + 1].energy
    lo = index_at(m.index, row, nuc)
    hi = row == m.bins - 1 ? ngrid - 1 : index_at(m.index, row + 1, nuc) + 1
    E <= energy(lo) && return 0
    E >= energy(hi) && return ngrid - 2
    return bisect(energy, E, lo, hi)
end
@inline lower_point(m::UnionizedLookup, row, nuc, E, grid, ngrid) =
    index_at(m.index, row, nuc)

@inline function pick_material(roll, cdf)
    for m in 1:(N_MATERIALS - 1)
        @inbounds roll < cdf[m + 1] && return m
    end
    return 0
end

@inline function macro_xs(E, mat, method, grid::AbstractVector{GridPoint{T}}, ngrid,
        num_nucs, mats, concs, max_nucs) where {T}
    row = locate(method, E)
    total = (zero(T), zero(T), zero(T), zero(T), zero(T))
    @inbounds for j in 1:num_nucs[mat + 1]
        nuc = Int(mats[mat * max_nucs + j])
        conc = concs[mat * max_nucs + j]
        k = nuc * ngrid + lower_point(method, row, nuc, E, grid, ngrid) + 1
        lo = grid[k]
        hi = grid[k + 1]
        f = (hi.energy - E) / (hi.energy - lo.energy)
        total = map((t, h, l) -> t + conc * (h - f * (h - l)), total, hi.xs, lo.xs)
    end
    return total
end

@inline function largest_channel(xs)
    best, at = xs[1], 1
    @inbounds for j in 2:5
        xs[j] > best && ((best, at) = (xs[j], j))
    end
    return at
end

@inline function lookup(i, method, grid::AbstractVector{GridPoint{T}}, ngrid,
        num_nucs, mats, concs, max_nucs, cdf) where {T}
    seed = lcg_next(lcg_skip(STARTING_SEED, UInt64(2 * (i - 1))))
    E = to_unit(T, seed)
    mat = pick_material(to_unit(T, lcg_next(seed)), cdf)
    return Int64(largest_channel(
        macro_xs(E, mat, method, grid, ngrid, num_nucs, mats, concs, max_nucs)))
end

struct Problem{T, M, VG, VI, VT}
    method::M
    grid::VG
    ngrid::Int
    num_nucs::VI
    mats::VI
    concs::VT
    max_nucs::Int
    cdf::VT
end
Base.eltype(::Problem{T}) where {T} = T

index_bytes(p::Problem) = index_bytes(p.method)
grid_bytes(p::Problem) = sizeof(p.grid)

function materials(niso)
    fuel = [58, 59, 60, 61, 40, 42, 43, 44, 45, 46, 1, 2, 3, 7, 8, 9, 10, 29, 57,
        47, 48, 0, 62, 15, 33, 34, 52, 53, 54, 55, 56, 18, 23, 41]
    niso == 68 || append!(fuel, 68:(68 + 321 - 34 - 1))
    clad = [63, 64, 65, 66, 67]
    water = [24, 41, 4, 5]
    vessel = [19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 27, 28, 29, 30, 31, 32, 26,
        49, 50, 51, 11, 12, 13, 14, 6, 16, 17]
    steel = [water; 19; 20; 21; 22; 35; 36; 37; 38; 39; 25; 49; 50; 51; 11; 12; 13; 14]
    return [fuel, clad, water, water, vessel, steel, steel, steel, steel, steel,
        [water; clad], [water; clad]]
end

const MATERIAL_ODDS = [0.140, 0.052, 0.275, 0.134, 0.154, 0.064, 0.066, 0.055,
    0.008, 0.015, 0.025, 0.013]

function Problem(::Type{T} = Float64; size::Symbol = :large, method::Symbol = :hash,
        packed::Bool = false, bins::Integer = 10_000,
        ngrid::Integer = 11303, log_rows::Integer = method === :hash ? 3 : 6) where {T}
    niso = size === :small ? 68 : 355
    stream = Stream(42)
    raw = Matrix{GridPoint{Float64}}(undef, ngrid, niso)
    for k in eachindex(raw)
        v = ntuple(_ -> draw!(stream), Val(6))
        raw[k] = GridPoint(v[1], v[2:6])
    end
    Threads.@threads for i in 1:niso
        sort!(@view(raw[:, i]); by = g -> g.energy)
    end
    grid = [GridPoint{T}(g.energy, g.xs) for g in raw]
    energies = [g.energy for g in grid]

    lookup_method = if method === :nuclide
        NuclideLookup()
    elseif method === :hash
        du = 1.0 / bins
        ix = build_index(row -> T(row * du), bins, energies, ngrid, niso, log_rows, packed)
        HashLookup(Int(bins), ix)
    elseif method === :unionized
        all_energies = sort(vec(energies))
        ix = build_index(row -> @inbounds(all_energies[row + 1]), length(all_energies),
            energies, ngrid, niso, log_rows, packed)
        UnionizedLookup(all_energies, ix)
    else
        throw(ArgumentError("method must be :nuclide, :hash or :unionized"))
    end

    lists = materials(niso)
    max_nucs = maximum(length, lists)
    mats = zeros(Int32, max_nucs * N_MATERIALS)
    concs = zeros(T, max_nucs * N_MATERIALS)
    stream = Stream(STARTING_SEED * STARTING_SEED)
    for (m, list) in enumerate(lists), (j, nuc) in enumerate(list)
        mats[(m - 1) * max_nucs + j] = nuc
        concs[(m - 1) * max_nucs + j] = T(draw!(stream))
    end
    # same summation order as XSBench, rounding matters for the checksum
    cdf = T[foldl(+, MATERIAL_ODDS[(m + 1):-1:2]; init = 0.0) for m in 0:(N_MATERIALS - 1)]

    d = JACC.array
    dev = to_backend(lookup_method)
    g, nn, mt = d(vec(grid)), d(Int32.(length.(lists))), d(mats)
    cs, cd = d(concs), d(cdf)
    return Problem{T, typeof(dev), typeof(g), typeof(nn), typeof(cs)}(
        dev, g, Int(ngrid), nn, mt, cs, max_nucs, cd)
end

to_backend(m::NuclideLookup) = m
to_backend(m::HashLookup) = HashLookup(m.bins, to_backend(m.index))
to_backend(m::UnionizedLookup) = UnionizedLookup(JACC.array(m.energies), to_backend(m.index))
to_backend(x::RawIndex) = RawIndex(x.nuclides, JACC.array(x.data))
to_backend(x::PackedIndex) = PackedIndex(x.nuclides, x.log_rows, x.width,
    x.block_words, JACC.array(x.base), JACC.array(x.words))

function simulate(p::Problem, lookups::Integer)
    total = JACC.parallel_reduce(lookup, Int(lookups), p.method, p.grid, p.ngrid,
        p.num_nucs, p.mats, p.concs, p.max_nucs, p.cdf; op = +, init = Int64(0))
    return Int(total % CHECKSUM_MODULUS)
end

end
