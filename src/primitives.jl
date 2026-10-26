module Primitives

import JACC

export exclusive_scan!, histogram, radix_sort!, best_time

function best_time(f; n = 10)
    f()
    return minimum(@elapsed(f()) for _ in 1:n)
end

const SCAN_TILE = 256

@inline tile_range(t, tile, n) = ((t - 1) * tile + 1):min(t * tile, n)

function tile_total(t, totals, a, tile, n)
    acc = zero(eltype(a))
    for i in tile_range(t, tile, n)
        @inbounds acc += a[i]
    end
    @inbounds totals[t] = acc
    return nothing
end

function tile_scan(t, a, offsets, tile, n)
    @inbounds acc = offsets[t]
    for i in tile_range(t, tile, n)
        @inbounds v = a[i]
        @inbounds a[i] = acc
        acc += v
    end
    return nothing
end

function serial_scan(_, a, n)
    acc = zero(eltype(a))
    for i in 1:n
        @inbounds v = a[i]
        @inbounds a[i] = acc
        acc += v
    end
    return nothing
end

function exclusive_scan!(a::AbstractVector{T}; tile::Int = SCAN_TILE) where {T}
    n = length(a)
    n == 0 && return zero(T)
    last_value = read_at(a, n)
    scan_level!(a, tile)
    return last_value + read_at(a, n)
end

function scan_level!(a, tile)
    n = length(a)
    if n <= tile
        JACC.parallel_for(serial_scan, 1, a, n)
        return nothing
    end
    ntiles = cld(n, tile)
    totals = JACC.zeros(eltype(a), ntiles)
    JACC.parallel_for(tile_total, ntiles, totals, a, tile, n)
    scan_level!(totals, tile)
    JACC.parallel_for(tile_scan, ntiles, a, totals, tile, n)
    return nothing
end

read_at(a, i) = Array(view(a, i:i))[1]

function count_atomic(i, counts, keys, nbins, copies, block)
    @inbounds k = Int(keys[i])
    c = ((i - 1) >> block) & (copies - 1)
    JACC.@atomic counts[c * nbins + k + 1] += Int32(1)
    return nothing
end

function sum_copies(b, out, counts, nbins, copies)
    acc = Int32(0)
    for c in 0:(copies - 1)
        @inbounds acc += counts[c * nbins + b]
    end
    @inbounds out[b] = acc
    return nothing
end

default_block(keys, copies) = 0
default_block(keys::Array, copies) = max(0, ceil(Int, log2(max(1, length(keys)) / copies)))

function histogram(keys::AbstractVector, nbins::Integer; copies::Integer = 1,
        block::Integer = default_block(keys, copies))
    ispow2(copies) || throw(ArgumentError("copies must be a power of two"))
    counts = JACC.zeros(Int32, nbins * copies)
    JACC.parallel_for(count_atomic, length(keys), counts, keys, Int(nbins),
        Int(copies), Int(block))
    copies == 1 && return counts
    out = JACC.zeros(Int32, nbins)
    JACC.parallel_for(sum_copies, nbins, out, counts, nbins, copies)
    return out
end

const DIGIT_BITS = 4
const NDIGITS = 1 << DIGIT_BITS

@inline digit(k, shift) = Int((k >> shift) & 0x0f)

@inline function bump(lo::UInt64, hi::UInt64, d)
    d < 8 ? (lo + (UInt64(1) << (8 * d)), hi) :
    (lo, hi + (UInt64(1) << (8 * (d - 8))))
end
@inline function packed_count(lo::UInt64, hi::UInt64, d)
    w = d < 8 ? lo >> (8 * d) : hi >> (8 * (d - 8))
    return Int32(w & 0xff)
end

const SORT_TILE = 128  # < 256, see bump

function digit_counts(t, counts, keys, shift, ntiles, n)
    lo = hi = UInt64(0)
    for i in tile_range(t, SORT_TILE, n)
        @inbounds lo, hi = bump(lo, hi, digit(keys[i], shift))
    end
    for d in 0:(NDIGITS - 1)
        @inbounds counts[d * ntiles + t] = packed_count(lo, hi, d)
    end
    return nothing
end

function scatter_tile(t, outk, outv, keys, vals, starts, shift, ntiles, n)
    lo = hi = UInt64(0)
    for i in tile_range(t, SORT_TILE, n)
        @inbounds k = keys[i]
        d = digit(k, shift)
        @inbounds dest = starts[d * ntiles + t] + packed_count(lo, hi, d) + 1
        @inbounds outk[dest] = k
        @inbounds outv[dest] = vals[i]
        lo, hi = bump(lo, hi, d)
    end
    return nothing
end

function radix_sort!(keys::AbstractVector{K}, vals::AbstractVector{V};
        bits::Integer = 8 * sizeof(K)) where {K <: Unsigned, V}
    n = length(keys)
    @assert length(vals) == n
    n <= 1 && return keys, vals
    ntiles = cld(n, SORT_TILE)
    k1, v1 = keys, vals
    k2, v2 = similar(keys), similar(vals)
    counts = JACC.zeros(Int32, NDIGITS * ntiles)
    for shift in 0:DIGIT_BITS:(bits - 1)
        JACC.parallel_for(digit_counts, ntiles, counts, k1, shift, ntiles, n)
        exclusive_scan!(counts)
        JACC.parallel_for(
            scatter_tile, ntiles, k2, v2, k1, v1, counts, shift, ntiles, n)
        k1, k2, v1, v2 = k2, k1, v2, v1
    end
    if k1 !== keys
        copyto!(keys, k1)
        copyto!(vals, v1)
    end
    return keys, vals
end

end
