module BitPacking

import JACC
using Adapt: Adapt
using ..Primitives: exclusive_scan!

export PackedVector, pack, unpack, unpack!, unpack_at, compressed_bytes, ratio

const GROUP = 32

struct PackedVector{T, VT, VI, VW}
    n::Int
    shift::Int  # log2(frame length)
    minima::VT
    widths::VI
    offsets::VI
    words::VW  # padded by one word
end

function PackedVector(n, shift, minima::VT, widths::VI, offsets::VI,
        words::VW) where {VT, VI, VW}
    PackedVector{eltype(VT), VT, VI, VW}(n, shift, minima, widths, offsets, words)
end

Adapt.adapt_structure(to, p::PackedVector) = PackedVector(p.n, p.shift,
    Adapt.adapt(to, p.minima), Adapt.adapt(to, p.widths),
    Adapt.adapt(to, p.offsets), Adapt.adapt(to, p.words))

Base.length(p::PackedVector) = p.n
frame_length(p::PackedVector) = 1 << p.shift
Base.eltype(::PackedVector{T}) where {T} = T

compressed_bytes(p::PackedVector) =
    sizeof(p.minima) + sizeof(p.widths) + sizeof(p.offsets) + sizeof(p.words)
ratio(p::PackedVector{T}) where {T} = p.n * sizeof(T) / compressed_bytes(p)

@inline bits_needed(x::UInt32) = Int32(32 - leading_zeros(x))
@inline low_mask(w) = w >= 32 ? typemax(UInt32) : (UInt32(1) << w) - UInt32(1)

@inline function read_bits(words, base::Integer, bit::Integer, w::Integer)
    k = base + (bit >> 5) + 1
    s = (bit & 31) % UInt32
    @inbounds lo = words[k]
    @inbounds hi = words[k + 1]
    return ((lo >> s) | (hi << (UInt32(32) - s))) & low_mask(w)
end

function frame_header(f, minima, widths, a, frame, n)
    first = (f - 1) * frame + 1
    @inbounds lo = hi = a[first]
    for i in (first + 1):min(f * frame, n)
        @inbounds v = a[i]
        lo = min(lo, v)
        hi = max(hi, v)
    end
    @inbounds minima[f] = lo
    @inbounds widths[f] = bits_needed((hi % UInt32) - (lo % UInt32))
    return nothing
end

@inline value_at(i, a) = @inbounds a[i]

@inline words_in_frame(f, w, frame, n) =
    Int32(cld(min(frame, n - (f - 1) * frame), GROUP)) * w

function frame_words(f, offsets, widths, frame, n)
    @inbounds offsets[f] = words_in_frame(f, widths[f], frame, n)
    return nothing
end

function pack_group(g, words, minima, widths, offsets, a, shift, n)
    first = (g - 1) * GROUP + 1
    f = ((first - 1) >> shift) + 1
    @inbounds w = widths[f]
    w == 0 && return nothing
    @inbounds lo = minima[f] % UInt32
    @inbounds out = Int(offsets[f]) + (((first - 1) & (1 << shift - 1)) >> 5) * w
    acc = UInt64(0)
    held = 0
    for i in first:(first + GROUP - 1)
        v = i <= n ? (@inbounds(a[i]) % UInt32) - lo : UInt32(0)
        acc |= UInt64(v) << held
        held += w
        if held >= 32
            out += 1
            @inbounds words[out] = acc % UInt32
            acc >>= 32
            held -= 32
        end
    end
    return nothing
end

function pack(a::AbstractVector{T}; frame::Integer = 256) where {T <: Union{Int32, UInt32}}
    n = length(a)
    n > 0 || throw(ArgumentError("cannot pack an empty vector"))
    frame == 0 || (frame >= GROUP && ispow2(frame)) ||
        throw(ArgumentError("frame must be 0 or a power of two, at least $GROUP"))
    if frame == 0
        frame = nextpow(2, max(n, GROUP))
        lo = JACC.parallel_reduce(value_at, n, a; op = min, init = typemax(T))
        hi = JACC.parallel_reduce(value_at, n, a; op = max, init = typemin(T))
        minima = JACC.array([lo])
        widths = JACC.array([bits_needed((hi % UInt32) - (lo % UInt32))])
    else
        nframes = cld(n, frame)
        minima = JACC.zeros(T, nframes)
        widths = JACC.zeros(Int32, nframes)
        JACC.parallel_for(frame_header, nframes, minima, widths, a, Int(frame), n)
    end
    nframes = length(widths)
    shift = trailing_zeros(frame)
    offsets = JACC.zeros(Int32, nframes)
    JACC.parallel_for(frame_words, nframes, offsets, widths, Int(frame), n)
    total = exclusive_scan!(offsets)
    words = JACC.zeros(UInt32, Int(total) + 1)
    JACC.parallel_for(pack_group, cld(n, GROUP), words, minima, widths, offsets,
        a, shift, n)
    return PackedVector(n, shift, minima, widths, offsets, words)
end

@inline function unpack_at(p::PackedVector{T}, i::Integer) where {T}
    j = i - 1
    f = (j >> p.shift) + 1
    @inbounds w = p.widths[f]
    @inbounds lo = p.minima[f] % UInt32
    @inbounds base = Int(p.offsets[f])
    w == 0 && return lo % T
    return (read_bits(p.words, base, (j & (1 << p.shift - 1)) * Int(w), w) + lo) % T
end

unpack_kernel(i, out, p) = (@inbounds out[i] = unpack_at(p, i); nothing)

function unpack_group(g, out, p::PackedVector{T}) where {T}
    first = (g - 1) * GROUP + 1
    f = ((first - 1) >> p.shift) + 1
    @inbounds w = p.widths[f]
    @inbounds lo = p.minima[f] % UInt32
    @inbounds next = Int(p.offsets[f]) + (((first - 1) & (1 << p.shift - 1)) >> 5) * w
    acc = UInt64(0)
    held = 0
    mask = low_mask(w)
    for i in first:min(first + GROUP - 1, p.n)
        if held < w
            next += 1
            @inbounds acc |= UInt64(p.words[next]) << held
            held += 32
        end
        @inbounds out[i] = ((acc % UInt32) & mask + lo) % T
        acc >>= w
        held -= w
    end
    return nothing
end

function unpack!(out::AbstractVector{T}, p::PackedVector{T}; by::Symbol = :value) where {T}
    length(out) == p.n || throw(DimensionMismatch("output length"))
    if by === :value
        JACC.parallel_for(unpack_kernel, p.n, out, p)
    elseif by === :group
        JACC.parallel_for(unpack_group, cld(p.n, GROUP), out, p)
    else
        throw(ArgumentError("by must be :value or :group"))
    end
    return out
end

unpack(p::PackedVector{T}; kw...) where {T} = unpack!(JACC.zeros(T, p.n), p; kw...)

end
