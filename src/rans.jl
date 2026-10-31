module RANS

import JACC
using Adapt: Adapt
using ..Primitives: exclusive_scan!, histogram

export RansStream, encode, decode, decode!, normalize_counts, entropy_bits,
       compressed_bytes, ratio

const PROB_BITS = 12
const PROB_SCALE = 1 << PROB_BITS
const LOWER = UInt32(1) << 16

struct RansStream{VT, VU, VI, VW}
    n::Int
    chunk::Int
    table::VT
    states::VU
    offsets::VI
    words::VW
end

Adapt.adapt_structure(to, s::RansStream) = RansStream(s.n, s.chunk,
    Adapt.adapt(to, s.table), Adapt.adapt(to, s.states),
    Adapt.adapt(to, s.offsets), Adapt.adapt(to, s.words))

compressed_bytes(s::RansStream) =
    512 + sizeof(s.states) + sizeof(s.offsets) + sizeof(s.words)
ratio(s::RansStream) = s.n / compressed_bytes(s)

function entropy_bits(counts)
    total = sum(Int, counts)
    return -sum(c -> c == 0 ? 0.0 : c / total * log2(c / total), counts)
end

function normalize_counts(counts::AbstractVector{<:Integer}, scale::Integer)
    total = sum(Int, counts)
    total > 0 || throw(ArgumentError("no symbols to model"))
    count(>(0), counts) <= scale || throw(ArgumentError("alphabet exceeds the scale"))
    freq = [c == 0 ? 0 : max(1, round(Int, c * scale / total)) for c in counts]
    while (excess = sum(freq) - scale) != 0
        step = -sign(excess)
        cost(s) = (counts[s] == 0 || freq[s] + step < 1) ? Inf :
                  counts[s] * log2(freq[s] / (freq[s] + step))
        s = argmin(cost.(eachindex(freq)))
        freq[s] += step
    end
    return UInt32.(freq)
end

# symbol | (freq - 1) << 8 | (slot - start) << 20
function decode_table(freq)
    table = Vector{UInt32}(undef, PROB_SCALE)
    slot = 0
    for s in 0:255, k in 0:(Int(freq[s + 1]) - 1)
        slot += 1
        table[slot] = UInt32(s) | (freq[s + 1] - 0x01) << 8 | UInt32(k) << 20
    end
    return table
end

function encode_chunk(c, scratch, sizes, states, a, freq, start, chunk, n)
    first = (c - 1) * chunk + 1
    last = min(c * chunk, n)
    out = first + chunk
    x = LOWER
    for i in last:-1:first
        @inbounds s = Int(a[i]) + 1
        @inbounds f = freq[s]
        if UInt64(x) >= UInt64(f) << 20
            out -= 1
            @inbounds scratch[out] = x % UInt16
            x >>= 16
        end
        q = x ÷ f
        @inbounds x = (q << PROB_BITS) + (x - q * f) + start[s]
    end
    @inbounds states[c] = x
    @inbounds sizes[c] = Int32(first + chunk - out)
    return nothing
end

function compact_chunk(c, words, scratch, offsets, total, chunk, nchunks)
    @inbounds from = Int(offsets[c])
    @inbounds to = c == nchunks ? total : Int(offsets[c + 1])
    len = to - from
    src = c * chunk - len
    for k in 1:len
        @inbounds words[from + k] = scratch[src + k]
    end
    return nothing
end

function encode(a::AbstractVector{UInt8}; chunk::Integer = 1024)
    n = length(a)
    n > 0 || throw(ArgumentError("cannot encode an empty vector"))
    chunk = Int(chunk)
    freq = normalize_counts(Array(histogram(a, 256; copies = 16)), PROB_SCALE)
    start = UInt32.(cumsum(freq) .- freq)
    nchunks = cld(n, chunk)
    scratch = JACC.zeros(UInt16, nchunks * chunk)
    offsets = JACC.zeros(Int32, nchunks)
    states = JACC.zeros(UInt32, nchunks)
    JACC.parallel_for(encode_chunk, nchunks, scratch, offsets, states, a,
        JACC.array(freq), JACC.array(start), chunk, n)
    total = Int(exclusive_scan!(offsets))
    words = JACC.zeros(UInt16, max(total, 1))
    JACC.parallel_for(compact_chunk, nchunks, words, scratch, offsets, total,
        chunk, nchunks)
    return RansStream(n, chunk, JACC.array(decode_table(freq)), states, offsets, words)
end

function decode_chunk(c, out, s)
    first = (c - 1) * s.chunk + 1
    last = min(c * s.chunk, s.n)
    @inbounds x = s.states[c]
    @inbounds next = Int(s.offsets[c])
    for i in first:last
        @inbounds e = s.table[(x & UInt32(PROB_SCALE - 1)) + 1]
        @inbounds out[i] = e % UInt8
        x = (((e >> 8) & 0x0fff) + UInt32(1)) * (x >> PROB_BITS) + (e >> 20)
        if x < LOWER
            next += 1
            @inbounds x = (x << 16) | UInt32(s.words[next])
        end
    end
    return nothing
end

function decode!(out::AbstractVector{UInt8}, s::RansStream)
    length(out) == s.n || throw(DimensionMismatch("output length"))
    JACC.parallel_for(decode_chunk, length(s.states), out, s)
    return out
end

decode(s::RansStream) = decode!(JACC.zeros(UInt8, s.n), s)

end
