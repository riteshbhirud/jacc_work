module SelfSyncTANS

import JACC
using Adapt: Adapt
using ..Primitives: exclusive_scan!, histogram
using ..BitPacking: read_bits
using ..RANS: normalize_counts

export TansStream, encode, decode, compressed_bytes, ratio

struct TansStream{VT, VW}
    n::Int
    nbits::Int
    start::UInt32
    table_log::Int
    table::VT
    words::VW
end

Adapt.adapt_structure(to, s::TansStream) = TansStream(s.n, s.nbits, s.start,
    s.table_log, Adapt.adapt(to, s.table), Adapt.adapt(to, s.words))

compressed_bytes(s::TansStream) = 512 + 16 + cld(s.nbits, 8)
ratio(s::TansStream) = s.n / compressed_bytes(s)

function spread_symbols(freq, L)
    slots = Vector{UInt8}(undef, L)
    step = (L >> 1) + (L >> 3) + 3
    pos = 0
    for s in 0:255, _ in 1:freq[s + 1]
        slots[pos + 1] = s
        pos = (pos + step) & (L - 1)
    end
    return slots
end

# symbol | nbits << 8 | base << 12
function build_tables(freq, table_log)
    L = 1 << table_log
    slots = spread_symbols(freq, L)
    first_state = cumsum(freq) .- freq
    seen = zeros(Int, 256)
    table = Vector{UInt32}(undef, L)
    position = Vector{Int}(undef, L)
    for slot in 0:(L - 1)
        s = Int(slots[slot + 1]) + 1
        sub = Int(freq[s]) + seen[s]
        nb = table_log - (63 - leading_zeros(sub))
        base = (sub << nb) - L
        table[slot + 1] = UInt32(s - 1) | UInt32(nb) << 8 | UInt32(base) << 12
        position[Int(first_state[s]) + seen[s] + 1] = slot
        seen[s] += 1
    end
    return table, position, first_state
end

function encode(a::AbstractVector{UInt8}; table_log::Integer = 10)
    n = length(a)
    n > 0 || throw(ArgumentError("cannot encode an empty vector"))
    8 <= table_log <= 12 || throw(ArgumentError("table_log must be in 8:12"))
    host = Array(a)
    counts = zeros(Int, 256)
    foreach(b -> counts[b + 1] += 1, host)
    L = 1 << table_log
    freq = Int.(normalize_counts(counts, L))
    table, position, first_state = build_tables(freq, table_log)

    emitted = Vector{UInt16}(undef, n)
    lengths = Vector{UInt8}(undef, n)
    X = L
    for i in n:-1:1
        s = Int(host[i]) + 1
        f = freq[s]
        nb = 0
        while (X >> nb) >= 2f
            nb += 1
        end
        emitted[i] = X & ((1 << nb) - 1)
        lengths[i] = nb
        X = L + position[first_state[s] + (X >> nb) - f + 1]
    end

    nbits = sum(Int, lengths)
    words = zeros(UInt32, cld(nbits, 32) + 2)
    bit = 0
    for i in 1:n
        k, sh = bit >> 5 + 1, bit & 31
        wide = UInt64(emitted[i]) << sh
        words[k] |= wide % UInt32
        words[k + 1] |= (wide >> 32) % UInt32
        bit += lengths[i]
    end
    return TansStream(n, nbits, UInt32(X - L), Int(table_log),
        JACC.array(table), JACC.array(words))
end

@inline function step_state(s, state, bit)
    @inbounds e = s.table[state + 1]
    nb = Int((e >> 8) & 0x0f)
    return e % UInt8, (e >> 12) + read_bits(s.words, 0, bit, nb), bit + nb
end

@inline function skim(s, bit, state, stop)
    count = Int32(0)
    while bit < stop
        _, state, bit = step_state(s, state, bit)
        count += Int32(1)
    end
    return bit, state, count
end

function first_guess(i, s, sub, from_bit, from_state, end_bit, end_state, counts)
    bit = (i - 1) * sub
    state = i == 1 ? s.start : UInt32(0)
    @inbounds from_bit[i] = bit
    @inbounds from_state[i] = state
    b, st, c = skim(s, bit, state, min(i * sub, s.nbits))
    @inbounds end_bit[i] = b
    @inbounds end_state[i] = st
    @inbounds counts[i] = c
    return nothing
end

function resync(i, s, sub, from_bit, from_state, old_bit, old_state,
        new_bit, new_state, counts, redone)
    @inbounds begin
        bit = i == 1 ? 0 : old_bit[i - 1]
        state = i == 1 ? s.start : old_state[i - 1]
        if bit == from_bit[i] && state == from_state[i]
            new_bit[i] = old_bit[i]
            new_state[i] = old_state[i]
            redone[i] = Int32(0)
        else
            from_bit[i] = bit
            from_state[i] = state
            b, st, c = skim(s, bit, state, min(i * sub, s.nbits))
            new_bit[i] = b
            new_state[i] = st
            counts[i] = c
            redone[i] = Int32(1)
        end
    end
    return nothing
end

function write_symbols(i, out, s, from_bit, from_state, offsets, nsub)
    @inbounds bit = from_bit[i]
    @inbounds state = from_state[i]
    @inbounds from = Int(offsets[i])
    @inbounds to = i == nsub ? s.n : Int(offsets[i + 1])
    for k in (from + 1):to
        symbol, state, bit = step_state(s, state, bit)
        @inbounds out[k] = symbol
    end
    return nothing
end

value_at(i, a) = @inbounds a[i]
fill_symbol(i, out, v) = (@inbounds out[i] = v; nothing)

function decode(s::TansStream; sub::Integer = 4096)
    out = JACC.zeros(UInt8, s.n)
    if s.nbits == 0
        symbol = Array(view(s.table, 1:1))[1] % UInt8
        JACC.parallel_for(fill_symbol, s.n, out, symbol)
        return out, 0
    end
    sub = Int(sub)
    nsub = cld(s.nbits, sub)
    from_bit, end_bit, next_bit = (JACC.zeros(Int64, nsub) for _ in 1:3)
    from_state, end_state, next_state = (JACC.zeros(UInt32, nsub) for _ in 1:3)
    counts = JACC.zeros(Int32, nsub)
    redone = JACC.zeros(Int32, nsub)

    JACC.parallel_for(first_guess, nsub, s, sub, from_bit, from_state,
        end_bit, end_state, counts)
    rounds = 0
    while true
        rounds += 1
        JACC.parallel_for(resync, nsub, s, sub, from_bit, from_state, end_bit,
            end_state, next_bit, next_state, counts, redone)
        end_bit, next_bit = next_bit, end_bit
        end_state, next_state = next_state, end_state
        JACC.parallel_reduce(value_at, nsub, redone; op = +, init = Int32(0)) == 0 && break
    end
    exclusive_scan!(counts)
    JACC.parallel_for(write_symbols, nsub, out, s, from_bit, from_state, counts, nsub)
    return out, rounds
end

end
