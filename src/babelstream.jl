module BabelStream

import JACC
using ..Primitives: best_time

export run_stream

const SCALAR = 0.4

copy_kernel(i, a, c) = (@inbounds c[i] = a[i]; nothing)
mul_kernel(i, b, c, s) = (@inbounds b[i] = s * c[i]; nothing)
add_kernel(i, a, b, c) = (@inbounds c[i] = a[i] + b[i]; nothing)
triad_kernel(i, a, b, c, s) = (@inbounds a[i] = b[i] + s * c[i]; nothing)
dot_kernel(i, a, b) = @inbounds a[i] * b[i]

dot(a, b) = JACC.parallel_reduce(dot_kernel, length(a), a, b;
    op = +, init = zero(eltype(a)))

function run_stream(::Type{T}, n::Integer; reps = 20) where {T}
    a = JACC.fill(T(0.1), n)
    b = JACC.fill(T(0.2), n)
    c = JACC.fill(T(0.0), n)
    s = T(SCALAR)
    dots = T[]
    kernels = (
        ("Copy", 2, () -> JACC.parallel_for(copy_kernel, n, a, c)),
        ("Mul", 2, () -> JACC.parallel_for(mul_kernel, n, b, c, s)),
        ("Add", 3, () -> JACC.parallel_for(add_kernel, n, a, b, c)),
        ("Triad", 3, () -> JACC.parallel_for(triad_kernel, n, a, b, c, s)),
        ("Dot", 2, () -> push!(dots, dot(a, b))))
    times = fill(Inf, length(kernels))
    for rep in 0:reps, (k, (_, _, run)) in enumerate(kernels)
        t = @elapsed run()
        rep > 0 && (times[k] = min(times[k], t))
    end
    check(a, b, c, dots[end], s, reps + 1)
    return [(name = name, seconds = t, bytes = arrays * n * sizeof(T),
                gbps = arrays * n * sizeof(T) / t / 1e9)
            for ((name, arrays, _), t) in zip(kernels, times)]
end

function check(a, b, c, d, s::T, passes) where {T}
    ga, gb, gc = T(0.1), T(0.2), T(0.0)
    for _ in 1:passes
        gc = ga
        gb = s * gc
        gc = ga + gb
        ga = gb + s * gc
    end
    tol = 100 * eps(T)
    for (name, v, gold) in (("a", a, ga), ("b", b, gb), ("c", c, gc))
        worst = maximum(x -> abs(x - gold), Array(v))
        worst <= tol * abs(gold) || error("BabelStream array $name is off by $worst")
    end
    gold = Float64(ga) * Float64(gb) * length(a)
    tol = clamp(length(a) * eps(T) / 2, 100 * eps(T), 0.01)
    abs(d - gold) <= tol * abs(gold) || error("BabelStream dot: $d, not $gold")
    return nothing
end

end
