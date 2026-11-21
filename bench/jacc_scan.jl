import JACC
JACC.@init_backend

@inline copy_kernel(i, b, a) = (@inbounds b[i] = a[i]; nothing)
@inline dot_kernel(i, a, b) = @inbounds a[i] * b[i]

function best(f; reps = 15)
    f()
    return minimum(@elapsed(f()) for _ in 1:reps)
end

println("backend ", JACC.default_backend(), ", Julia threads ", Threads.nthreads())
println(rpad("elements", 12), lpad("copy GB/s", 12), lpad("dot GB/s", 12),
    lpad("scan ms", 12), lpad("Gelem/s", 10), "  correct")
for n in (2^20, 2^22, 2^25)
    host = UInt32.(mod.(1:n, 7))
    a, b = JACC.array(host), JACC.zeros(UInt32, n)
    x, y = JACC.ones(Float32, n), JACC.ones(Float32, n)
    t_copy = best(() -> (JACC.parallel_for(copy_kernel, n, b, a); JACC.synchronize()))
    t_dot = best(() -> JACC.parallel_reduce(dot_kernel, n, x, y; op = +, init = 0.0f0))
    t_scan = best(() -> JACC.Experimental.parallel_scan(+, b))
    JACC.parallel_for(copy_kernel, n, b, a)
    JACC.Experimental.parallel_scan(+, b)
    ok = Array(b) == accumulate(+, host)
    println(rpad(n, 12), lpad(round(8n / t_copy / 1e9; digits = 1), 12),
        lpad(round(8n / t_dot / 1e9; digits = 1), 12),
        lpad(round(1e3 * t_scan; digits = 3), 12),
        lpad(round(n / t_scan / 1e9; digits = 2), 10), "  ", ok)
end
