import JACC
JACC.@init_backend
using JACCWork, Random
using JACCWork.Primitives: best_time

const F = JACC.default_float()
const SMALL = get(ENV, "SMALL", "0") == "1"

function header(title, columns...)
    println("\n## ", title, "\n")
    println("| ", join(columns, " | "), " |")
    println("|", repeat("---|", length(columns)))
end
row(cells...) = println("| ", join(cells, " | "), " |")
fix(x, d = 1) = string(round(x; digits = d))
gbps(bytes, seconds) = fix(bytes / seconds / 1e9)

println("backend: ", nameof(typeof(JACC.default_backend())), ", ", F,
    ", Julia ", VERSION, ", ", Threads.nthreads(), " threads, ", Sys.cpu_info()[1].model)

copy_kernel(i, b, a) = (@inbounds b[i] = a[i]; nothing)

function copy_rate(n)
    a, b = JACC.zeros(UInt32, n), JACC.zeros(UInt32, n)
    return 8n / best_time(() -> JACC.parallel_for(copy_kernel, n, b, a))
end
