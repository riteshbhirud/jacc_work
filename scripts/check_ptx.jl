# LIBDEVICE=<libdevice.10.bc> julia --project=envs/ptx scripts/check_ptx.jl <outdir> [groups...]
import JACC, CUDA, Adapt
JACC.@init_backend
using CUDA: CUDACore
using CUDA.CUDACore: GPUCompiler, LLVM, CuDeviceArray, @sm_str

const OUT = mkpath(popfirst!(ARGS))
const X = Base.get_extension(JACC, :CUDAExt)
const CONFIG = GPUCompiler.CompilerConfig(
    GPUCompiler.PTXCompilerTarget(; cap = v"9.0", ptx = v"8.0"),
    CUDACore.CUDACompilerParams(; sm = sm"90", ptx = v"8.0");
    kernel = true, name = nothing, always_inline = false)

if haskey(ENV, "LIBDEVICE")
    @eval function GPUCompiler.link_libraries!(job::CUDACore.AnyCUDAJob, mod::LLVM.Module)
        lib = parse(LLVM.Module, LLVM.MemoryBufferFile(ENV["LIBDEVICE"]); lazy = true)
        lib.triple = mod.triple
        lib.datalayout = mod.datalayout
        LLVM.link!(mod, lib; only_needed = true)
        return
    end
end

struct ToDevice end
Adapt.adapt_storage(::ToDevice, a::Array{T, N}) where {T, N} =
    CuDeviceArray{T, N, 1}(reinterpret(Core.LLVMPtr{T, 1}, 0), size(a))
device(x) = Adapt.adapt(ToDevice(), x)

const SEEN = Dict{Any, Bool}()

function compile(launcher, f, args...)
    types = Tuple{map(a -> Core.Typeof(device(a)), args)...}
    get!(SEEN, (launcher, types)) do
        name = string(length(SEEN) + 1, "_", nameof(launcher), "_", nameof(f))
        try
            job = GPUCompiler.CompilerJob(
                GPUCompiler.methodinstance(typeof(launcher), types), CONFIG)
            asm = GPUCompiler.JuliaContext(_ -> string(GPUCompiler.compile(:asm, job)[1]))
            write(joinpath(OUT, replace(name, r"[^A-Za-z0-9_]" => "") * ".ptx"), asm)
            true
        catch err
            println("FAILED ", name, "\n", first(sprint(showerror, err), 1500))
            false
        end
    end
end

const Threads_ = typeof(JACC.default_backend())

function compile_for(f, n::Integer, x...)
    compile(X._parallel_for_cuda, f, n, f, x...)
end
function compile_for(f, n::NTuple{2, Integer}, x...)
    compile(X._parallel_for_cuda_MN, f, X.BlockIndexerBasic(), n, f, x...)
end

function JACC.parallel_for(f::F, dims::JACC.IDims, x::Vararg{Any, NV}; kw...) where {F, NV}
    Base.invokelatest(compile_for, f, dims, x...)
    JACC.parallel_for(f, Threads_, dims, x...; kw...)
end

function JACC.parallel_reduce(f::F, n::Integer, x::Vararg{Any, NV};
        op::OP = +, init, kw...) where {F, NV, OP}
    ret = [init]
    Base.invokelatest(compile, X._parallel_reduce_cuda, f, n, op, ret, init, f, x...)
    Base.invokelatest(compile, X._reduce_kernel_cuda, op, 1, op, ret, init, ret)
    JACC.parallel_reduce(f, Threads_, n, x...; op, init, kw...)
end

@inline function running_sum(i, partial, final, a)
    @inbounds partial[] += a[i]
    final && (@inbounds a[i] = partial[])
    return nothing
end
if isdefined(X.Experimental, :_scan_reduce)
    a, add, E, S = Int32[1], +, JACC.Experimental, X.Experimental
    fs = Any[(running_sum, (a,))]
    isdefined(E, :_block_offsets_kernel) && push!(fs, (E._block_offsets_kernel, (a, a, add)))
    for (f, x) in fs
        compile(S._scan_reduce, f, 1, add, a, Int32(0), f, x...)
        compile(S._scan_blocks, f, a, a, 1, add, Int32(0), f, x...)
    end
    compile(S._scan_serial_ex, add, a, a, add, Int32(0))
end

include(joinpath(@__DIR__, "..", "test", "runtests.jl"))

bad = count(!, values(SEEN))
println("$(length(SEEN)) kernels compiled to PTX, $bad failed")
exit(bad == 0 ? 0 : 1)
