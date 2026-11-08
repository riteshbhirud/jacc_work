module HartreeFock

import JACC
using SpecialFunctions: erf

export Molecule, helium_grid, read_molecule, fock_matrix, energy

const BOHR_PER_ANGSTROM = 1.889725987722
const TINY = 1.0e-12

struct Molecule
    exponents::Vector{Float64}
    coefficients::Vector{Float64}
    positions::Matrix{Float64}
end

const HELIUM_EXPONENTS = [6.3624214, 1.1589230, 0.3136498]
const HELIUM_COEFFICIENTS = [0.154328967295, 0.535328142282, 0.444634542185]

function helium_grid(nx, ny, nz; spacing = 1.4)
    pos = [spacing * (d == 1 ? x : d == 2 ? y : z)
           for d in 1:3, x in 0:(nx - 1), y in 0:(ny - 1), z in 0:(nz - 1)]
    return Molecule(HELIUM_EXPONENTS, HELIUM_COEFFICIENTS, reshape(pos, 3, :))
end

function read_molecule(path)
    v = Float64[]
    for token in split(read(path, String))
        x = tryparse(Float64, token)
        x === nothing && break
        push!(v, x)
    end
    ng, na = Int(v[1]), Int(v[2])
    basis = reshape(v[3:(2 + 2ng)], 2, ng)
    return Molecule(basis[1, :], basis[2, :], reshape(v[(3 + 2ng):(2 + 2ng + 3na)], 3, na))
end

@inline pow32(x) = x * sqrt(x)

@inline function distance2(r, i, j)
    @inbounds dx, dy, dz = r[1, i] - r[1, j], r[2, i] - r[2, j], r[3, i] - r[3, j]
    return dx * dx + dy * dy + dz * dz
end

@inline function integral(i, j, k, l, ngauss, a, c, r::AbstractArray{T}, cut::T) where {T}
    r2ij = distance2(r, i, j)
    r2kl = distance2(r, k, l)
    f0 = T(2 / sqrt(pi))
    eri = zero(T)
    @inbounds for ib in 1:ngauss, jb in 1:ngauss
        p = a[ib] + a[jb]
        pinv = one(T) / p
        dij = c[ib] * c[jb] * exp(-a[ib] * a[jb] * pinv * r2ij) * pow32(pinv)
        abs(dij) > cut || continue
        px = pinv * (a[ib] * r[1, i] + a[jb] * r[1, j])
        py = pinv * (a[ib] * r[2, i] + a[jb] * r[2, j])
        pz = pinv * (a[ib] * r[3, i] + a[jb] * r[3, j])
        for kb in 1:ngauss, lb in 1:ngauss
            q = a[kb] + a[lb]
            qinv = one(T) / q
            d = dij * c[kb] * c[lb] * exp(-a[kb] * a[lb] * qinv * r2kl) * pow32(qinv)
            abs(d) > cut || continue
            pq = p * q / (p + q)
            dx = px - qinv * (a[kb] * r[1, k] + a[lb] * r[1, l])
            dy = py - qinv * (a[kb] * r[2, k] + a[lb] * r[2, l])
            dz = pz - qinv * (a[kb] * r[3, k] + a[lb] * r[3, l])
            t = pq * (dx * dx + dy * dy + dz * dz)
            root = sqrt(t)
            boys = t > T(TINY) ? erf(root) / root : f0
            eri += d * boys * sqrt(pq)
        end
    end
    return eri
end

@inline function triangle(::Type{T}, n::Int64) where {T}
    i = unsafe_trunc(Int64, sqrt(T(2) * T(n)))
    while i * (i + 1) ÷ 2 < n
        i += 1
    end
    while i * (i - 1) ÷ 2 >= n
        i -= 1
    end
    return i, n - i * (i - 1) ÷ 2
end

function schwarz_bound(ij, bound, ngauss, a, c, r::AbstractArray{T}, cut) where {T}
    i, j = triangle(T, Int64(ij))
    @inbounds bound[ij] = sqrt(abs(integral(i, j, i, j, ngauss, a, c, r, cut)))
    return nothing
end

function scatter_integral(ijkl, fock, copies, bound, ngauss, a, c,
        r::AbstractArray{T}, dens, cut) where {T}
    ij, kl = triangle(T, Int64(ijkl))
    @inbounds bound[ij] * bound[kl] > cut || return nothing
    i, j = triangle(T, ij)
    k, l = triangle(T, kl)
    eri = integral(i, j, k, l, ngauss, a, c, r, cut)
    i == j && (eri *= T(0.5))
    k == l && (eri *= T(0.5))
    i == k && j == l && (eri *= T(0.5))
    m = ((ijkl - 1) & (copies - 1)) + 1
    @inbounds begin
        JACC.@atomic fock[i, j, m] += dens[k, l] * eri * T(4)
        JACC.@atomic fock[k, l, m] += dens[i, j] * eri * T(4)
        JACC.@atomic fock[i, k, m] += -dens[j, l] * eri
        JACC.@atomic fock[i, l, m] += -dens[j, k] * eri
        JACC.@atomic fock[j, k, m] += -dens[i, l] * eri
        JACC.@atomic fock[j, l, m] += -dens[i, k] * eri
    end
    return nothing
end

function sum_copies(i, j, out, fock, copies)
    acc = zero(eltype(out))
    for m in 1:copies
        @inbounds acc += fock[i, j, m]
    end
    @inbounds out[i, j] = acc
    return nothing
end

function fock_matrix(mol::Molecule, ::Type{T} = Float64; copies::Integer = 1,
        cut::Real = 1e-12) where {T}
    ispow2(copies) || throw(ArgumentError("copies must be a power of two"))
    n = size(mol.positions, 2)
    ngauss = length(mol.exponents)
    a = JACC.array(T.(mol.exponents))
    c = JACC.array(T.(mol.coefficients .* (2 .* mol.exponents) .^ 0.75))
    r = JACC.array(T.(mol.positions .* BOHR_PER_ANGSTROM))
    dens = JACC.array(T[i == j ? 1 : 0.1 for i in 1:n, j in 1:n])
    npairs = n * (n + 1) ÷ 2
    bound = JACC.zeros(T, npairs)
    JACC.parallel_for(schwarz_bound, npairs, bound, ngauss, a, c, r, T(cut))
    fock = JACC.zeros(T, n, n, Int(copies))
    JACC.parallel_for(scatter_integral, npairs * (npairs + 1) ÷ 2, fock,
        Int(copies), bound, ngauss, a, c, r, dens, T(cut))
    out = JACC.zeros(T, n, n)
    JACC.parallel_for(sum_copies, (n, n), out, fock, Int(copies))
    return out, dens
end

product_at(i, a, b) = @inbounds a[i] * b[i]

energy(fock, dens) = 0.5 * Float64(JACC.parallel_reduce(product_at, length(fock),
    vec(fock), vec(dens); op = +, init = zero(eltype(fock))))
energy(mol::Molecule, ::Type{T} = Float64; kw...) where {T} =
    energy(fock_matrix(mol, T; kw...)...)

end
