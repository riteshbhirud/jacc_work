module LULESH

import JACC

export Domain, step!, run!, origin_energy, Serial, cube_communicator, STAGES

const E_CUT, P_CUT, Q_CUT, V_CUT, U_CUT = 1e-7, 1e-7, 1e-7, 1e-10, 1e-7
const HG_COEF, Q_STOP = 3.0, 1e12
const MONOQ_LIMITER, MONOQ_MAX_SLOPE = 2.0, 1.0
const QLC_MONOQ, QQC_MONOQ, QQC = 0.5, 2 / 3, 2.0
const EOS_V_MIN, EOS_V_MAX, P_MIN, E_MIN = 1e-9, 1e9, 0.0, -1e15
const DVOV_MAX, STOP_TIME, DT_MAX = 0.1, 1e-2, 1e-2
const DT_GROWTH_MIN, DT_GROWTH_MAX = 1.1, 1.2
const NO_LIMIT = 1e20

const SYMMETRY = Int32(0)
const FREE = Int32(-1)

const STAGES = (:corner_forces, :gather_forces, :exchange_forces, :move_nodes,
    :kinematics, :gradients, :exchange_gradients, :viscosity_eos, :time_step)

struct Serial end
layout(::Serial) = (0, 0, 0, 1)
sum_shared!(::Serial, fields, nodes) = nothing
exchange_ghosts!(::Serial, fields, nx) = nothing
global_min(::Serial, x) = x

function cube_communicator end

mutable struct Domain{T, C, N <: NamedTuple, E <: NamedTuple}
    comm::C
    nx::Int
    numnode::Int
    numelem::Int
    node::N
    elem::E
    time::Float64
    dt::Float64
    dt_courant::Float64
    dt_hydro::Float64
    cycle::Int
    seconds::Dict{Symbol, Float64}
end

@inline cuberoot(x::Float64) = cbrt(x)
@inline cuberoot(x::Float32) = x^(1.0f0 / 3.0f0)  # cbrt uses Float64, no Metal support

@inline gather8(v, nodes, e) = ntuple(c -> (@inbounds v[nodes[c, e]]), Val(8))

@inline triple(ax, bx, cx, ay, by, cy, az, bz, cz) =
    ax * (by * cz - bz * cy) + bx * (az * cy - ay * cz) + cx * (ay * bz - az * by)

@inline function volume(x::NTuple{8, T}, y, z) where {T}
    d(v, i, j) = @inbounds v[i] - v[j]
    t(p, q, r, s, a, b, c, e) = triple(
        d(x, p, q) + d(x, r, s), d(x, a, b), d(x, c, e),
        d(y, p, q) + d(y, r, s), d(y, a, b), d(y, c, e),
        d(z, p, q) + d(z, r, s), d(z, a, b), d(z, c, e))
    return (t(4, 2, 8, 3, 7, 4, 3, 1) + t(5, 4, 6, 8, 7, 5, 8, 1) +
            t(2, 5, 3, 6, 7, 2, 6, 1)) * T(1 / 12)
end

@inline function face_area2(x, y, z, a, b, c, d)
    f(v) = @inbounds (v[c] - v[a]) - (v[d] - v[b])
    g(v) = @inbounds (v[c] - v[a]) + (v[d] - v[b])
    fx, fy, fz, gx, gy, gz = f(x), f(y), f(z), g(x), g(y), g(z)
    dot = fx * gx + fy * gy + fz * gz
    return (fx * fx + fy * fy + fz * fz) * (gx * gx + gy * gy + gz * gz) - dot * dot
end

@inline function characteristic_length(x::NTuple{8, T}, y, z, vol) where {T}
    a = max(zero(T), face_area2(x, y, z, 1, 2, 3, 4), face_area2(x, y, z, 5, 6, 7, 8),
        face_area2(x, y, z, 1, 2, 6, 5), face_area2(x, y, z, 2, 3, 7, 6),
        face_area2(x, y, z, 3, 4, 8, 7), face_area2(x, y, z, 4, 1, 5, 8))
    return T(4) * vol / sqrt(a)
end

@inline function shape_derivatives(x::NTuple{8, T}, y, z) where {T}
    function jac(v)
        @inbounds a, b, c, d = v[7] - v[1], v[6] - v[4], v[8] - v[2], v[5] - v[3]
        return T(0.125) * (a + b - c - d), T(0.125) * (a - b + c - d),
               T(0.125) * (a + b + c + d)
    end
    xxi, xet, xze = jac(x)
    yxi, yet, yze = jac(y)
    zxi, zet, zze = jac(z)
    cxxi, cxet, cxze = yet * zze - zet * yze, zxi * yze - yxi * zze, yxi * zet - zxi * yet
    cyxi, cyet, cyze = zet * xze - xet * zze, xxi * zze - zxi * xze, zxi * xet - xxi * zet
    czxi, czet, czze = xet * yze - yet * xze, yxi * xze - xxi * yze, xxi * yet - yxi * xet
    corners(p, q, r) = (-p - q - r, p - q - r, p + q - r, -p + q - r)
    vol = T(8) * (xet * cxet + yet * cyet + zet * czet)
    return corners(cxxi, cxet, cxze), corners(cyxi, cyet, cyze), corners(czxi, czet, czze), vol
end

const FACES = ((1, 2, 3, 4), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 8, 4), (4, 8, 5, 1),
    (5, 8, 7, 6))
const NODE_FACES = ((1, 2, 5), (1, 2, 3), (1, 3, 4), (1, 4, 5), (2, 5, 6), (2, 3, 6),
    (3, 4, 6), (4, 5, 6))

@inline function node_normals(x::NTuple{8, T}, y, z) where {T}
    function face(k)
        @inbounds a, b, c, d = FACES[k]
        bis0(v) = @inbounds T(0.5) * (v[d] + v[c] - v[b] - v[a])
        bis1(v) = @inbounds T(0.5) * (v[c] + v[b] - v[d] - v[a])
        x0, y0, z0, x1, y1, z1 = bis0(x), bis0(y), bis0(z), bis1(x), bis1(y), bis1(z)
        return T(0.25) * (y0 * z1 - z0 * y1), T(0.25) * (z0 * x1 - x0 * z1),
               T(0.25) * (x0 * y1 - y0 * x1)
    end
    n = ntuple(face, Val(6))
    at(axis) = ntuple(Val(8)) do c
        @inbounds f = NODE_FACES[c]
        @inbounds n[f[1]][axis] + n[f[2]][axis] + n[f[3]][axis]
    end
    return at(1), at(2), at(3)
end

const VOLUME_STENCIL = ((2, 3, 4, 5, 6, 8), (3, 4, 1, 6, 7, 5), (4, 1, 2, 7, 8, 6),
    (1, 2, 3, 8, 5, 7), (8, 7, 6, 1, 4, 2), (5, 8, 7, 2, 1, 3), (6, 5, 8, 3, 2, 4),
    (7, 6, 5, 4, 3, 1))

@inline function volume_derivative(u::NTuple{8, T}, v) where {T}
    return ntuple(Val(8)) do c
        @inbounds a, b, d, e, f, g = VOLUME_STENCIL[c]
        @inbounds T(1 / 12) *
                  volder(u[a], u[b], u[d], u[e], u[f], u[g], v[a], v[b], v[d], v[e], v[f], v[g])
    end
end
@inline volder(u0, u1, u2, u3, u4, u5, v0, v1, v2, v3, v4, v5) =
    (u1 + u2) * (v0 + v1) - (u0 + u1) * (v1 + v2) + (u0 + u4) * (v3 + v4) -
    (u3 + u4) * (v0 + v4) - (u2 + u5) * (v3 + v5) + (u3 + u5) * (v2 + v5)

const GAMMA = ((1, 1, -1, -1, -1, -1, 1, 1), (1, -1, -1, 1, -1, 1, 1, -1),
    (1, -1, 1, -1, 1, -1, 1, -1), (-1, 1, -1, 1, 1, -1, 1, -1))

@inline sum8(a, b) = @inbounds a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] +
                               a[5] * b[5] + a[6] * b[6] + a[7] * b[7] + a[8] * b[8]

function corner_forces(e, n, m, ::Val{T}) where {T}
    x, y, z = gather8(n.x, m.nodes, e), gather8(n.y, m.nodes, e), gather8(n.z, m.nodes, e)
    @inbounds pressure = m.p[e] + m.q[e]
    nx, ny, nz = node_normals(x, y, z)

    dvdx, dvdy, dvdz = volume_derivative(y, z), volume_derivative(z, x), volume_derivative(x, y)
    @inbounds determ = m.volo[e] * m.v[e]
    volinv = one(T) / determ
    modes = ntuple(Val(4)) do k
        @inbounds g = map(T, GAMMA[k])
        hx, hy, hz = sum8(x, g), sum8(y, g), sum8(z, g)
        ntuple(c -> (@inbounds g[c] - volinv * (dvdx[c] * hx + dvdy[c] * hy + dvdz[c] * hz)),
            Val(8))
    end
    @inbounds coef = -T(HG_COEF) * T(0.01) * m.ss[e] * m.mass[e] / cuberoot(determ)
    function damp(v)
        h = ntuple(k -> sum8((@inbounds modes[k]), v), Val(4))
        return ntuple(Val(8)) do c
            @inbounds coef * (modes[1][c] * h[1] + modes[2][c] * h[2] +
                              modes[3][c] * h[3] + modes[4][c] * h[4])
        end
    end
    hgx = damp(gather8(n.xd, m.nodes, e))
    hgy = damp(gather8(n.yd, m.nodes, e))
    hgz = damp(gather8(n.zd, m.nodes, e))
    Base.Cartesian.@nexprs 8 c -> begin
        @inbounds m.cfx[c, e] = pressure * nx[c] + hgx[c]
        @inbounds m.cfy[c, e] = pressure * ny[c] + hgy[c]
        @inbounds m.cfz[c, e] = pressure * nz[c] + hgz[c]
    end
    return nothing
end

function gather_forces(i, n, m, ::Val{T}) where {T}
    fx = fy = fz = zero(T)
    @inbounds for k in n.corner_start[i]:(n.corner_start[i + 1] - Int32(1))
        c = n.corners[k]
        fx += m.cfx[c]
        fy += m.cfy[c]
        fz += m.cfz[c]
    end
    @inbounds n.fx[i], n.fy[i], n.fz[i] = fx, fy, fz
    return nothing
end

@inline snap(v, cut) = abs(v) < cut ? zero(v) : v

function move_node(i, n, edge, dt, on_axis)
    k = i - 1
    @inbounds minv = one(dt) / n.mass[i]
    @inbounds ax = on_axis[1] && k % edge == 0 ? zero(dt) : n.fx[i] * minv
    @inbounds ay = on_axis[2] && (k ÷ edge) % edge == 0 ? zero(dt) : n.fy[i] * minv
    @inbounds az = on_axis[3] && k ÷ (edge * edge) == 0 ? zero(dt) : n.fz[i] * minv
    cut = oftype(dt, U_CUT)
    @inbounds n.xd[i] = snap(n.xd[i] + ax * dt, cut)
    @inbounds n.yd[i] = snap(n.yd[i] + ay * dt, cut)
    @inbounds n.zd[i] = snap(n.zd[i] + az * dt, cut)
    @inbounds n.x[i] += n.xd[i] * dt
    @inbounds n.y[i] += n.yd[i] * dt
    @inbounds n.z[i] += n.zd[i] * dt
    return nothing
end

function kinematics(e, n, m, dt::T) where {T}
    x, y, z = gather8(n.x, m.nodes, e), gather8(n.y, m.nodes, e), gather8(n.z, m.nodes, e)
    xd, yd, zd = gather8(n.xd, m.nodes, e), gather8(n.yd, m.nodes, e), gather8(n.zd, m.nodes, e)
    vol = volume(x, y, z)
    @inbounds vnew = vol / m.volo[e]
    @inbounds m.vnew[e] = vnew
    @inbounds m.delv[e] = vnew - m.v[e]
    @inbounds m.arealg[e] = characteristic_length(x, y, z, vol)
    half = T(0.5) * dt
    back(p, v) = map((a, b) -> a - half * b, p, v)
    bx, by, bz, det = shape_derivatives(back(x, xd), back(y, yd), back(z, zd))
    rate(b, v) = @inbounds b[1] * (v[1] - v[7]) + b[2] * (v[2] - v[8]) +
                           b[3] * (v[3] - v[5]) + b[4] * (v[4] - v[6])
    @inbounds m.vdov[e] = (rate(bx, xd) + rate(by, yd) + rate(bz, zd)) / det
    return nothing
end

function gradients(e, n, m, ::Val{T}) where {T}
    tiny = T(1e-36)
    x, y, z = gather8(n.x, m.nodes, e), gather8(n.y, m.nodes, e), gather8(n.z, m.nodes, e)
    xd, yd, zd = gather8(n.xd, m.nodes, e), gather8(n.yd, m.nodes, e), gather8(n.zd, m.nodes, e)
    @inbounds vol = m.volo[e] * m.vnew[e]
    norm = one(T) / (vol + tiny)
    di(v) = @inbounds T(0.25) * ((v[2] + v[3] + v[7] + v[6]) - (v[1] + v[4] + v[8] + v[5]))
    dj(v) = @inbounds T(-0.25) * ((v[1] + v[2] + v[6] + v[5]) - (v[4] + v[3] + v[7] + v[8]))
    dk(v) = @inbounds T(0.25) * ((v[5] + v[6] + v[7] + v[8]) - (v[1] + v[2] + v[3] + v[4]))
    I = (di(x), di(y), di(z))
    J = (dj(x), dj(y), dj(z))
    K = (dk(x), dk(y), dk(z))
    function along(a, b, d)
        cx = a[2] * b[3] - a[3] * b[2]
        cy = a[3] * b[1] - a[1] * b[3]
        cz = a[1] * b[2] - a[2] * b[1]
        len = vol / sqrt(cx * cx + cy * cy + cz * cz + tiny)
        return len, cx * norm * d(xd) + cy * norm * d(yd) + cz * norm * d(zd)
    end
    @inbounds m.lxi[e], m.gxi[e] = along(J, K, di)
    @inbounds m.leta[e], m.geta[e] = along(K, I, dj)
    @inbounds m.lzeta[e], m.gzeta[e] = along(I, J, dk)
    return nothing
end

@inline function limiter(g, e, below, above, ::Type{T}) where {T}
    @inbounds here = g[e]
    pick(nb) = nb > 0 ? (@inbounds g[nb]) : nb == SYMMETRY ? here : zero(T)
    norm = one(T) / (here + T(1e-36))
    lo, hi = pick(below) * norm, pick(above) * norm
    phi = T(0.5) * (lo + hi)
    phi = min(phi, lo * T(MONOQ_LIMITER), hi * T(MONOQ_LIMITER))
    return clamp(phi, zero(T), T(MONOQ_MAX_SLOPE))
end

@inline function pressure_of(e_, bvc, vnewc, ::Type{T}) where {T}
    p = bvc * e_
    (abs(p) < T(P_CUT) || vnewc >= T(EOS_V_MAX)) && (p = zero(T))
    return max(p, T(P_MIN))
end

@inline function sound_speed(pbvc, e_, v2, bvc, p, ::Type{T}) where {T}
    s = pbvc * e_ + v2 * bvc * p
    return s <= T(0.1111111e-36) ? T(0.3333333e-18) : sqrt(s)
end

function viscosity_eos(e, m, ::Val{T}) where {T}
    @inbounds begin
        vnew = m.vnew[e]
        ql = qq = zero(T)
        if m.vdov[e] <= 0
            fxi = limiter(m.gxi, e, m.nbr[1, e], m.nbr[2, e], T)
            feta = limiter(m.geta, e, m.nbr[3, e], m.nbr[4, e], T)
            fzeta = limiter(m.gzeta, e, m.nbr[5, e], m.nbr[6, e], T)
            a = min(m.gxi[e] * m.lxi[e], zero(T))
            b = min(m.geta[e] * m.leta[e], zero(T))
            c = min(m.gzeta[e] * m.lzeta[e], zero(T))
            rho = m.mass[e] / (m.volo[e] * vnew)
            ql = -T(QLC_MONOQ) * rho * (a * (1 - fxi) + b * (1 - feta) + c * (1 - fzeta))
            qq = T(QQC_MONOQ) * rho * (a * a * (1 - fxi * fxi) + b * b * (1 - feta * feta) +
                                       c * c * (1 - fzeta * fzeta))
        end

        vc = clamp(vnew, T(EOS_V_MIN), T(EOS_V_MAX))
        e_old, p_old, q_old, delv = m.e[e], m.p[e], m.q[e], m.delv[e]
        comp = one(T) / vc - one(T)
        half = one(T) / (vc - delv * T(0.5)) - one(T)
        vc <= T(EOS_V_MIN) && (half = comp)
        vc >= T(EOS_V_MAX) && (p_old = comp = half = zero(T))
        two3 = T(2 / 3)
        expanding = delv > 0

        en = max(e_old - T(0.5) * delv * (p_old + q_old), T(E_MIN))
        bvc = two3 * (half + one(T))
        ph = pressure_of(en, bvc, vc, T)
        vh = one(T) / (one(T) + half)
        qn = expanding ? zero(T) : sound_speed(two3, en, vh * vh, bvc, ph, T) * ql + qq
        en += T(0.5) * delv * (T(3) * (p_old + q_old) - T(4) * (ph + qn))
        en = max(snap(en, T(E_CUT)), T(E_MIN))

        bvc = two3 * (comp + one(T))
        pn = pressure_of(en, bvc, vc, T)
        qt = expanding ? zero(T) : sound_speed(two3, en, vc * vc, bvc, pn, T) * ql + qq
        en -= (T(7) * (p_old + q_old) - T(8) * (ph + qn) + (pn + qt)) * delv * T(1 / 6)
        en = max(snap(en, T(E_CUT)), T(E_MIN))
        pn = pressure_of(en, bvc, vc, T)
        if !expanding
            qn = snap(sound_speed(two3, en, vc * vc, bvc, pn, T) * ql + qq, T(Q_CUT))
        end

        m.p[e], m.e[e], m.q[e] = pn, en, qn
        m.ss[e] = sound_speed(two3, en, vc * vc, bvc, pn, T)
        m.v[e] = abs(vnew - one(T)) < T(V_CUT) ? one(T) : vnew
    end
    return nothing
end

function courant_limit(e, m, ::Val{T}) where {T}
    @inbounds vdov, len, ss = m.vdov[e], m.arealg[e], m.ss[e]
    @inbounds (m.vnew[e] <= 0 || m.q[e] > T(Q_STOP)) && return -one(T)
    vdov == 0 && return T(NO_LIMIT)
    s = ss * ss
    vdov < 0 && (s += T(64 * QQC * QQC) * len * len * vdov * vdov)
    return min(T(NO_LIMIT), len / sqrt(s))
end

function hydro_limit(e, vdov, ::Val{T}) where {T}
    @inbounds r = vdov[e]
    return r == 0 ? T(NO_LIMIT) : T(DVOV_MAX) / (abs(r) + T(1e-20))
end

function Domain(nx::Integer, ::Type{T} = Float64; comm = Serial()) where {T}
    nx = Int(nx)
    col, row, plane, side = layout(comm)
    edge, total = nx + 1, nx * side
    numnode, numelem = edge^3, nx^3
    node_id(i, j, k) = 1 + i + edge * (j + edge * k)
    elem_id(i, j, k) = 1 + i + nx * (j + nx * k)
    coord(o, i) = 1.125 * (o * nx + i) / total

    x = [coord(col, i) for i in 0:nx, _ in 0:nx, _ in 0:nx]
    y = [coord(row, j) for _ in 0:nx, j in 0:nx, _ in 0:nx]
    z = [coord(plane, k) for _ in 0:nx, _ in 0:nx, k in 0:nx]

    nodes = Matrix{Int32}(undef, 8, numelem)
    nbr = Matrix{Int32}(undef, 6, numelem)
    locations = (col, row, plane)
    for k in 0:(nx - 1), j in 0:(nx - 1), i in 0:(nx - 1)
        e = elem_id(i, j, k)
        nodes[:, e] .= (node_id(i, j, k), node_id(i + 1, j, k), node_id(i + 1, j + 1, k),
            node_id(i, j + 1, k), node_id(i, j, k + 1), node_id(i + 1, j, k + 1),
            node_id(i + 1, j + 1, k + 1), node_id(i, j + 1, k + 1))
        at = (i, j, k)
        for axis in 1:3
            stride = nx^(axis - 1)
            u, v = axis == 1 ? (j, k) : axis == 2 ? (i, k) : (i, j)
            ghost(face) = numelem + (face - 1) * nx^2 + v * nx + u + 1
            nbr[2axis - 1, e] = at[axis] > 0 ? e - stride :
                                locations[axis] == 0 ? SYMMETRY : ghost(2axis - 1)
            nbr[2axis, e] = at[axis] < nx - 1 ? e + stride :
                            locations[axis] == side - 1 ? FREE : ghost(2axis)
        end
    end

    corner_start = zeros(Int32, numnode + 1)
    foreach(v -> corner_start[v + 1] += 1, nodes)
    corner_start[1] = 1
    cumsum!(corner_start, corner_start)
    fill_at = copy(corner_start)
    corners = Vector{Int32}(undef, 8 * numelem)
    for c in eachindex(nodes)
        v = nodes[c]
        corners[fill_at[v]] = c
        fill_at[v] += 1
    end

    volo = Vector{Float64}(undef, numelem)
    mass = zeros(numnode)
    for e in 1:numelem
        volo[e] = volume(gather8(x, nodes, e), gather8(y, nodes, e), gather8(z, nodes, e))
        for c in 1:8
            mass[nodes[c, e]] += volo[e] / 8
        end
    end

    e0 = 3.948746e7 * (total / 45)^3
    dt = 0.5 * cbrt(volo[1]) / sqrt(2 * e0)
    en = zeros(numelem)
    col + row + plane == 0 && (en[1] = e0)

    dev(a) = JACC.array(T.(vec(a)))
    zn(k = numnode) = JACC.zeros(T, k)
    node = (x = dev(x), y = dev(y), z = dev(z), xd = zn(), yd = zn(), zd = zn(),
        fx = zn(), fy = zn(), fz = zn(), mass = dev(mass),
        corner_start = JACC.array(corner_start), corners = JACC.array(corners))
    ze() = JACC.zeros(T, numelem)
    zg() = JACC.zeros(T, numelem + 6 * nx^2)
    zc() = JACC.zeros(T, 8, numelem)
    elem = (nodes = JACC.array(nodes), nbr = JACC.array(nbr), e = dev(en), p = ze(),
        q = ze(), v = JACC.ones(T, numelem), ss = ze(), volo = dev(volo), mass = dev(volo),
        vnew = ze(), delv = ze(), vdov = ze(), arealg = ze(), lxi = ze(), leta = ze(),
        lzeta = ze(), gxi = zg(), geta = zg(), gzeta = zg(), cfx = zc(), cfy = zc(),
        cfz = zc())
    sum_shared!(comm, (node.mass,), edge)
    return Domain{T, typeof(comm), typeof(node), typeof(elem)}(comm, nx, numnode, numelem,
        node, elem, 0.0, dt, NO_LIMIT, NO_LIMIT, 0, Dict(s => 0.0 for s in STAGES))
end

function advance_clock!(d::Domain)
    left = STOP_TIME - d.time
    if d.cycle != 0
        new = NO_LIMIT
        d.dt_courant < new && (new = d.dt_courant / 2)
        d.dt_hydro < new && (new = d.dt_hydro * 2 / 3)
        new = global_min(d.comm, new)
        ratio = new / d.dt
        if 1 <= ratio < DT_GROWTH_MIN
            new = d.dt
        elseif ratio > DT_GROWTH_MAX
            new = d.dt * DT_GROWTH_MAX
        end
        d.dt = min(new, DT_MAX)
    end
    if d.dt < left < 4 * d.dt / 3
        left = 2 * d.dt / 3
    end
    left < d.dt && (d.dt = left)
    d.time += d.dt
    d.cycle += 1
    return nothing
end

function step!(d::Domain{T}) where {T}
    advance_clock!(d)
    n, m, dt, V = d.node, d.elem, T(d.dt), Val(T)
    edge = d.nx + 1
    col, row, plane, _ = layout(d.comm)
    clock(f, stage) = (d.seconds[stage] += @elapsed f(); nothing)

    clock(:corner_forces) do
        JACC.parallel_for(corner_forces, d.numelem, n, m, V)
    end
    clock(:gather_forces) do
        JACC.parallel_for(gather_forces, d.numnode, n, m, V)
    end
    clock(() -> sum_shared!(d.comm, (n.fx, n.fy, n.fz), edge), :exchange_forces)
    clock(:move_nodes) do
        JACC.parallel_for(move_node, d.numnode, n, edge, dt, (col == 0, row == 0, plane == 0))
    end
    clock(:kinematics) do
        JACC.parallel_for(kinematics, d.numelem, n, m, dt)
    end
    clock(:gradients) do
        JACC.parallel_for(gradients, d.numelem, n, m, V)
    end
    clock(() -> exchange_ghosts!(d.comm, (m.gxi, m.geta, m.gzeta), d.nx), :exchange_gradients)
    clock(:viscosity_eos) do
        JACC.parallel_for(viscosity_eos, d.numelem, m, V)
    end
    clock(:time_step) do
        big = T(NO_LIMIT)
        c = JACC.parallel_reduce(courant_limit, d.numelem, m, V; op = min, init = big)
        c < 0 && error("cycle $(d.cycle): element volume or viscosity out of range")
        d.dt_courant = c
        d.dt_hydro = JACC.parallel_reduce(hydro_limit, d.numelem, m.vdov, V; op = min, init = big)
    end
    return d
end

function run!(d::Domain; cycles = typemax(Int))
    last = cycles == typemax(Int) ? cycles : d.cycle + cycles
    while d.time < STOP_TIME && d.cycle < last
        step!(d)
    end
    return d
end

origin_energy(d::Domain) = Float64(Array(view(d.elem.e, 1:1))[1])

function asymmetry(d::Domain)
    e = reshape(Float64.(Array(d.elem.e)), d.nx, d.nx, d.nx)
    return maximum(abs(e[i, j, 1] - e[j, i, 1]) for i in 1:(d.nx), j in 1:(d.nx))
end

end
