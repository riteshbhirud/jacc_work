module JACCWorkMPIExt

import JACC, MPI
using JACCWork: LULESH

struct Cube
    comm::MPI.Comm
    side::Int
    at::NTuple{3, Int}
end

function LULESH.cube_communicator(comm = MPI.COMM_WORLD)
    n = MPI.Comm_size(comm)
    side = round(Int, cbrt(n))
    side^3 == n || throw(ArgumentError("rank count must be a cube (1, 8, 27, ...); got $n"))
    r = MPI.Comm_rank(comm)
    return Cube(comm, side, (r % side, r ÷ side % side, r ÷ side^2))
end

LULESH.layout(c::Cube) = (c.at..., c.side)
LULESH.global_min(c::Cube, x) = MPI.Allreduce(x, MPI.MIN, c.comm)

function neighbour(c::Cube, axis, dir)
    p = c.at[axis] + dir
    0 <= p < c.side || return nothing
    return MPI.Comm_rank(c.comm) + dir * c.side^(axis - 1)
end

@inline function on_layer(axis, n, u, v, w)
    i, j, k = axis == 1 ? (w, u, v) : axis == 2 ? (u, w, v) : (u, v, w)
    return i + n * (j - 1 + n * (k - 1))
end

function pack_face(u, v, buf, field, axis, n, w)
    @inbounds buf[u + n * (v - 1)] = field[on_layer(axis, n, u, v, w)]
    return nothing
end
function add_face(u, v, buf, field, axis, n, w)
    @inbounds field[on_layer(axis, n, u, v, w)] += buf[u + n * (v - 1)]
    return nothing
end
function store_ghosts(i, buf, field, offset)
    @inbounds field[offset + i] = buf[i]
    return nothing
end

function swap_layers(c::Cube, fields, axis, n)
    T = eltype(first(fields))
    links = [(dir, peer) for (dir, peer) in ((-1, neighbour(c, axis, -1)),
        (1, neighbour(c, axis, 1))) if peer !== nothing]
    received = [Matrix{T}(undef, n^2, length(fields)) for _ in links]
    requests = MPI.Request[]
    for ((dir, peer), buf) in zip(links, received)
        push!(requests, MPI.Irecv!(buf, c.comm; source = peer, tag = 10axis - dir))
    end
    outgoing = map(links) do (dir, peer)
        w = dir < 0 ? 1 : n
        host = Matrix{T}(undef, n^2, length(fields))
        face = JACC.zeros(T, n^2)
        for (f, field) in enumerate(fields)
            JACC.parallel_for(pack_face, (n, n), face, field, axis, n, w)
            host[:, f] .= Array(face)
        end
        push!(requests, MPI.Isend(host, c.comm; dest = peer, tag = 10axis + dir))
        host
    end
    GC.@preserve outgoing received MPI.Waitall(requests)
    return [dir => buf for ((dir, _), buf) in zip(links, received)]
end

function LULESH.sum_shared!(c::Cube, fields, n)
    for axis in 1:3
        for (dir, buf) in swap_layers(c, fields, axis, n), (f, field) in enumerate(fields)
            JACC.parallel_for(add_face, (n, n), JACC.array(buf[:, f]), field, axis, n,
                dir < 0 ? 1 : n)
        end
    end
    return nothing
end

function LULESH.exchange_ghosts!(c::Cube, fields, nx)
    for axis in 1:3
        for (dir, buf) in swap_layers(c, (fields[axis],), axis, nx)
            face = dir < 0 ? 2axis - 1 : 2axis
            JACC.parallel_for(store_ghosts, nx^2, JACC.array(buf[:, 1]), fields[axis],
                nx^3 + (face - 1) * nx^2)
        end
    end
    return nothing
end

end
