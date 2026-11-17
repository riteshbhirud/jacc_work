include("common.jl")
using JACCWork.LULESH
sizes = SMALL ? (10, 20) : (30, 60, 90)
cycles = 100
shares = map(sizes) do nx
    d = Domain(nx, F)
    run!(d; cycles = 10)
    foreach(k -> d.seconds[k] = 0.0, collect(keys(d.seconds)))
    t = @elapsed run!(d; cycles)
    isfinite(origin_energy(d)) || error("diverged")
    (nx, t, copy(d.seconds))
end
header("LULESH, $F, $cycles cycles", "elements per side", "s", "FOM (thousand zones/s)")
for (nx, t, _) in shares
    row(nx, fix(t, 3), fix(nx^3 * cycles / t / 1e3, 0))
end
header("Share of time by stage, %", "stage", string.(sizes)...)
for stage in STAGES
    row(stage, (fix(100 * s[stage] / sum(values(s))) for (_, _, s) in shares)...)
end
