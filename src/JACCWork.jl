module JACCWork

import JACC
using Adapt: Adapt

include("primitives.jl")
include("bitpacking.jl")
include("rans.jl")
include("tans_selfsync.jl")
include("babelstream.jl")
include("xsbench.jl")
include("hartreefock.jl")
include("lulesh.jl")

end
