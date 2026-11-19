using Test
using ReactiveKernelMethods
using ReactiveKernels: @kernel

include("state.jl")
include("program.jl")
include("centering.jl")
include("adaptive_centering.jl")
include("streaming.jl")
include("fixed.jl")
include("warmuphmc.jl")
include("reactive_nuts.jl")
