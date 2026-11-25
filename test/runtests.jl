using Test
using ReactiveKernelMethods
using ReactiveKernels: @kernel

include("state.jl")
include("program.jl")
include("julia.jl")
include("resolved_program.jl")
include("resolved_entry.jl")
include("resolve_method.jl")
include("resolver_methods.jl")
include("centering.jl")
include("adaptive_centering.jl")
include("streaming.jl")
include("reader.jl")
include("fixed.jl")
include("resolved_jax.jl")
include("mapped_kernel.jl")
include("warmuphmc.jl")
include("warmuphmc_faithful.jl")
include("reactive_nuts.jl")
include("sampler_authoring.jl")
include("kernel_methods.jl")
include("factorizations.jl")
include("standard_mh_hmc.jl")
include("replica_exchange.jl")
include("standard_rmhmc.jl")
include("sampler_programs.jl")

if haskey(ENV, "RKM_GPU_TESTS")
    include("brm_svi_iteration.jl")
    include("brm_gpu_svi.jl")
    include("brm_gpu_fixed_hyper.jl")
end
