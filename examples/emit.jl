using ReactiveKernelMethods, WarmupHMC
include("centering_definition.jl")
include("triangular_gaussian.jl")

method = example_method(native_adaptive_nuts(c -> TriangularGaussian(c[1])))
directory = joinpath(@__DIR__, "..", "generated")
mkpath(directory)
write(joinpath(directory, "adaptive_centering.py"), jax_source(method))
write(joinpath(directory, "centering_kernels.py"), jax_kernels(centering_primitives()))
println("Emitted centring method and primitive modules to ", abspath(directory))
