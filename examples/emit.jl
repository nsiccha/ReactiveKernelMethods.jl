using ReactiveKernelMethods
import ReactiveKernelsJAX

directory = joinpath(@__DIR__, "..", "generated")
mkpath(directory)
write(joinpath(directory, "centering_kernels.py"), jax_kernels(centering_primitives()))
println("Emitted the centring primitive module to ", abspath(directory))
