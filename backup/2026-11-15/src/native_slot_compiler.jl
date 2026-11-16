# Finite captured-MethodIR prototype, kept internal while its admission and
# preparation interfaces are integrated. No dependency on sampler examples.
module NativeSlotCompiler
import ..ReactiveKernelMethods
using LinearAlgebra
import Random
# The parent module holds the compiler and the ReactiveKernels internals it imports.
const RKM = ReactiveKernelMethods

include("native_slots.jl")
include("native_slots_factory.jl")
include("transpiled_program.jl")
end
