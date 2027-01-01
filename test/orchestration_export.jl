# Standalone synthetic bundles for the public runner; no study model or data.
using ReactiveKernelMethods, ReactiveKernels, JSON
import ReactiveKernelsJAX
@kernel orchestration_gaussian(position, shift, scale) = begin
    logdensity = -sum((position .- shift).^2 ./ scale) / 2
end
function export_orchestration_fixtures(directory)
    for T in (Float32, Float64)
        target = joinpath(directory, "fixed_dense-$(T)")
        mkpath(target)
        value_and_gradient = BlackBoxKernel(:value_and_gradient;
            native=NativeBinding((q, c) -> (-sum(abs2, q)/2, -q)))
        prototype = fixed_dense_prototype(T, 3)
        method = fixed_dense_method(; value_and_gradient, prototype)
        write(joinpath(target, "method.py"), jax_source(method, warmuphmc_carried(method)))
        source = jax_source(orchestration_gaussian; have=(:position, :shift, :scale),
            functions=(log_density=:logdensity,), data=(:shift, :scale),
            types=(position=Vector{T}, shift=Vector{T}, scale=Vector{T}))
        write(joinpath(target, "model.py"), source)
        metadata = (; kind="fixed_dense", names=["x", "location", "log_scale"], start=[0.2,0.1,-0.3],
            state_spec=warmuphmc_state_spec(method, prototype), dtype=T === Float32 ? "float32" : "float64")
        open(joinpath(target, "export.json"), "w") do io
            JSON.print(io, metadata)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    export_orchestration_fixtures(length(ARGS) > 0 ? ARGS[1] : joinpath(@__DIR__, "generated", "orchestration"))
end
