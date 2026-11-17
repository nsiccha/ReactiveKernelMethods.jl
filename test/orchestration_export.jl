# Standalone synthetic bundles for the public runner; no study model or data.
using ReactiveKernelMethods, ReactiveKernels, JSON
include("../examples/centering_definition.jl")
include("quorum_fixture.jl")

@kernel orchestration_gaussian(position, shift, scale) = begin
    logdensity = -sum((position .- shift).^2 ./ scale) / 2
end
@kernel orchestration_map(position, control) = begin
    model_position = example_to_model(position, control)
    log_jacobian = example_log_jacobian(position, control)
    return model_position, log_jacobian
end

function export_orchestration_fixtures(directory)
    for T in (Float32, Float64), kind in (:fixed_dense, :centering)
        target = joinpath(directory, "$(kind)-$(T)")
        mkpath(target)
        b = fixture_bindings()
        method = kind === :fixed_dense ? fixed_shared_method(sampler_init=b.init,
            sampler_step=b.step, sampler_tuning=b.tuning, float_type=T) :
            example_method(b; float_type=T, streaming=true)
        write(joinpath(target, "method.py"), jax_source(method))
        source = jax_source(orchestration_gaussian; have=(:position, :shift, :scale),
            functions=(log_density=:logdensity,), data=(:shift, :scale),
            types=(position=Vector{T}, shift=Vector{T}, scale=Vector{T}))
        write(joinpath(target, "model.py"), source)
        if kind === :centering
            map = PureKernel(orchestration_map; have=(:position, :control),
                want=(:model_position, :log_jacobian), types=(position=Vector{T}, control=Vector{T}))
            write(joinpath(target, "centering.py"), jax_kernels((; map)))
        end
        metadata = Dict("names"=>["x", "location", "log_scale"], "start"=>[0.2,0.1,-0.3],
            "indices"=>[1], "dtype"=>T === Float32 ? "float32" : "float64")
        open(joinpath(target, "export.json"), "w") do io
            JSON.print(io, metadata)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    export_orchestration_fixtures(length(ARGS) > 0 ? ARGS[1] : joinpath(@__DIR__, "generated", "orchestration"))
end
