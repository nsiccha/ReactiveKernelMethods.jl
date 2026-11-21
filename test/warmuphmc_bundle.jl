# Write a warmuphmc export for a Gaussian whose per-coordinate scales are each
# fit's data, for test/warmuphmc_lanes.py. Usage: julia warmuphmc_bundle.jl DIR
using ReactiveKernelMethods, JSON

const GAUSSIAN_MODEL = """
import jax.numpy as jnp

def prepare_data(scales):
    return dict(scales=jnp.asarray(scales))

def dimension(prepared):
    return prepared["scales"].shape[0]

def log_density(position, scales):
    return -jnp.sum((position / scales) ** 2) / 2
"""

function write_gaussian_bundle(directory; dimension=6, float_type::Type{T}=Float64, settings...) where {T}
    mkpath(directory)
    target = BlackBoxKernel(:value_and_gradient;
        native=NativeBinding((q, control) -> throw(ArgumentError("this export runs in JAX only"))))
    prototype = warmuphmc_prototype(T, dimension; settings...)
    method = warmuphmc_method(; value_and_gradient=target, prototype)
    write(joinpath(directory, "method.py"), jax_source(method, warmuphmc_carried(method)))
    write(joinpath(directory, "model.py"), GAUSSIAN_MODEL)
    payload = Dict("kind" => "warmuphmc", "names" => ["x$i" for i in 1:dimension],
        "start" => zeros(dimension), "dtype" => T === Float32 ? "float32" : "float64", "indices" => Int[],
        "segment_length" => prototype.segment_length,
        "settings" => merge(Dict{String,Any}(String(k) => getproperty(prototype, k) for k in (:n_draws,
            :segment_evaluations, :segment_length, :recording_target, :stepsize_adaptation_limit,
            :max_depth, :window_budget)), Dict("halo" => String(warmuphmc_halo(prototype)))),
        "state_spec" => warmuphmc_state_spec(method, prototype))
    open(io -> JSON.print(io, payload), joinpath(directory, "export.json"), "w")
    directory
end

if abspath(PROGRAM_FILE) == @__FILE__
    write_gaussian_bundle(only(ARGS); n_draws=200, segment_evaluations=128, segment_length=64,
        max_tree_depth=8)
end
