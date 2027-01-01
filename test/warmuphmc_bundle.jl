# Write a warmuphmc export for a Gaussian whose per-coordinate scales are each
# fit's data, for test/warmuphmc_lanes.py. Usage: julia warmuphmc_bundle.jl DIR
# The fit drivers map these bundles over chains, so their emitted modules are
# written with `runtime_checks = :checkify`, as `export_brm_method` writes them.
using ReactiveKernelMethods, JSON
import ReactiveKernelsJAX
# A warm-up that adapts its centring is built with the backend that
# differentiates its frame's maps, also where only its JAX is written.
import DifferentiationInterface as DI
import Enzyme
include(joinpath(@__DIR__, "warmuphmc_targets.jl"))

const GAUSSIAN_MODEL = """
import jax.numpy as jnp

def prepare_data(scales):
    return dict(scales=jnp.asarray(scales))

def dimension(prepared):
    return prepared["scales"].shape[0]

def log_density(position, scales):
    return -jnp.sum((position / scales) ** 2) / 2
"""

# With `starts` the bundle has its starts from Pathfinder too; without them it runs with `init="start"` alone.
function write_gaussian_bundle(directory; dimension=6, float_type::Type{T}=Float64, runtime_checks=:checkify,
        starts=false, settings...) where {T}
    mkpath(directory)
    target = BlackBoxKernel(:value_and_gradient;
        native=NativeBinding((q, control) -> throw(ArgumentError("this export runs in JAX only"))))
    prototype = warmuphmc_prototype(T, dimension; settings...)
    method = warmuphmc_method(; value_and_gradient=target, prototype)
    write(joinpath(directory, "method.py"), jax_source(method, warmuphmc_carried(method); runtime_checks))
    write(joinpath(directory, "model.py"), GAUSSIAN_MODEL)
    payload = Dict("kind" => "warmuphmc", "names" => ["x$i" for i in 1:dimension],
        "start" => zeros(dimension), "dtype" => T === Float32 ? "float32" : "float64", "indices" => Int[],
        "segment_length" => prototype.segment_length,
        "settings" => ReactiveKernelMethods._warmuphmc_settings(prototype),
        "state_spec" => warmuphmc_state_spec(method, prototype))
    starts && (payload["pathfinder"] = write_pathfinder_starts(directory, prototype; runtime_checks))
    open(io -> JSON.print(io, payload), joinpath(directory, "export.json"), "w")
    directory
end

# The one-cell funnel of test/warmuphmc_targets.jl with adaptive centring, for
# the lane runner's between-rounds transport: each fit's data are (y, sigma).
const ONE_CELL_MODEL = """
import jax.numpy as jnp

def prepare_data(y, sigma):
    return dict(y=jnp.asarray(y), sigma=jnp.asarray(sigma))

def dimension(prepared):
    return 3

def log_prior(position, **prepared):
    return -jnp.vdot(position, position) / 2

def log_jacobian(position, **prepared):
    return jnp.zeros((), position.dtype)

def log_likelihood(position, y, sigma):
    z, mu, log_tau = position[0], position[1], position[2]
    r = y - mu - jnp.exp(log_tau) * z
    return -r * r / (2 * sigma * sigma)

def log_density(position, y, sigma):
    return log_prior(position) + log_likelihood(position, y, sigma)
"""

function write_one_cell_bundle(directory; control=0.0, float_type::Type{T}=Float64, runtime_checks=:checkify,
        starts=false, settings...) where {T}
    mkpath(directory)
    k = one_cell_kernels(T)
    target = BlackBoxKernel(:value_and_gradient;
        native=NativeBinding((q, control) -> throw(ArgumentError("this export runs in JAX only"))))
    prototype = warmuphmc_prototype(T, 3; n_cells=1, control=T[control], centering=:adapt, indices=[1],
        settings...)
    method = warmuphmc_method(; value_and_gradient=target, prototype, centering=k, ad_backend=DI.AutoEnzyme())
    write(joinpath(directory, "method.py"), jax_source(method, warmuphmc_carried(method); runtime_checks))
    write(joinpath(directory, "model.py"), ONE_CELL_MODEL)
    write(joinpath(directory, "centering.py"), jax_kernels((; map=k.map, inverse=k.from_model); runtime_checks))
    payload = Dict("kind" => "warmuphmc", "names" => ["x", "mu", "log_tau"],
        "start" => zeros(3), "dtype" => T === Float32 ? "float32" : "float64", "indices" => [1],
        "segment_length" => prototype.segment_length,
        "settings" => ReactiveKernelMethods._warmuphmc_settings(prototype),
        "state_spec" => warmuphmc_state_spec(method, prototype))
    starts && (payload["pathfinder"] = write_pathfinder_starts(directory, prototype; runtime_checks))
    open(io -> JSON.print(io, payload), joinpath(directory, "export.json"), "w")
    directory
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) == 2 && ARGS[2] == "precision"
        for T in (Float32, Float64), halo in (:ring, :online)
            write_gaussian_bundle(joinpath(ARGS[1], "$T-$halo"); dimension=2, float_type=T,
                halo, max_tree_depth=3, n_evaluations=128, recording_target=64,
                segment_evaluations=32, segment_length=16, starts=T === Float32 && halo === :ring)
        end
    elseif length(ARGS) == 2 && ARGS[2] == "replica-centring"
        write_one_cell_bundle(ARGS[1]; n_draws=150, n_evaluations=250, recording_target=250,
            variance_cond_target=1.1, segment_evaluations=128, segment_length=32, max_tree_depth=7)
    elseif length(ARGS) > 1 && ARGS[2] == "centring"
        write_one_cell_bundle(ARGS[1]; n_draws=200, segment_evaluations=128, segment_length=64,
            max_tree_depth=8, starts=true)
    else
        write_gaussian_bundle(only(ARGS); n_draws=200, segment_evaluations=128, segment_length=64,
            max_tree_depth=8, starts=true)
    end
end
