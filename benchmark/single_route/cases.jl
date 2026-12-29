# The shipped samplers (Metropolis, HMC, Riemannian HMC, replica exchange and
# one NUTS transition) as resolved programs, and the two ways from a resolved
# program to native Julia that this directory compares: RKM's own emitter
# (`prepare_julia`) and the single route (`resolved_kernel`, then a
# ReactiveKernels generator). Synthetic targets and inputs only. Every callable
# a sampler takes is a kernel here, so each route can read it.
using ReactiveKernelMethods, LinearAlgebra, Random, Printf
using ReactiveKernelMethods: @kernel
import ReactiveKernels

const RKM = ReactiveKernelMethods
const ResolvedMethod = RKM.ResolvedMethod
const RK = ReactiveKernels

# A synthetic anisotropic Gaussian; `control` holds its diagonal precision.
@kernel gaussian_target(position, control) = begin
    logdensity = -dot(position, control .* position) / 2
    gradient = -(control .* position)
end
const TARGET = PureKernel(gaussian_target; have=(:position, :control), want=(:logdensity, :gradient))
gaussian(q, c) = (-dot(q, c .* q) / 2, -(c .* q))

# The same target, counting the evaluations of each of its two outputs. Native
# only: the count is a side effect, which no other backend has. A route may
# plan the two outputs apart, so each has its own counter.
const VALUE_CALLS = Ref(0)
const GRADIENT_CALLS = Ref(0)
count_value(x) = (VALUE_CALLS[] += 1; x)
count_gradient(x) = (GRADIENT_CALLS[] += 1; x)
@kernel counted_target(position, control) = begin
    logdensity = count_value(-dot(position, control .* position) / 2)
    gradient = count_gradient(-(control .* position))
end
const COUNTED = PureKernel(counted_target; have=(:position, :control), want=(:logdensity, :gradient))
target_kernel(counted) = counted ? COUNTED : TARGET

# The log density alone, for Metropolis.
@kernel gaussian_density(position, control) = begin
    logdensity = -dot(position, control .* position) / 2
end
@kernel counted_density(position, control) = begin
    logdensity = count_value(-dot(position, control .* position) / 2)
end
density_kernel(counted) = PureKernel(counted ? counted_density : gaussian_density;
    have=(:position, :control), want=:logdensity)

# A position-dependent metric for Riemannian HMC, G = diag(control) + q q',
# with its Jacobian dG[i, j, k] = (i == k) q[j] + (j == k) q[i].
@kernel rank_one_metric(position, control) = begin
    metric = diagm(control) .+ position * transpose(position)
    metric_jacobian = [(i == k) * position[j] + (j == k) * position[i]
        for i in eachindex(position), j in eachindex(position), k in eachindex(position)]
end
const METRIC = PureKernel(rank_one_metric; have=(:position, :control), want=(:metric, :metric_jacobian))

# Replica exchange: each chain samples in its own scaled frame, and the
# likelihood is evaluated in the frame of the model.
@kernel scaled_to_model(position, control) = begin
    model_position = position .* exp.(control)
    log_jacobian = sum(control)
end
@kernel scaled_from_model(model_position, control) = begin
    position = model_position .* exp.(.-control)
end
@kernel well_likelihood(model_position) = begin
    log_likelihood = -(dot(model_position, model_position) / length(model_position) - 4)^2
end
@kernel counted_likelihood(model_position) = begin
    log_likelihood = count_value(-(dot(model_position, model_position) / length(model_position) - 4)^2)
end
const TO_MODEL = PureKernel(scaled_to_model; have=(:position, :control), want=(:model_position, :log_jacobian))
const FROM_MODEL = PureKernel(scaled_from_model; have=(:model_position, :control), want=:position)
likelihood_kernel(counted) = PureKernel(counted ? counted_likelihood : well_likelihood;
    have=(:model_position,), want=:log_likelihood)

# One case: a resolved program, exemplars of every quantity, the program's
# output slots with their public names, and `entry(seed)`, fresh entry values
# in `program.inputs` order.
struct Case{P,E}
    name::String
    dimension::Int
    program::ResolvedMethod
    prototypes::P
    slots::Tuple
    names::Tuple
    entry::E
end

function hmc_draw(seed, d)
    rng = Xoshiro(seed)
    position, control = randn(rng, d), 0.5 .+ rand(rng, d)
    logdensity, gradient = gaussian(position, control)
    (; position, momentum=randn(rng, d), uniform=rand(rng), control, inverse_mass=0.5 .+ rand(rng, d),
       logdensity, gradient)
end

# A compiled transition as a case. `draw(seed)` gives fresh values for some of
# its entry inputs; the others keep the values it was built with.
function sampler_case(name, d, s::SamplerTransition, draw)
    template = s.inputs
    issubset(keys(draw(0)), keys(template)) || error("$name entry values are $(keys(template)), not $(keys(draw(0)))")
    entry(seed) = Tuple(merge(template, draw(seed)))
    Case(name, d, s.program, s.prototypes, s.outputs, public_names(s), entry), s
end

function hmc_case(d; n_steps=16, counted=false)
    a = hmc_draw(0, d)
    s = hamiltonian_monte_carlo(target_kernel(counted); position=a.position, momentum=a.momentum, uniform=a.uniform,
        step_size=0.2, n_steps, inverse_mass=a.inverse_mass, control=a.control,
        cached=(a.logdensity, a.gradient))
    sampler_case("hmc", d, s, seed -> hmc_draw(seed, d))
end

function metropolis_draw(seed, d)
    rng = Xoshiro(seed)
    position, control = randn(rng, d), 0.5 .+ rand(rng, d)
    (; position, noise=randn(rng, d), uniform=rand(rng), control, logdensity=first(gaussian(position, control)))
end

function metropolis_case(d; counted=false)
    a = metropolis_draw(0, d)
    s = metropolis_hastings(density_kernel(counted); position=a.position, noise=a.noise, uniform=a.uniform,
        scale=0.5 / sqrt(d), control=a.control, cached_logdensity=a.logdensity)
    sampler_case("metropolis", d, s, seed -> metropolis_draw(seed, d))
end

# Every fifth input takes a step so long that the implicit solves do not
# converge, so the comparison also sees the path that rejects without a proposal.
function riemannian_draw(seed, d)
    rng = Xoshiro(seed)
    position, control = randn(rng, d) ./ 2, 0.5 .+ rand(rng, d)
    logdensity, gradient = gaussian(position, control)
    (; position, noise=randn(rng, d), uniform=rand(rng), control, logdensity, gradient,
       step_size=seed % 5 == 4 ? 2.0 : 0.05)
end

function riemannian_case(d; n_steps=3, counted=false)
    a = riemannian_draw(0, d)
    s = riemannian_hmc(target_kernel(counted), METRIC; position=a.position, noise=a.noise, uniform=a.uniform,
        step_size=0.05, n_steps, control=a.control, cached=(a.logdensity, a.gradient))
    sampler_case("riemannian", d, s, seed -> riemannian_draw(seed, d))
end

function replica_draw(seed, d)
    rng = Xoshiro(seed)
    (; left=2 .* randn(rng, d), right=2 .* randn(rng, d), left_control=randn(rng, d) ./ 4,
       right_control=randn(rng, d) ./ 4, uniform=rand(rng))
end

function replica_case(d; counted=false)
    a = replica_draw(0, d)
    s = replica_exchange_pair(likelihood_kernel(counted), TO_MODEL, FROM_MODEL; a..., beta_left=0.25, beta_right=1.0)
    sampler_case("replica", d, s, seed -> replica_draw(seed, d))
end
public_names(::SamplerTransition{Names}) where Names = Names

nuts_method(target; randomness=:injected_graph) = reactive_nuts_method(; value_and_gradient=target,
    rule=:dynamichmc, metric=:diagonal, randomness=nuts_randomness(randomness))

# RKM's JAX emitter reads a child kernel's input types from the kernel, and it
# takes supplied variates through the replay bindings (`:injected`), not through
# the kernels of `:injected_graph`. The same transition for that emitter:
const TYPED_TARGET = PureKernel(gaussian_target; have=(:position, :control), want=(:logdensity, :gradient),
    types=(position=Vector{Float64}, control=Vector{Float64}))
rkm_jax_nuts() = jax_nuts_source(nuts_method(TYPED_TARGET; randomness=:injected))

# Entry values of one NUTS transition with supplied variates.
function nuts_entry(seed, d, max_depth)
    rng = Xoshiro(seed)
    position, control = randn(rng, d), 0.5 .+ rand(rng, d)
    logdensity, gradient = gaussian(position, control)
    key = (randn(rng, d), rand(rng, Bool, max_depth), rand(rng, (1 << max_depth) - 1), rand(rng, max_depth))
    (; key, position, logdensity, gradient, step_size=0.25, inverse_mass=0.5 .+ rand(rng, d), control,
       max_depth, divergence_threshold=1000.0)
end

function nuts_case(d; max_depth=6, counted=false)
    method = nuts_method(target_kernel(counted))
    inputs, outputs = nuts_inputs(method), nuts_outputs(method)
    program = resolve_method(method; valid=inputs, outputs)
    values(seed) = reactive_nuts_prototypes(method; nuts_entry(seed, d, max_depth)...)
    entry(seed) = (v = values(seed); map(n -> v[n], inputs))
    Case("nuts", d, program, values(0), outputs, outputs, entry), method
end

# A call with every argument written out. A prepared kernel takes its inputs
# as separate arguments, and Julia does not infer a splat of more than 32.
@generated call_positional(f, args::Tuple) = :(f($((:(args[$i]) for i in 1:fieldcount(args))...)))

# --- the two routes, each as `args -> outputs in program order` -------------

# RKM's emitter: the prepared driver, writing array results to its destinations.
function rkm_route(case::Case)
    ws = prepare_julia(case.program, case.prototypes)
    destinations = map(n -> case.prototypes[n] isa AbstractArray ? similar(case.prototypes[n]) : nothing, case.slots)
    let ws = ws, destinations = destinations
        args -> transition!(ws, destinations, nothing; inputs=args)
    end
end

single_kernel(case::Case) = resolved_kernel(case.program, case.prototypes; outputs=case.slots, output_names=case.names)

# The single route: one ReactiveKernels kernel, prepared by ReactiveKernels.
function single_route(spec)
    kernel = RK.prepare(spec; want=:result)
    let kernel = kernel
        args -> call_positional(kernel, args)
    end
end

# The single route without allocation: the method's structured form in storage
# that it keeps. It is prepared from the form and not from the kernel, because
# `prepare_nonallocating` of a method's kernel reuses nothing.
function storage_route(case::Case)
    form = resolved_procedure(case.program, case.prototypes; outputs=case.slots, output_names=case.names).procedure
    kernel = RK.prepare_nonallocating(RK.Procedures.update_in_place(form))
    let kernel = kernel
        args -> call_positional(kernel, args)
    end
end

ordered(result::NamedTuple) = Tuple(result)
ordered(result::Tuple) = result
ordered(result) = (result,)
