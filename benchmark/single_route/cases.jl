# The shipped HMC and NUTS transitions as resolved programs, and the two ways
# from a resolved program to native Julia that this directory compares:
# RKM's own emitter (`prepare_julia`) and the single route (`resolved_kernel`,
# then a ReactiveKernels generator). Synthetic targets and inputs only.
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

function hmc_case(d; n_steps=16, target=TARGET)
    a = hmc_draw(0, d)
    s = hamiltonian_monte_carlo(target; position=a.position, momentum=a.momentum, uniform=a.uniform,
        step_size=0.2, n_steps, inverse_mass=a.inverse_mass, control=a.control,
        cached=(a.logdensity, a.gradient))
    template = s.inputs
    issubset(keys(a), keys(template)) || error("HMC entry values are $(keys(template)), not $(keys(a))")
    entry(seed) = Tuple(merge(template, hmc_draw(seed, d)))
    Case("hmc", d, s.program, s.prototypes, s.outputs, public_names(s), entry), s
end
public_names(::SamplerTransition{Names}) where Names = Names

nuts_method(target; randomness=:injected_graph) = reactive_nuts_method(; value_and_gradient=target,
    rule=:dynamichmc, metric=:diagonal, randomness=nuts_randomness(randomness))

# Entry values of one NUTS transition with supplied variates.
function nuts_entry(seed, d, max_depth)
    rng = Xoshiro(seed)
    position, control = randn(rng, d), 0.5 .+ rand(rng, d)
    logdensity, gradient = gaussian(position, control)
    key = (randn(rng, d), rand(rng, Bool, max_depth), rand(rng, (1 << max_depth) - 1), rand(rng, max_depth))
    (; key, position, logdensity, gradient, step_size=0.25, inverse_mass=0.5 .+ rand(rng, d), control,
       max_depth, divergence_threshold=1000.0)
end

function nuts_case(d; max_depth=6, target=TARGET)
    method = nuts_method(target)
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
# `nonallocating` asks for ReactiveKernels' reused buffers.
function single_route(spec, exemplar::Tuple; nonallocating=false)
    kernel = nonallocating ? call_positional((a...) -> RK.prepare_nonallocating(spec, a...; want=:result), exemplar) :
        RK.prepare(spec; want=:result)
    let kernel = kernel
        args -> call_positional(kernel, args)
    end
end

ordered(result::NamedTuple) = Tuple(result)
ordered(result::Tuple) = result
ordered(result) = (result,)
