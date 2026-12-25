# The shipped native samplers on one synthetic target, built from public
# constructors only. `claims_samplers.jl` and `sampler_forms.jl` include this
# file. Small fixed inputs: no chain, fit or inference comparison.
using LinearAlgebra: I, qr
using Random: Xoshiro
using ReactiveKernelMethods
# The warm-up that adapts its centring names the backend that differentiates
# its frame's maps.
import DifferentiationInterface, Enzyme

# An anisotropic Gaussian; `control` is its diagonal precision. The in-place
# form is the oracle of a prepared method: it writes the gradient and returns
# the log density, and allocates nothing.
function gaussian!(gradient, position, control)
    value = zero(eltype(position))
    @inbounds for i in eachindex(position, control, gradient)
        gradient[i] = -control[i] * position[i]
        value -= control[i] * position[i]^2 / 2
    end
    value
end
function gaussian(position, control)
    gradient = similar(position)
    value = gaussian!(gradient, position, control)
    value, gradient
end
function gaussian_density(position, control)
    value = zero(eltype(position))
    @inbounds for i in eachindex(position, control)
        value -= control[i] * position[i]^2 / 2
    end
    value
end

# G(q) = I + q qᵀ and its derivative, written into the caller's arrays
# (`NativeBinding`'s `into!` for a tuple of results).
function geometry!(destinations, position, control)
    metric, jacobian = destinations
    d = length(position)
    @inbounds for j in 1:d, i in 1:d
        metric[i, j] = (i == j) + position[i] * position[j]
    end
    @inbounds for k in 1:d, j in 1:d, i in 1:d
        jacobian[i, j, k] = (i == k) * position[j] + (j == k) * position[i]
    end
    destinations
end
geometry(position, control) = (d = length(position);
    geometry!((zeros(eltype(position), d, d), zeros(eltype(position), d, d, d)), position, control))

start_point(d) = (rng = Xoshiro(20261222 + d); (; position=randn(rng, d), control=0.5 .+ rand(rng, d)))
function dense_inverse_mass(d)
    A = randn(Xoshiro(41 + d), d, d)
    M = A * A' ./ d + I
    (M + M') ./ 2
end

# Destinations of a compiled method's outputs: one array per array result.
destination(x::AbstractArray) = similar(x)
destination(x::Union{Tuple,NamedTuple}) = map(destination, x)
destination(_) = nothing

# --- The standard transitions, prepared with `prepare_julia(sampler)` --------
# `carried` names what one step passes to the next. `accept` and `reject` are
# variates that decide the step whatever the point.

function metropolis_case(d)
    (; position, control) = start_point(d)
    sampler = metropolis_hastings(gaussian_density; position, control, noise=zeros(d), uniform=0.5,
        scale=0.5, cached_logdensity=gaussian_density(position, control))
    (; sampler, oracle=nothing, carried=Val((:position, :logdensity)),
       accept=(; noise=zeros(d), uniform=0.5), reject=(; noise=fill(50.0, d), uniform=0.5))
end

function hmc_case(d; dense=false)
    (; position, control) = start_point(d)
    inverse_mass = dense ? dense_inverse_mass(d) : 0.5 .+ rand(Xoshiro(43 + d), d)
    sampler = hamiltonian_monte_carlo(gaussian; position, control, momentum=fill(0.1, d), uniform=0.5,
        step_size=0.1, n_steps=4, inverse_mass, cached=gaussian(position, control))
    (; sampler, oracle=gaussian!, carried=Val((:position, :logdensity, :gradient)),
       accept=(; momentum=fill(0.1, d), uniform=1e-300),
       # An unstable step: the energy error is huge or not finite.
       reject=(; momentum=fill(0.1, d), uniform=0.5, step_size=1e3))
end

function riemannian_case(d)
    (; position, control) = start_point(d)
    metric = BlackBoxKernel(:metric_and_jacobian; native=NativeBinding(geometry; into! = geometry!))
    sampler = riemannian_hmc(gaussian, metric; position, control, noise=fill(0.1, d), uniform=0.5,
        step_size=0.05, n_steps=2, cached=gaussian(position, control))
    (; sampler, oracle=gaussian!, carried=Val((:position, :logdensity, :gradient)),
       accept=(; noise=fill(0.1, d), uniform=1e-300),
       # One fixed-point iteration does not solve the implicit step.
       reject=(; noise=fill(0.1, d), uniform=0.5, max_iterations=1))
end

prepared_sampler(case) = isnothing(case.oracle) ? prepare_julia(case.sampler) :
    prepare_julia(case.sampler; oracle! = case.oracle)

# --- Resolved programs, prepared with `prepare_julia(program, prototypes)` ---
# The target is a Julia function, replaced in the prepared method by its
# in-place oracle.

native_target() = BlackBoxKernel(:eval; native=NativeBinding(gaussian))
replay_variates(rng, d, depth, n) =
    (randn(rng, d, n), rand(rng, Bool, depth, n), rand(rng, (1 << depth) - 1, n), rand(rng, depth, n))
# `k` orthonormal directions with variances away from 1.
function lowrank_metric(rng, d, k)
    k = min(k, d)
    (; metric_directions=Matrix(qr(randn(rng, d, k)).Q)[:, 1:k], metric_variances=exp.(rand(rng, k) .- 0.5))
end
metric_arguments(rng, d, metric) = metric === :lowrank ? lowrank_metric(rng, d, 2) : (;)

function program_case(method, inputs, outputs, prototypes; locals=())
    program = resolve_method(method; valid=inputs, outputs, locals)
    (; method, program, prototypes, inputs, outputs, gradient=:eval, oracle=gaussian!)
end

# One complete transition, its variates drawn from `key`.
function nuts_case(d; rule, dense=false, max_depth=3)
    (; position, control) = start_point(d)
    method = reactive_nuts_method(; value_and_gradient=native_target(), rule, metric=dense ? :dense : :diagonal)
    logdensity, gradient = gaussian(position, control)
    prototypes = reactive_nuts_prototypes(method; key=UInt64(97), position, control, step_size=0.25,
        inverse_mass=dense ? dense_inverse_mass(d) : ones(d), max_depth, logdensity, gradient)
    program_case(method, nuts_inputs(method), nuts_outputs(method), prototypes)
end

# `n` transitions with dual-averaged step sizes on supplied variates, which
# have a column for each transition, or `columns` of them. `drawn` columns are
# drawn and the first `columns` of them are given, so two cases that differ in
# `columns` alone have the same first columns, and the same of everything that
# is drawn after the variates.
function segment_case(d; rule, metric, keep_velocities=false, n=4, max_depth=3, columns=n, drawn=columns)
    (; position, control) = start_point(d)
    rng = Xoshiro(47 + d)
    method = nuts_segment_method(; value_and_gradient=native_target(), rule, metric, keep_velocities)
    logdensity, gradient = gaussian(position, control)
    step_size = 0.25
    variates = map(x -> x[:, 1:columns], replay_variates(rng, d, max_depth, drawn))
    prototypes = nuts_segment_prototypes(method; variates, position,
        control, step_size, inverse_mass=0.5 .+ rand(rng, d),
        adaptation=dual_averaging_state(step_size), n_transitions=n, max_depth,
        divergence_threshold=1000.0, logdensity, gradient, metric_arguments(rng, d, metric)...)
    program_case(method, nuts_segment_inputs(method), nuts_segment_outputs(method), prototypes)
end

# One leaf of a transition: the first call on a fresh tree.
function advance_case(d; rule, metric, max_depth=3)
    (; position, control) = start_point(d)
    rng = Xoshiro(53 + d)
    method = nuts_advance_method(; value_and_gradient=native_target(), rule, metric)
    logdensity, gradient = gaussian(position, control)
    prototypes = nuts_advance_prototypes(method; variates=replay_variates(rng, d, max_depth, 2), position,
        control, step_size=0.25, inverse_mass=0.5 .+ rand(rng, d), max_depth, logdensity, gradient,
        metric_arguments(rng, d, metric)...)
    program_case(method, nuts_advance_inputs(method), nuts_advance_outputs(method), prototypes)
end

# The initial step-size search.
function search_case(d; rule)
    (; position, control) = start_point(d)
    rng = Xoshiro(59 + d)
    method = nuts_step_size_search_method(; value_and_gradient=native_target(), rule)
    logdensity, gradient = gaussian(position, control)
    prototypes = nuts_step_size_search_prototypes(method; normals=randn(rng, d), position, control,
        inverse_mass=0.5 .+ rand(rng, d), logdensity, gradient)
    program_case(method, nuts_step_size_search_inputs(method), nuts_step_size_search_outputs(method),
        prototypes; locals=nuts_step_size_search_locals(method))
end

function prepared_program(case)
    workspace = prepare_julia(case.program, case.prototypes; gradient=case.gradient)
    arguments = map(n -> case.prototypes[n], case.inputs)
    destinations = map(n -> destination(case.prototypes[n]), case.outputs)
    workspace, destinations, arguments
end

# --- WarmupHMC's warm-up -----------------------------------------------------
# One round is the method's body; a chain carries every source between rounds.
# Small counts, so that a window is a few rounds.

function warmup_case(d)
    precision = 0.5 .+ rand(Xoshiro(61 + d), d)
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, _) -> gaussian(q, precision)))
    oracle = (gradient, q, _) -> gaussian!(gradient, q, precision)
    prototype = warmuphmc_prototype(Float64, d; n_draws=8, n_evaluations=48, recording_target=8,
        max_tree_depth=3, segment_evaluations=8, segment_length=8)
    method = warmuphmc_method(; value_and_gradient=target, prototype)
    position = randn(Xoshiro(67 + d), d)
    state = warmuphmc_state(method, prototype; key=UInt64(11), position, inverse_mass=ones(d))
    (; method, prototype, state, carried=warmuphmc_carried(method), start=q -> gaussian(q, precision), oracle,
       gradient=:value_and_gradient)
end

# The same warm-up adapting the centring of two correlated effects of one
# group, with scales 2 and 3 and coupling 0.5. Coordinates after the first two
# are standard normal. The gradient is written into the caller's vector, so
# every byte measured is the round's own.
function framed_target!(gradient, q, control)
    a, b = 2.0^control[1], 3.0^control[2]
    first_effect = q[1] / a
    second_effect = (q[2] - control[2] * 0.5 * first_effect) / b
    gradient .= .-q
    gradient[2] = -second_effect / b
    gradient[1] = (-first_effect - control[2] * 0.5 * gradient[2]) / a
    logdensity = -(first_effect^2 + second_effect^2) / 2 - control[1] * log(2.0) - control[2] * log(3.0)
    for i in 3:length(q)
        logdensity -= q[i]^2 / 2
    end
    logdensity
end
framed_target(q, control) = (gradient = similar(q); (framed_target!(gradient, q, control), gradient))
function two_cell_frame()
    stick = hypot(0.5, 3.0)
    scale(v) = (; constant=log(v), linear=NamedTuple[], unit=NamedTuple[], bounded=NamedTuple[],
        simplex=NamedTuple[])
    location = (; coefficient=0, terms=NamedTuple[], containers=Int[], walks=NamedTuple[])
    cell(i, conditioning) = (; cell=i, block=1, effect=i, family=:ranef, term=i, level_index=1, conditioning, location)
    centering_kernels((;
        blocks=[(; target=1.0, log_scales=[scale(2.0), scale(stick)],
            correlation=(; free=Int[], cpc=[0.5 / stick]), mixing=Int[])],
        cells=[cell(1, Int[]), cell(2, [1])]))
end
function framed_warmup_case(d)
    frame, control = two_cell_frame(), [0.3, 0.8]
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding(framed_target))
    prototype = warmuphmc_prototype(Float64, d; n_draws=8, n_evaluations=48, recording_target=8,
        max_tree_depth=3, segment_evaluations=8, segment_length=8, n_cells=2, control, centering=:adapt,
        indices=frame.indices)
    method = warmuphmc_method(; value_and_gradient=target, prototype, centering=frame,
        ad_backend=DifferentiationInterface.AutoEnzyme())
    state = warmuphmc_state(method, prototype; key=UInt64(11), position=randn(Xoshiro(67 + d), d), inverse_mass=ones(d))
    (; method, prototype, state, carried=warmuphmc_carried(method), start=q -> framed_target(q, control),
       oracle=framed_target!, gradient=:value_and_gradient)
end

# The round as a resolved program and a chain's first carried values.
function warmup_round(case)
    (; method, carried, state) = case
    scratch = Tuple(q.name for q in method.method.graph.quantities if isnothing(q.kernel) && q.name ∉ carried)
    program = resolve_method(method.method; valid=carried, outputs=carried, locals=scratch)
    logdensity, gradient = case.start(read!(state, :position))
    target = (; logdensity, gradient)
    values = map(n -> haskey(target, n) ? target[n] : read!(state, n), carried)
    prototypes = merge(method.prototypes, NamedTuple{carried}(values))
    (; program, prototypes, values)
end

# The round of a chain with a fixed dense metric, as a resolved program.
function dense_round(d)
    precision = 0.5 .+ rand(Xoshiro(61 + d), d)
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, _) -> gaussian(q, precision)))
    prototype = fixed_dense_prototype(Float64, d; segment_evaluations=5, n_draws=12, warmup=40, max_tree_depth=4)
    method = fixed_dense_method(; value_and_gradient=target, prototype)
    carried = warmuphmc_carried(method)
    scratch = Tuple(q.name for q in method.method.graph.quantities if isnothing(q.kernel) && q.name ∉ carried)
    resolve_method(method.method; valid=carried, outputs=carried, locals=scratch)
end
