# A restart of a chain that began with Pathfinder's factor. The restart refits the diagonal and switches the factor
# off, also where it changes the centring, whose old frame the factor belongs to. From then on the chain is one of
# `metric=:diagonal`, also over its next restart.
module WarmupHMCFactorRestart

using Test, LinearAlgebra, ReactiveKernelMethods
using ReactiveKernels: @kernel
import ReactiveKernelMethods as RKM
import DifferentiationInterface as DI
import Enzyme
include("warmuphmc_targets.jl")
include("warmuphmc_rounds.jl")

const SETTINGS = (; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
    segment_evaluations=24, segment_length=8)
# The test at a window's end compares the window with this diagonal, also while the factor is the metric.
poor(d) = [1e4; ones(d - 2); 1e-4]

bits(x::Number) = bitstring(x)
bits(x::AbstractArray) = (size(x), reinterpret(UInt8, vec(x)))
bits(x::Tuple) = map(bits, x)

# One step of the chain as compiled Julia, from what the chain carries to what it carries. A target that the method has
# inside needs no `gradient!`.
function compiled(method, body, names, first_values, gradient!)
    sources = Tuple(q.name for q in method.method.graph.quantities if q.kernel === nothing)
    program = resolve_method(RKM.MethodSpec(method.method.graph, body); valid=names, outputs=names,
        locals=Tuple(n for n in sources if n ∉ names))
    prototypes = merge(method.prototypes, NamedTuple{names}(first_values))
    workspace = isnothing(gradient!) ? prepare_julia(program, prototypes) :
        prepare_julia(program, prototypes; gradient=:value_and_gradient)
    values -> deepcopy(Tuple(transition!(workspace, map(destination, values), gradient!; inputs=values)))
end

# One round of the chain and the step between rounds that it waits for, by the interpreter. Compiled Julia runs each
# again from the same values, and `steps.differing` collects what is not the same.
function advance!(state, method, steps)
    function step!(go!, again)
        before = values_of(state, method)
        go!()
        append!(steps.differing, disagreeing(steps.names, again(before), values_of(state, method)))
    end
    step!(() -> run!(state, method.method), steps.round)
    if !isnothing(steps.between) && read!(state, :transport_pending)
        step!(() -> RKM._between!(state, method), steps.between)
    end
end

# The chain up to the end of its first restart, and its compiled steps.
function over_restart(factor, start, gradient!)
    method = factor.method
    inverse_mass = poor(length(start.position))
    state = warmuphmc_state(method, factor.prototype; key=UInt64(17), start=merge(start, (; inverse_mass)))
    names = warmuphmc_carried(method)
    round, between = map((method.method.body, method.between)) do body
        isnothing(body) ? nothing : compiled(method, body, names, values_of(state, method), gradient!)
    end
    steps = (; names, round, between, differing=Symbol[])
    active = Bool[]
    for _ in 1:40
        push!(active, read!(state, :pf_active))
        advance!(state, method, steps)
        read!(state, :restarts) > 0 && break
    end
    @test read!(state, :restarts) == 1
    @test all(active)
    @test isempty(steps.differing)
    state, steps
end

function is_diagonal(state)
    m, w = read!(state, :inverse_mass), read!(state, :momentum)
    @test !read!(state, :pf_active)
    @test m != poor(length(m)) && all(>(0), m)
    @test read!(state, :pf_metric) == m
    @test read!(state, :velocity) ≈ m .* w
    @test read!(state, :pushed_velocity) == read!(state, :velocity)
    @test read!(state, :pulled_gradient) == read!(state, :gradient)
    @test read!(state, :energy) ≈ dot(w, m .* w)/2 - read!(state, :logdensity)
end

# Give a chain of the diagonal method the same state, and run both on: four rounds, or up to the end of a later restart.
function goes_on_as_diagonal(state, steps, factor, plain; restarts=nothing)
    graph = plain.method.method.graph
    names = Tuple(q.name for q in graph.quantities if q.kernel === nothing && haskey(state.graph.index, q.name))
    carried = warmuphmc_carried(plain.method)
    @test isempty(setdiff(carried, names, (:logdensity, :gradient)))
    held = NamedTuple{names}(map(n -> read!(state, n), names))
    other = RKM._whmc_start(plain.method, merge(RKM._whmc_workspace(plain.method), held))
    before = read!(state, :transitions)
    for _ in 1:(isnothing(restarts) ? 4 : 40)
        advance!(state, factor.method, steps)
        run!(other, plain.method.method)
        RKM._between!(other, plain.method)
        read!(state, :restarts) == restarts && break
    end
    @test read!(state, :transitions) > before
    @test isnothing(restarts) || read!(state, :restarts) == restarts
    @test isempty(steps.differing)
    @test isempty(filter(n -> bits(read!(state, n)) != bits(read!(other, n)), collect(carried)))
end

@testset "after a restart the refitted diagonal is the metric" begin
    scales = [0.75, 1.25, 2.0]
    target = gaussian_target(ScaledGaussian(scales))
    build(metric) = (prototype = warmuphmc_prototype(Float64, 3; SETTINGS..., metric);
        (; prototype, method=warmuphmc_method(; prototype, value_and_gradient=target)))
    factor, plain = build(:pathfinder), build(:diagonal)
    start = run!(pathfinder_start_method(; metric=:pathfinder, value_and_gradient=target, position=zeros(3),
        control=Float64[], rng=random_stream(13)))
    @test start.usable && start.pf_active
    gaussian!(g, q, control) = (g .= .-q ./ scales .^ 2; -sum(abs2, q ./ scales) / 2)
    state, steps = over_restart(factor, start, gaussian!)
    is_diagonal(state)
    # For a Gaussian the ratio of the two spreads is the variance, whichever leaves were picked.
    @test read!(state, :inverse_mass) ≈ scales .^ 2
    goes_on_as_diagonal(state, steps, factor, plain)
end

@testset "a second restart refits the diagonal and leaves the factor off" begin
    scales = [0.75, 1.25, 2.0]
    model = ScaledLogistic(scales)
    target = logistic_target(model)
    # At this target every window that ends by its budget restarts the chain.
    settings = (; SETTINGS..., n_draws=200, variance_cond_target=1.0)
    build(metric) = (prototype = warmuphmc_prototype(Float64, 3; settings..., metric);
        (; prototype, method=warmuphmc_method(; prototype, value_and_gradient=target)))
    factor, plain = build(:pathfinder), build(:diagonal)
    start = run!(pathfinder_start_method(; metric=:pathfinder, value_and_gradient=target, position=zeros(3),
        control=Float64[], rng=random_stream(13)))
    @test start.usable && start.pf_active
    function logistic!(g, q, control)
        value, gradient = _logistic_value_and_gradient(scales, q)
        g .= gradient
        value
    end
    state, steps = over_restart(factor, start, logistic!)
    is_diagonal(state)
    first_diagonal = read!(state, :inverse_mass)
    goes_on_as_diagonal(state, steps, factor, plain; restarts=2)
    is_diagonal(state)
    # The spreads of a logistic depend on the leaves, so the second window gives another diagonal.
    @test read!(state, :inverse_mass) != first_diagonal
end

@testset "a restart that changes the centring switches the factor off too" begin
    model = OneCellFunnel(1.5, 0.05)
    target = one_cell_target(model)
    build(metric) = (prototype = warmuphmc_prototype(Float64, 3; SETTINGS..., metric, n_cells=1, control=[0.0],
            centering=:adapt, indices=[1]);
        (; prototype, method=warmuphmc_method(; prototype, value_and_gradient=target, centering=one_cell_kernels(),
            ad_backend=DI.AutoEnzyme())))
    factor, plain = build(:pathfinder), build(:diagonal)
    start = run!(pathfinder_start_method(; metric=:pathfinder, value_and_gradient=target, position=zeros(3),
        control=[0.0], rng=random_stream(13)))
    @test start.usable && start.pf_active
    function funnel!(g, q, control)
        value, gradient = _one_cell_sampler(model, q, control[1])
        g .= gradient
        value
    end
    state, steps = over_restart(factor, start, funnel!)
    @test read!(state, :centering_updates) == 1 && read!(state, :control) != [0.0]
    is_diagonal(state)
    goes_on_as_diagonal(state, steps, factor, plain)
end

# Three states of a stationary walk, observed with noise 0.05. The model's point holds their innovations, the log of
# the walk's standard deviation and its persistence on the logit scale.
@kernel walk_density(position) = begin
    spread = exp(position[4])
    persistence = 1 / (1 + exp(-position[5]))
    width = spread * sqrt(1 - persistence^2)
    first_state = spread * position[1]
    second_state = persistence * first_state + width * position[2]
    third_state = persistence * second_state + width * position[3]
    misfit = (first_state - 1.5)^2 + (second_state - 1.2)^2 + (third_state - 0.9)^2
    log_posterior = -(sum(abs2, position) + misfit / 0.05^2) / 2
    return log_posterior
end

@testset "a restart that adapts a chain of states switches the factor off too" begin
    chains = [(; path=1, group=1, step=t, effect=t, c=0.0) for t in 1:3]
    paths = [(; groups=1, steps=3, effects=[1, 2, 3], sigma=(; coordinate=4, lower=0.0, upper=Inf),
        rho=(; coordinate=5, lower=0.0, upper=1.0))]
    locations = [(; weights=zeros(1, 0), common_weights=zeros(1, 0), coordinates=Int[], scales=Int[],
        common_blocks=Int[], common_terms=Int[])]
    k = centering_kernels((; blocks=NamedTuple[], cells=NamedTuple[], chains,
        fixed=(; paths, locations, commons=NamedTuple[])))
    @test k.level.effect == k.indices == [1, 2, 3]
    ad_backend = DI.AutoEnzyme()
    target = RKM._density_target(walk_density, k.map, ad_backend, Float64, (; data=nothing))
    build(metric) = (prototype = warmuphmc_prototype(Float64, 5; SETTINGS..., metric, n_cells=3, n_states=3,
            centering=:adapt, indices=k.indices, control=k.initial_control);
        (; prototype, method=warmuphmc_method(; prototype, value_and_gradient=target, centering=k, ad_backend)))
    factor, plain = build(:pathfinder), build(:diagonal)
    control = factor.prototype.control
    @test control == [0, 0, 0, 1, 1, 1]
    start = run!(pathfinder_start_method(; metric=:pathfinder, value_and_gradient=target, position=zeros(5), control,
        rng=random_stream(13)))
    @test start.usable && start.pf_active
    state, steps = over_restart(factor, start, nothing)
    @test read!(state, :centering_updates) == 1 && read!(state, :control) != control
    is_diagonal(state)
    goes_on_as_diagonal(state, steps, factor, plain)
end

end
