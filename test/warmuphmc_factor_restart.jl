# A restart of a chain that began with Pathfinder's factor. The restart refits the diagonal and switches the factor
# off, also where it changes the centring, whose old frame the factor belongs to. From then on the chain is one of
# `metric=:diagonal`.
module WarmupHMCFactorRestart

using Test, LinearAlgebra, ReactiveKernelMethods
import ReactiveKernelMethods as RKM
import DifferentiationInterface as DI
import Enzyme
include("warmuphmc_targets.jl")
include("warmuphmc_rounds.jl")

const SETTINGS = (; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
    segment_evaluations=24, segment_length=8)
# The test at a window's end compares the window with this diagonal, also while the factor is the metric.
const POOR = [1e4, 1.0, 1e-4]

bits(x::Number) = bitstring(x)
bits(x::AbstractArray) = (size(x), reinterpret(UInt8, vec(x)))
bits(x::Tuple) = map(bits, x)

# One step of the chain as compiled Julia, from what the chain carries to what it carries.
function compiled(method, body, names, first_values, gradient!)
    sources = Tuple(q.name for q in method.method.graph.quantities if q.kernel === nothing)
    program = resolve_method(RKM.MethodSpec(method.method.graph, body); valid=names, outputs=names,
        locals=Tuple(n for n in sources if n ∉ names))
    workspace = prepare_julia(program, merge(method.prototypes, NamedTuple{names}(first_values));
        gradient=:value_and_gradient)
    values -> deepcopy(Tuple(transition!(workspace, map(destination, values), gradient!; inputs=values)))
end

# The chain up to the end of its first restart. The interpreter runs it, and compiled Julia runs each step again
# from the same values.
function over_restart(factor, start, gradient!)
    method = factor.method
    state = warmuphmc_state(method, factor.prototype; key=UInt64(17), start=merge(start, (; inverse_mass=POOR)))
    names = warmuphmc_carried(method)
    round, between = map((method.method.body, method.between)) do body
        isnothing(body) ? nothing : compiled(method, body, names, values_of(state, method), gradient!)
    end
    differing = Symbol[]
    function step!(go!, again)
        before = values_of(state, method)
        go!()
        append!(differing, disagreeing(names, again(before), values_of(state, method)))
    end
    active = Bool[]
    for _ in 1:40
        push!(active, read!(state, :pf_active))
        step!(() -> run!(state, method.method), round)
        if !isnothing(between) && read!(state, :transport_pending)
            step!(() -> RKM._between!(state, method), between)
        end
        read!(state, :restarts) > 0 && break
    end
    @test read!(state, :restarts) == 1
    @test all(active)
    @test isempty(differing)
    state
end

function is_diagonal(state)
    m, w = read!(state, :inverse_mass), read!(state, :momentum)
    @test !read!(state, :pf_active)
    @test m != POOR && all(>(0), m)
    @test read!(state, :pf_metric) == m
    @test read!(state, :velocity) ≈ m .* w
    @test read!(state, :pushed_velocity) == read!(state, :velocity)
    @test read!(state, :pulled_gradient) == read!(state, :gradient)
    @test read!(state, :energy) ≈ dot(w, m .* w)/2 - read!(state, :logdensity)
end

# Give a chain of the diagonal method the same state, and run both on.
function goes_on_as_diagonal(state, factor, plain)
    graph = plain.method.method.graph
    names = Tuple(q.name for q in graph.quantities if q.kernel === nothing && haskey(state.graph.index, q.name))
    carried = warmuphmc_carried(plain.method)
    @test isempty(setdiff(carried, names, (:logdensity, :gradient)))
    held = NamedTuple{names}(map(n -> read!(state, n), names))
    other = RKM._whmc_start(plain.method, merge(RKM._whmc_workspace(plain.method), held))
    before = read!(state, :transitions)
    for _ in 1:4, (chain, method) in ((state, factor.method), (other, plain.method))
        run!(chain, method.method)
        RKM._between!(chain, method)
    end
    @test read!(state, :transitions) > before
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
    state = over_restart(factor, start, gaussian!)
    is_diagonal(state)
    # For a Gaussian the ratio of the two spreads is the variance, whichever leaves were picked.
    @test read!(state, :inverse_mass) ≈ scales .^ 2
    goes_on_as_diagonal(state, factor, plain)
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
    state = over_restart(factor, start, funnel!)
    @test read!(state, :centering_updates) == 1 && read!(state, :control) != [0.0]
    is_diagonal(state)
    goes_on_as_diagonal(state, factor, plain)
end

end
