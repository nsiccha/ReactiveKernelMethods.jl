# The centring transport. When a chain changes its centring controls, a
# retained halo row's gradient in the new frame is its stored gradient taken
# through the derivative of the frame's two maps (`_centering_transport`,
# `src/centering.jl`), and the target is evaluated once, for the chain's
# current point. WarmupHMC does the same in `_jointly_transport_halo!`
# (`src/Reparametrizations.jl`).
#
# The whole warm-up with this transport is compared with WarmupHMC's own
# window code in `test/warmuphmc_rules.jl` ("centring selection and transport
# match WarmupHMC's own code"). This file checks the rule by itself, how often
# a change of centring evaluates the target, and that the emitted JAX
# differentiates the maps.
module WarmupHMCTransport
using Test, Random, LinearAlgebra
using ReactiveKernelMethods
import ReactiveKernelsJAX
import ReactiveKernelMethods as RKM
import WarmupHMC as WH
import LogDensityProblems as LDP
import DifferentiationInterface as DI
import Enzyme
import JSON

include(joinpath(@__DIR__, "warmuphmc_targets.jl"))
include(joinpath(@__DIR__, "warmuphmc_rounds.jl"))
include(joinpath(@__DIR__, "warmuphmc_in_jax.jl"))
# `two_cell_frame`, a frame of `centering_kernels`.
module Fixtures
include(joinpath(@__DIR__, "claims_fixtures.jl"))
end

# The rule for a frame, as the warm-up binds it.
transport_kernel(k, ::Type{T}) where {T} = RKM._typed_kernel(
    RKM._centering_transport(k.map, k.from_model, DI.AutoEnzyme()), :moved_gradient;
    position=Vector{T}, old_gradient=Vector{T}, old_control=Vector{T}, new_control=Vector{T})

# WarmupHMC's frame of the one-cell funnel at the control `c`.
one_cell_frame(c) = WH.IndexedReparametrization([
    1 => WH.Reparametrization(WH.PartiallyCentered(0.0), WH.PartiallyCentered(c), x -> x[2], x -> x[3])])

# Rows of the old frame with the old frame's own gradients go into the new
# frame: the moved positions and gradients are WarmupHMC's, and each moved
# gradient is the target's own gradient at the moved position.
@testset "a moved gradient is WarmupHMC's, and the new frame's own" begin
    m = OneCellFunnel(1.5, 0.5)
    k = one_cell_kernels()
    transport = transport_kernel(k, Float64)
    rng = Xoshiro(1)
    rows = 5
    for (c0, c1) in ((0.4, 0.7), (1.0, 0.0), (0.0, 0.3))
        old_q = randn(rng, 3, rows)
        old_g = reduce(hcat, [_one_cell_sampler(m, old_q[:, j], c0)[2] for j in 1:rows])
        q, g = similar(old_q), similar(old_g)
        WH._jointly_transport_halo!(WH.ReparametrizedProblem(one_cell_frame(c1), m, DI.AutoEnzyme()),
            one_cell_frame(c0), old_q, old_g, q, g)
        for j in 1:rows
            model, _ = RKM.invoke_kernel(k.map, old_q[:, j], [c0])
            moved = RKM.invoke_kernel(k.from_model, model, [c1])
            ours = RKM.invoke_kernel(transport, moved, old_g[:, j], [c0], [c1])
            @test moved ≈ q[:, j] rtol=1e-12
            @test ours ≈ g[:, j] rtol=1e-10
            @test ours ≈ _one_cell_sampler(m, moved, c1)[2] rtol=1e-10
        end
    end
end

# In single precision the rule runs on Float32 values and returns them. The
# reference is the target's gradient in double precision at the same point.
@testset "the moved gradient in single precision" begin
    m = OneCellFunnel(1.5, 0.5)
    k = one_cell_kernels(Float32)
    transport = transport_kernel(k, Float32)
    rng = Xoshiro(2)
    for (c0, c1) in ((0.4f0, 0.7f0), (1.0f0, 0.0f0), (0.0f0, 0.3f0)), _ in 1:3
        old = randn(rng, Float32, 3)
        old_g = Float32.(_one_cell_sampler(m, Float64.(old), Float64(c0))[2])
        model, _ = RKM.invoke_kernel(k.map, old, [c0])
        moved = RKM.invoke_kernel(k.from_model, model, [c1])
        ours = RKM.invoke_kernel(transport, moved, old_g, [c0], [c1])
        @test ours isa Vector{Float32}
        @test ours ≈ _one_cell_sampler(m, Float64.(moved), Float64(c1))[2] rtol=1e-4
    end
end

# A frame of `centering_kernels` with two cells of one block, the second
# conditioned on the first, so the derivative crosses the block's coupling.
# The reference uses no automatic differentiation: a fixed density of the model
# coordinates seen from a frame, differentiated by central differences.
function frame_gradient(k, x, control; h=1e-5)
    density(x) = begin
        model, log_jacobian = RKM.invoke_kernel(k.map, x, control)
        log_jacobian - sum(abs2, model) / 2 + 0.3 * model[1] * model[2] - 0.1 * model[2] * model[3]
    end
    map(eachindex(x)) do i
        step = zero(x)
        step[i] = h
        (density(x .+ step) - density(x .- step)) / 2h
    end
end
@testset "a moved gradient through a block of two coupled cells" begin
    k = Fixtures.two_cell_frame()
    transport = transport_kernel(k, Float64)
    rng = Xoshiro(3)
    for (c0, c1) in (([0.3, 0.8], [0.6, 0.2]), ([1.0, 1.0], [0.0, 0.0]), ([0.0, 0.5], [0.9, 0.5])), _ in 1:3
        old = randn(rng, 4)
        model, _ = RKM.invoke_kernel(k.map, old, c0)
        moved = RKM.invoke_kernel(k.from_model, model, c1)
        @test RKM.invoke_kernel(k.map, moved, c1)[1] ≈ model rtol=1e-12
        ours = RKM.invoke_kernel(transport, moved, frame_gradient(k, old, c0), c0, c1)
        @test ours ≈ frame_gradient(k, moved, c1) rtol=1e-6
    end
end

@testset "a prototype that adapts its centring names the derivative backend" begin
    proto = warmuphmc_prototype(Float64, 3; n_cells=1, control=[0.0], centering=:adapt, indices=[1])
    build(; given...) = warmuphmc_method(; value_and_gradient=one_cell_target(OneCellFunnel(1.5, 0.05)),
        prototype=proto, centering=one_cell_kernels(), given...)
    words = try
        build()
    catch error
        sprint(showerror, error)
    end
    # The refusal says what to write, so its words are run as they stand, in a module that has nothing else.
    advice = match(r"as in `ad_backend=([^`]+)` after `(using [^`]+)`", words)
    @test !isnothing(advice)
    backend = include_string(Module(:FollowsTheRefusal), "$(advice[2])\n$(advice[1])")
    @test build(; ad_backend=backend) isa QuorumMethod
    # The module in place of a backend is refused by this package, with what was given.
    @test_throws "`ad_backend` is a DifferentiationInterface backend, as in `ad_backend=AutoEnzyme()` after " *
        "`using DifferentiationInterface, Enzyme`; this call gives `Enzyme`, a `Module`" build(; ad_backend=Enzyme)
end

# The first case of "centring selection and transport match WarmupHMC's own
# code" in `test/warmuphmc_rules.jl`, up to its first change of centring, with
# a target that counts its evaluations. Between rounds the target is evaluated
# only where a change is decided, and then once, however many rows the halo
# holds. Before, a change evaluated it once for every row as well.
@testset "a change of centring evaluates the target once" begin
    m = OneCellFunnel(1.5, 0.05)
    calls = Ref(0)
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, control) -> begin
        calls[] += 1
        _one_cell_sampler(m, q, control[1])
    end))
    proto = warmuphmc_prototype(Float64, 3; n_cells=1, control=[0.0], centering=:adapt, indices=[1],
        n_draws=300, segment_evaluations=1, record_leaves=true)
    method = warmuphmc_method(; value_and_gradient=target, prototype=proto, centering=one_cell_kernels(),
        ad_backend=DI.AutoEnzyme())
    state = warmuphmc_state(method, proto; key=UInt64(1), position=0.5 .* randn(Xoshiro(1), 3),
        inverse_mass=ones(3))
    decisions(state) = read!(state, :centering_updates) + read!(state, :centering_rejections)
    changes = @NamedTuple{rows::Int, evaluations::Int}[]
    elsewhere = 0
    for _ in 1:400_000
        read!(state, :phase) <= 3 && isempty(changes) || break
        RKM._run!(state, method.method.body)
        decided, rows, before = decisions(state), read!(state, :halo_size), calls[]
        RKM._between!(state, method)
        if decisions(state) > decided
            push!(changes, (; rows, evaluations=calls[] - before))
        else
            elsewhere += calls[] - before
        end
    end
    @test length(changes) == 1
    @test read!(state, :centering_updates) == 1
    @test read!(state, :control) != [0.0]
    @test elsewhere == 0
    @test only(changes).evaluations == 1
    @test only(changes).rows > 1
    isempty(changes) || @info "the first change of centring" rows=first(changes).rows evaluations=first(changes).evaluations
end

# The step asks the target at the moved point, to check it. An accepted change carries what it was told there into
# the next round, and a rejected one keeps the log density and the gradient that the chain had. So either makes one
# call, whoever runs the step: the interpreter, a compiled step that returns every value a chain carries, and the
# emitted `between`. This target fills one array at every call, and what a chain carries is no part of it.
@testset "a change of centring calls the target once, whoever runs the step" begin
    m = OneCellFunnel(1.5, 0.05)
    calls, buffer = Ref(0), zeros(3)
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, control) -> begin
        calls[] += 1
        value, gradient = _one_cell_sampler(m, q, control[1])
        copyto!(buffer, gradient)
        value, buffer
    end))
    counted(f) = (before = calls[]; result = f(); (result, calls[] - before))
    proto = warmuphmc_prototype(Float64, 3; n_cells=1, control=[0.0], centering=:adapt, indices=[1],
        n_draws=300, segment_evaluations=1)
    method = warmuphmc_method(; value_and_gradient=target, prototype=proto, centering=one_cell_kernels(),
        ad_backend=DI.AutoEnzyme())
    names = warmuphmc_carried(method)
    chain() = warmuphmc_state(method, proto; key=UInt64(1), position=0.5 .* randn(Xoshiro(1), 3),
        inverse_mass=ones(3))
    state = chain()
    for _ in 1:400_000
        RKM._run!(state, method.method.body)
        (read!(state, :transport_pending) || read!(state, :phase) > 3) && break
    end
    @test read!(state, :transport_pending) && read!(state, :halo_size) > 1
    # The same chain, once with a tolerance of the round trip that no point meets.
    at(name) = findfirst(==(name), names)
    chosen = values_of(state, method)
    refusing = Base.setindex(chosen, -1.0, at(:roundtrip_tolerance))
    graph = method.method.graph
    locals = Tuple(q.name for q in graph.quantities if q.kernel === nothing && q.name ∉ names)
    program = resolve_method(MethodSpec(graph, method.between); valid=names, outputs=names, locals)
    workspace = prepare_julia(program, merge(method.prototypes, NamedTuple{names}(chosen)))
    cases = map(((; start=chosen, accepted=true), (; start=refusing, accepted=false))) do (; start, accepted)
        moved = chain()
        foreach((name, value) -> assign!(moved, name, deepcopy(value)), names, start)
        before = snapshot(moved, method)
        interpreted, by_interpreter = counted(() -> (RKM._between!(moved, method); values_of(moved, method)))
        compiled, by_compiled = counted(() -> Tuple(transition!(workspace, map(destination, start), nothing;
            inputs=start)))
        @test by_interpreter == 1
        @test by_compiled == 1
        @test isempty(disagreeing(names, compiled, interpreted))
        # The carried pair is the target's at the carried point, and of an array that no later call fills.
        position, control = interpreted[at(:position)], interpreted[at(:control)]
        value, gradient = _one_cell_sampler(m, position, control[1])
        invoke_kernel(target, position .+ 1, control)
        for carried in (interpreted, compiled)
            @test carried[at(:logdensity)] ≈ value rtol=1e-12
            @test carried[at(:gradient)] ≈ gradient rtol=1e-12
        end
        @test (control != start[at(:control)]) == accepted
        @test (position != start[at(:position)]) == accepted
        accepted || @test isequal(interpreted[at(:gradient)], start[at(:gradient)])
        @test interpreted[at(:centering_updates)] - start[at(:centering_updates)] == accepted
        @test interpreted[at(:centering_rejections)] - start[at(:centering_rejections)] == !accepted
        # The values from which JAX makes the same step.
        (; accepted, start=before, stop=snapshot(moved, method))
    end
    # A chain that asks for no move, with rows in its halo.
    quiet = chain()
    foreach((name, value) -> assign!(quiet, name, deepcopy(value)), names, chosen)
    assign!(quiet, :transport_pending, false)
    assign!(quiet, :pending_control, copy(read!(quiet, :control)))
    in_jax() do directory
        foreach(checks -> write(joinpath(directory, "centring_$checks.py"),
            jax_source(method, names; runtime_checks=checks)), (:raise, :checkify))
        write(joinpath(directory, "centring.json"),
            JSON.json((; m.y, m.sigma, moves=collect(cases), quiet=snapshot(quiet, method))))
    end
end

# The emitted warm-up holds the derivative of the maps, as plain JAX and with
# collected runtime checks, which is how the fit drivers' bundles are written.
@testset "the emitted warm-up differentiates the frame's maps" begin
    for T in (Float64, Float32)
        proto = warmuphmc_prototype(T, 3; n_cells=1, control=T[0], centering=:adapt, indices=[1])
        method = warmuphmc_method(; value_and_gradient=one_cell_target(OneCellFunnel(1.5, 0.05)), prototype=proto,
            centering=one_cell_kernels(T), ad_backend=DI.AutoEnzyme())
        carried = warmuphmc_carried(method)
        @test occursin("jax.value_and_grad", jax_source(method, carried))
        T === Float64 && @test occursin("jax.value_and_grad", jax_source(method, carried; runtime_checks=:checkify))
    end
end

end
