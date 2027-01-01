module WarmupHMCReflections
using ReactiveKernelMethods, Test, LinearAlgebra, Random
import ReactiveKernelsJAX
import ReactiveKernelMethods as RKM
import WarmupHMC as WH
const DH = WH.DynamicHMC
include("warmuphmc_bundle.jl")
include("warmuphmc_oracle.jl")
include("warmuphmc_rounds.jl")

const settings = (; n_draws=8, n_evaluations=48, recording_target=32, max_tree_depth=3,
    segment_evaluations=24, segment_length=8, stepsize_adaptation_limit=12)
const target = gaussian_target(ScaledGaussian([0.75, 1.25, 2.0]))
const initial = (; key=UInt64(17), position=[0.3, -0.4, 0.1], inverse_mass=[100.0, 1.0, 0.01])

function chain(; options...)
    prototype = warmuphmc_prototype(Float64, 3; settings..., options...)
    method = warmuphmc_method(; prototype, value_and_gradient=target)
    state = warmuphmc_state(method, prototype; initial...)
    (; method, prototype, state)
end

@RKM.kernel limit_observer(window_pending, reflections, marginal, improvement, moved_positions,
        moved_gradients, frame_proposal, reflect, transformed_metric) = begin
    observe_initial!() = begin
        exceeded = 0
    end
    observe_leaf!(; energy_error) = begin
        if abs(energy_error) > window_pending + reflections + marginal + improvement +
                moved_positions + moved_gradients + frame_proposal + reflect + transformed_metric
            exceeded += 1
        end
    end
end

@testset "disabled reflections leave extension inputs available" begin
    inputs = (; window_pending=0.5, reflections=0.25, marginal=0.125, improvement=0.125,
        moved_positions=0.25, moved_gradients=0.5, frame_proposal=0.25, reflect=0.25, transformed_metric=0.5)
    for metric in (:diagonal, :pathfinder)
        p = warmuphmc_prototype(Float64, 3; settings..., metric)
        q = warmuphmc_method(; prototype=p, value_and_gradient=target, observers=(limit_observer,), inputs)
        @test q.inputs == inputs
        names = warmuphmc_carried(q)
        @test all(in(names), keys(inputs))
        start = (; initial.position, initial.inverse_mass, usable=true)
        if metric === :pathfinder
            start = (; start..., RKM._pf_initial(Float64, 3, 6)...)
        end
        for prototype in (p, (; p..., reflections=0.75))
            s = warmuphmc_state(q, prototype; initial.key, start)
            spec = Dict(Symbol(x.name) => x for x in warmuphmc_state_spec(q, prototype))
            for name in keys(inputs)
                @test read!(s, name) == spec[name].value == get(prototype, name, inputs[name])
            end
            @test !haskey(RKM._warmuphmc_settings(prototype), :max_reflections)
        end
        source = jax_source(q, names; runtime_checks=:checkify)
        @test all(n -> occursin(repr(String(n)), source), keys(inputs))

        enabled = warmuphmc_prototype(Float64, 3; settings..., metric, max_reflections=2)
        for name in (:window_pending, :reflections, :marginal, :moved_gradients, :frame_proposal)
            @test_throws "example of `$name`" warmuphmc_method(; prototype=enabled, value_and_gradient=target,
                observers=(limit_observer,), inputs=NamedTuple{(name,)}((0.5,)))
        end
        r = warmuphmc_method(; prototype=enabled, value_and_gradient=target)
        for (method, prototype) in ((q, enabled), (r, p))
            @test_throws "same metric" warmuphmc_state(method, prototype; initial.key, start)
            @test_throws "same metric" warmuphmc_state_spec(method, prototype)
        end
    end
end

include("warmuphmc_metric_inputs.jl")

@testset "max_reflections=0 preserves the diagonal method" begin
    a = chain()
    b = chain(; max_reflections=0)
    @test isequal(a.prototype, b.prototype)
    @test a.method.between === b.method.between === nothing
    names = warmuphmc_carried(a.method)
    @test names == warmuphmc_carried(b.method)
    @test program_text(round_program(a.method)) == program_text(round_program(b.method))
    @test isequal(warmuphmc_state_spec(a.method, a.prototype), warmuphmc_state_spec(b.method, b.prototype))
    @test jax_source(a.method, names) == jax_source(b.method, names)
    for _ in 1:100
        run!(a.state, a.method.method)
        run!(b.state, b.method.method)
        @test isequal(values_of(a.state, a.method), values_of(b.state, b.method))
        read!(a.state, :phase) >= 4 && break
    end
    @test read!(a.state, :draw_index) == settings.n_draws
    @test_throws ArgumentError chain(; max_reflections=1, halo=:online)
    @test_throws ArgumentError chain(; max_reflections=17)
end

@testset "window and second restart on the same transitions" begin
    scales = [0.75, 1.25, 2.0]
    g = ScaledGaussian(scales)
    # The first two windows hold 48 and 96 evaluations, and a transition takes at
    # least one. No chain has 100 draws by then, whatever its step sizes, so both
    # windows end by their budget and restart.
    p = warmuphmc_prototype(Float64, 3; settings..., segment_evaluations=1, record_leaves=true,
        max_reflections=3, variance_cond_target=1.0, n_draws=100)
    q = warmuphmc_method(; prototype=p, value_and_gradient=gaussian_target(g))
    s = warmuphmc_state(q, p; initial...)
    run = recorded_run(q, s; max_rounds=500, stop=s -> read!(s, :restarts) == 2)
    @test read!(s, :restarts) == 2
    replay = ReplayNUTS(run.rounds, 1, Float64[], Vector{Float64}[])
    oracle = oracle_state(g, initial.position, initial.inverse_mass, run.initial, replay;
        n_draws=p.n_draws, n_evaluations=p.window_budget, recording_target=p.recording_target,
        max_tree_depth=p.max_depth, stepsize_adaptation_limit=p.stepsize_adaptation_limit,
        variance_cond_target=p.variance_cond_target, max_reflections=3)
    for _ in 1:2
        WH.run_outer_iteration!(oracle)
    end
    @test replay.next - 1 == length(run.rounds)
    @test oracle.stepsize ≈ read!(s, :step_size)
    @test read!(s, :reflection_active) == (oracle.active_transformation === :adaptive)
    @test read!(s, :reflection_count) == length(oracle.scale_options.adaptive.m1.reflections)
    @test read!(s, :inverse_mass) ≈ diag(oracle.scale_options.diagonal).^2
    @test read!(s, :reflection_variance) ≈ diag(oracle.scale_options.adaptive.m2).^2
    @test read!(s, :position) ≈ oracle.position_and_gradient.q
end

include("warmuphmc_compiled.jl")
include("warmuphmc_reflection_windows.jl")

function check_compiled_frames()
    p = warmuphmc_prototype(Float64, 3; settings..., metric=:pathfinder, max_reflections=3, variance_cond_target=1.0,
        stepsize_adaptation_limit=2, n_draws=32)
    method = warmuphmc_method(; prototype=p, value_and_gradient=target)
    names = warmuphmc_carried(method)
    @test method.between_when == :window_pending
    rng = Xoshiro(42)
    n = p.recording_target
    z = randn(rng, n, 3)
    z = Matrix(qr(z .- sum(z; dims=1) ./ n).Q) .* sqrt(n - 1)
    u = normalize([3.0, -2.0, 1.0])
    function fixture(width, available)
        P = z + (width - 1) * (z * u) * u'
        G = -z - (1/width - 1) * (z * u) * u'
        along = zeros(3, 6)
        across = zeros(3, 6)
        gain = ones(6)
        if available
            along[:, 1] = (width - 1) .* u
            across[:, 1] = u
            gain[1] = width
        end
        RKM._whmc_start(method, merge(RKM._whmc_workspace(method), p,
            (; phase=1, window_pending=true, window_evaluations=p.window_budget, halo_size=n,
                halo_positions=P, halo_gradients=G, pf_active=available, pf_along=along,
                pf_across=across, pf_gain=gain, chain_key=UInt64(17))))
    end
    fresh = values_of(fixture(1.0, false), method)
    function gradient!(out, q, control)
        s = [0.75, 1.25, 2.0]
        out .= -q ./ s.^2
        -sum(abs2, q ./ s) / 2
    end
    between = compiled(method, method.between, names, fresh, nothing)
    round = compiled(method, method.method.body, names, fresh, gradient!)
    for (width, available, reflected) in ((1.0, false, false), (2.5, true, false), (24.0, false, true))
        state = fixture(width, available)
        after = between(values_of(state, method))
        RKM._between!(state, method)
        @test isempty(disagreeing(names, after, values_of(state, method)))
        @test read!(state, :restarts) == 1
        @test read!(state, :pf_active) == available
        @test read!(state, :reflection_active) == reflected
        @test read!(state, :halo_size) == 0
        # The next round uses the chosen frame in its momentum refresh,
        # kick, drift and turn checks.
        got_draws = false
        for _ in 1:8
            run!(state, method.method)
            after = round(after)
            @test isempty(disagreeing(names, after, values_of(state, method)))
            if read!(state, :trace_count) > 0
                got_draws = true
                break
            end
            read!(state, :window_pending) && break
        end
        @test got_draws
        @test read!(state, :evaluations) > 0
    end
end
@testset "compiled chain chooses whole frames and takes another round" begin
    check_compiled_frames()
end

@testset "batched JAX frame selection and changed centring" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON for the batched reflection tests"
    else
        mktempdir() do directory
            options = (; settings..., max_reflections=3, metric=:pathfinder, starts=true,
                variance_cond_target=1.0)
            write_gaussian_bundle(joinpath(directory, "fixed"); options..., dimension=3)
            # As above, the first two windows restart before the chain has its draws.
            write_one_cell_bundle(joinpath(directory, "adapt"); options..., n_draws=100)
            write_gaussian_bundle(joinpath(directory, "windows"); dimension=2, max_reflections=2,
                n_draws=8, n_evaluations=8, recording_target=5, segment_evaluations=1,
                max_tree_depth=1, segment_length=8, stepsize_adaptation_limit=0, variance_cond_target=2.0)
            script = joinpath(@__DIR__, "warmuphmc_reflections.py")
            @test success(`$python -B $script $directory`)
        end
    end
end
end
