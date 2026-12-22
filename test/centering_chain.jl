# Centring on the emitted NUTS. The file is a module of its own: it includes
# the example definitions that other test files include too.
module CenteringChainTests
using ReactiveKernelMethods, Test, Random
using ReactiveKernels: @kernel, prepare
import ReactiveKernelMethods as RKM
import LogDensityProblems
include("../examples/centering_definition.jl")
include("../examples/triangular_gaussian.jl")

# The centring evidence and the metric evidence are states with their own
# updates. Each is driven here inside a small state, as the chain holds them.
module CenteringPieces
using ReactiveKernelMethods: @kernel, candidate_moments, diagonal_moments
@kernel scorer(n, mean_q, mean_g, ssq_q, ssq_g, comoment, q, g) = begin
    scores = candidate_moments(n, mean_q, mean_g, ssq_q, ssq_g, comoment)
    loss = scores.loss
    take!() = begin
        fit!(scores, q, g)
    end
end
@kernel window(n, mean_q, ssq_q, mean_g, ssq_g, q, g, metric) = begin
    spread = diagonal_moments(n, mean_q, ssq_q, mean_g, ssq_g; metric)
    condition = spread.condition
    refit = spread.refit
    take!() = begin
        fit!(spread, q, g)
    end
end
end

# The same bits, where a NaN equals a NaN.
same(a::Number, b::Number) = (isnan(a) && isnan(b)) || a == b
same(a, b) = size(a) == size(b) && all(map(same, a, b))

@testset "candidate moments as fields: the bits of the matrix kernels" begin
    for T in (Float32, Float64)
        rng = Xoshiro(11)
        m = 6
        fields = (; n=zero(T), mean_q=zeros(T, m), mean_g=zeros(T, m),
            ssq_q=zeros(T, m), ssq_g=zeros(T, m), comoment=zeros(T, m))
        scorer = compile_state_transition(CenteringPieces.scorer, :take!,
            (; fields..., q=zeros(T, m), g=zeros(T, m)); outputs=(keys(fields)..., :loss))
        acc = zeros(T, m, 8)
        for _ in 1:5
            q, g = randn(rng, T, m), randn(rng, T, m)
            result = run!(scorer; fields..., q, g)
            fields = NamedTuple{keys(fields)}(Tuple(result)[1:end-1])
            acc = RKM._moment_update(acc, q, g, zeros(T, m), ones(T, m), one(T))
            old = RKM._candidate_moments(acc)
            # Every observation has weight one and is a trajectory's only one.
            @test all(x -> x == fields.n, old.weight) && all(x -> x == fields.n, old.groups)
            for name in (:mean_q, :mean_g, :ssq_q, :ssq_g, :comoment)
                @test same(getfield(fields, name), getfield(old, name))
            end
            @test same(result[end], RKM._candidate_losses(acc, zero(T)))
            @test eltype(result[end]) == T
        end
        @test all(isfinite, RKM._candidate_losses(acc, zero(T)))
    end
end

@testset "diagonal moments: the bits of the window kernels" begin
    for T in (Float32, Float64)
        rng = Xoshiro(12)
        d = 4
        metric = T[1, 4, 0.25, 2]
        fields = (; n=zero(T), mean_q=zeros(T, d), ssq_q=zeros(T, d), mean_g=zeros(T, d), ssq_g=zeros(T, d))
        window = compile_state_transition(CenteringPieces.window, :take!,
            (; fields..., q=zeros(T, d), g=zeros(T, d), metric); outputs=(keys(fields)..., :condition, :refit))
        moments = zeros(T, d, 5)
        for i in 1:6
            q = randn(rng, T, d) .* sqrt.(metric)
            g = .-q ./ metric
            result = run!(window; fields..., q, g, metric)
            fields = NamedTuple{keys(fields)}(Tuple(result)[1:5])
            moments = RKM._window_moments(moments, q, g)
            old = RKM._window_fields(moments)
            @test all(x -> x == fields.n, old.n)
            for name in (:mean_q, :ssq_q, :mean_g, :ssq_g)
                @test same(getfield(fields, name), getfield(old, name))
            end
            @test same(result[6], RKM._scale_condition(moments, metric))
            @test (i >= 2) == isfinite(result[6])
            # A Gaussian coordinate's sd(q) / sd(g) is its variance.
            i >= 2 && @test result[7] ≈ metric
        end
        # A coordinate without spread keeps the metric and has no condition.
        result = run!(window; n=T(3), mean_q=zeros(T, d), ssq_q=T[1, 0, 1, 1], mean_g=zeros(T, d),
            ssq_g=ones(T, d), q=zeros(T, d), g=zeros(T, d), metric)
        @test result[6] == T(Inf)
    end
end

const START = [0.3, 1.2, -0.5]
const CONTROL = [0.4]
triangular_target() = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, c) ->
    LogDensityProblems.logdensity_and_gradient(TriangularGaussian(c[1]), q)))
function example_kernels(::Type{T}=Float64) where {T}
    V = Vector{T}
    (; to_model=PureKernel(example_to_model; have=(:position, :control), want=:model_position,
           types=(position=V, control=V)),
       from_model=PureKernel(example_from_model; have=(:model_position, :control), want=:position,
           types=(model_position=V, control=V)),
       log_jacobian=PureKernel(example_log_jacobian; have=(:position, :control), want=:log_jacobian,
           types=(position=V, control=V)),
       geometry=PureKernel(example_geometry; have=(:model_position,), want=(:location, :log_scale),
           types=(model_position=V,)))
end
function chain_method(prototype)
    k = example_kernels(eltype(prototype.position))
    adaptive_centering_method(; k..., value_and_gradient=triangular_target(), prototype)
end
chain_state(method, prototype, key) = centering_state(method, prototype; key=UInt64(key),
    position=invoke_kernel(example_kernels().from_model, START, CONTROL))

# An opaque sampler that replays recorded transitions, and takes each window's
# tuning from the record.
function replay_bindings(tape, tunings, window_length)
    init = BlackBoxKernel(:sampler_init; native=NativeBinding((key, q, c, n, step_size, inverse_mass) ->
        (step_size, copy(inverse_mass))))
    step = BlackBoxKernel(:sampler_step; native=NativeBinding(function (key, state, control, adapting, at_end)
        t = tape[key]
        tuned = adapting && at_end ? tunings[key ÷ window_length] : state
        (key + 1, tuned, copy(t.position), copy(t.gradient), t.logdensity, t.divergent)
    end))
    tuning = BlackBoxKernel(:sampler_tuning; native=NativeBinding(state -> state))
    (; init, step, tuning)
end

# Run one chain a leapfrog step at a time. Record every transition and, after
# every window, what the rule decided.
function record_chain(method, prototype, key; limit=200_000)
    s = chain_state(method, prototype, key)
    W = prototype.window_length
    tape, tunings, windows = NamedTuple[], Tuple{Float64,Vector{Float64}}[], NamedTuple[]
    kept, densities, flags = Vector{Float64}[], Float64[], Bool[]
    rounds = 0
    while read!(s, :phase) <= 3
        (rounds += 1) <= limit || error("the chain did not finish")
        before = read!(s, :transitions)
        run!(s, method.method)
        done = read!(s, :transitions)
        done == before && (RKM._between!(s, method); continue)
        done == before + 1 || error("a round of one evaluation ended two transitions")
        push!(tape, (; position=copy(read!(s, :position)), gradient=copy(read!(s, :gradient)),
            logdensity=read!(s, :logdensity), divergent=read!(s, :diverged)))
        if read!(s, :trace_count) == 1
            push!(kept, read!(s, :draws)[:, 1])
            push!(densities, read!(s, :log_densities)[1])
            push!(flags, read!(s, :trace_divergent)[1])
        end
        window_ended = done % W == 0
        window_ended && push!(tunings, (read!(s, :step_size), copy(read!(s, :inverse_mass))))
        pending = read!(s, :reframe_pending)
        RKM._between!(s, method)
        @test !read!(s, :reframe_pending)
        if window_ended
            index = read!(s, :window_index)
            push!(windows, (; phase=read!(s, :phase), window_index=index, restarts=read!(s, :restarts),
                draw_index=read!(s, :draw_index), control=copy(read!(s, :control)),
                window_condition=read!(s, :window_condition), moved=pending,
                warmup_divergences=read!(s, :warmup_divergences),
                sampling_divergences=read!(s, :sampling_divergences),
                condition_history=read!(s, :condition_history)[1:index],
                control_history=read!(s, :control_history)[:, 1:index],
                kept=length(kept)))
        end
    end
    (; state=s, tape, tunings, windows, kept, densities, flags)
end

@testset "the centring rule on the same transitions: emitted NUTS and opaque sampler" begin
    W = 12
    # A chain that converges in its first window, one whose sampling window
    # fails the frozen metric and restarts warm-up in a new frame, and a fixed
    # schedule that selects at every window.
    for (schedule, max_windows, key, target) in ((:quorum, 30, 3, 2.0), (:quorum, 30, 1, 1.6), (:fixed, 3, 5, 2.0))
        prototype = adaptive_centering_prototype(Float64, 3; indices=[1], control=CONTROL, schedule,
            max_windows, window_length=W, n_draws=3W, segment_evaluations=1, segment_length=1,
            max_tree_depth=5, variance_cond_target=target)
        method = chain_method(prototype)
        new = record_chain(method, prototype, key)
        @test read!(new.state, :phase) in (4, 5)
        @test length(new.tape) == read!(new.state, :transitions)
        @test !isempty(new.windows)
        @test (read!(new.state, :restarts) > 0) == (target < 2)
        @test any(w -> w.moved, new.windows) == (key != 3)

        opaque = example_method(replay_bindings(new.tape, new.tunings, W); streaming=true)
        old = centering_state(opaque; key=1, model_position=START, control=CONTROL, indices=[1],
            schedule, max_windows, window_length=W, n_draws=3W, variance_cond_target=target)
        kept = 0
        for (w, expected) in enumerate(new.windows)
            run!(old, opaque.method)
            index = read!(old, :window_index)
            for name in (:phase, :window_index, :restarts, :draw_index, :control, :window_condition,
                    :warmup_divergences, :sampling_divergences)
                @test same(read!(old, name), getfield(expected, name))
            end
            @test same(read!(old, :condition_history)[1:index], expected.condition_history)
            @test same(read!(old, :control_history)[:, 1:index], expected.control_history)
            # The tuning a window ends with, where the opaque rule adopts it.
            expected.phase == 1 && @test same(read!(old, :step_size), new.tunings[w][1])
            expected.phase == 1 && @test same(read!(old, :inverse_mass), new.tunings[w][2])
            # The round's draws, in the model frame, with their log densities.
            n = read!(old, :trace_count)
            if n > 0
                @test same(read!(old, :draws)[:, 1:n], reduce(hcat, new.kept[kept+1:kept+n]))
                @test same(read!(old, :log_densities)[1:n], new.densities[kept+1:kept+n])
                @test read!(old, :trace_divergent)[1:n] == new.flags[kept+1:kept+n]
            end
            kept += n
            @test kept == expected.kept
        end
        @test read!(old, :phase) == read!(new.state, :phase)
        println("centring rule, ", schedule, " key ", key, ": ", length(new.tape), " transitions, ",
            length(new.windows), " windows, phases ", [w.phase for w in new.windows],
            ", restarts ", read!(new.state, :restarts), ", controls ",
            vec(read!(new.state, :control_history)[:, 1:min(read!(new.state, :window_index), max_windows)]),
            ", frame changes ", count(w -> w.moved, new.windows))
    end
end

@testset "centring on the emitted NUTS: chains with their own trees and windows" begin
    prototype = adaptive_centering_prototype(Float64, 3; indices=[1], control=CONTROL,
        window_length=60, n_draws=300, segment_evaluations=64, segment_length=32)
    method = chain_method(prototype)
    @test method isa QuorumMethod
    states = [chain_state(method, prototype, 31000 + i) for i in 1:4]
    carry = quorum_state(states, method; min_completed=3)
    traces = advance_streaming!(carry)
    statuses = [CENTERING_STATUSES[Int(read!(s, :verdict)[1]) + 1] for s in states]
    @test count(==("admitted"), statuses) >= 3
    draws = Matrix{Float64}[]
    for (s, trace, status) in zip(states, traces, statuses)
        status == "admitted" || continue
        samples = trace[read!(s, :restarts)]
        @test size(samples) == (3, 300)
        @test all(isfinite, samples)
        @test read!(s, :phase) == 4
        push!(draws, samples)
    end
    # Chains end their trees and windows at their own evaluations.
    @test !allequal(read!.(states, :transitions))
    println("emitted NUTS statuses ", statuses, " windows ", read!.(states, :window_index),
        " restarts ", read!.(states, :restarts), " evaluations ", read!.(states, :evaluations),
        " transitions ", read!.(states, :transitions), " controls ", read!.(states, :control),
        " step sizes ", read!.(states, :step_size))
    samples = reduce(hcat, draws)
    means = vec(sum(samples; dims=2) / size(samples, 2))
    variances = vec(sum(abs2, samples .- means; dims=2) / size(samples, 2))
    @test maximum(abs, means) < 0.3
    @test all(x -> 0.6 < x < 1.5, variances)
    println("emitted NUTS mean ", means, " variance ", variances)

    # A fixed schedule without windows tunes one terminal window and samples.
    short = adaptive_centering_prototype(Float64, 3; indices=[1], control=CONTROL, schedule=:fixed,
        max_windows=0, window_length=20, n_draws=8, segment_evaluations=16, segment_length=8)
    @test short.phase == 2
    @test_throws ArgumentError adaptive_centering_prototype(Float64, 3; indices=[1], control=CONTROL, max_windows=0)
    @test_throws ArgumentError adaptive_centering_prototype(Float64, 3; indices=[1], control=CONTROL, schedule=:pilot)
    @test_throws ArgumentError adaptive_centering_prototype(Float64, 3; indices=[4], control=CONTROL)
    @test_throws ArgumentError adaptive_centering_method(; example_kernels()..., value_and_gradient=triangular_target())
    @test_throws ArgumentError adaptive_centering_method(; example_kernels()..., prototype,
        value_and_gradient=triangular_target(), sampler_init=replay_bindings([], [], 1).init)
end

# The triangular example's density, with its gradient written into `gradient`:
# the operations of examples/triangular_gaussian.jl.
function triangular!(gradient, v, control)
    c = control[1]
    a = exp(-c * v[3])
    z = (v[1] - c * v[2]) * a
    gradient[1] = -z * a
    gradient[2] = -v[2] + c * z * a
    gradient[3] = -v[3] + c * z^2 - c
    -(z^2 + v[2]^2 + v[3]^2) / 2 - c * v[3]
end
prepared_round!(workspace, buffers, inputs) = (transition!(workspace, buffers, triangular!; inputs); nothing)
# Bytes of a round whose buffers and branches the same round has used before.
warm_bytes(workspace, buffers, inputs) = (prepared_round!(workspace, buffers, inputs);
    prepared_round!(workspace, buffers, inputs); @allocated prepared_round!(workspace, buffers, inputs))
# Bytes that two bound kernels take today, on Julia 1.10. Each forwards to a
# function that returns new arrays, which the driver calls and copies into its
# buffers: `select_controls` at the end of a window that selects, and the
# stream's `_stream_draw` at every kept draw, which `fixed_dense_method` binds
# too. The test keeps them from growing and fails when one reaches zero.
const KNOWN_BYTES = Dict("selecting window end" => 3296, "kept draw" => 2256)

@testset "the prepared round: the interpreted round's bits, in buffers it has written before" begin
    # A fixed schedule selects controls at the end of every centring window.
    prototype = adaptive_centering_prototype(Float64, 3; indices=[1], control=CONTROL, schedule=:fixed,
        max_windows=2, window_length=20, n_draws=40, segment_evaluations=64, segment_length=32, max_tree_depth=5)
    method = chain_method(prototype)
    carried = warmuphmc_carried(method)
    program = resolve_method(method.method; valid=carried, outputs=carried)
    state = chain_state(method, prototype, 7)
    # The interpreted state leaves a local of the tree as a view of its
    # checkpoint rows; the prepared round takes arrays.
    values() = map(n -> (v = read!(state, n); v isa SubArray ? collect(v) : v), program.inputs)
    prototypes = merge(method.prototypes, NamedTuple{carried}(values()))
    workspace = prepare_julia(program, prototypes; gradient=:value_and_gradient)
    buffers = map(n -> prototypes[n] isa AbstractArray ? similar(prototypes[n]) : nothing, program.outputs)
    # The largest warm bytes by what a round did: per round, or per kept draw.
    bytes = Dict("warm-up" => 0, "selecting window end" => 0, "kept draw" => 0)
    rounds = Dict("warm-up" => 0, "selecting window end" => 0, "kept draw" => 0)
    while read!(state, :phase) <= 3
        inputs = values()
        measured = warm_bytes(workspace, buffers, inputs)
        out = transition!(workspace, buffers, triangular!; inputs)
        windows = read!(state, :window_index)
        run!(state, method.method)
        @test [n for (n, v) in zip(program.outputs, out) if !isequal(v, read!(state, n))] == Symbol[]
        kept = read!(state, :trace_count)
        kind = kept > 0 ? "kept draw" : read!(state, :window_index) > windows ? "selecting window end" : "warm-up"
        bytes[kind] = max(bytes[kind], kept > 0 ? cld(measured, kept) : measured)
        rounds[kind] += 1
        read!(state, :reframe_pending) && RKM._between!(state, method)
        sum(Base.values(rounds)) < 200 || error("the chain did not finish")
    end
    @test read!(state, :phase) == 4
    @test all(>(0), Base.values(rounds))
    println("prepared round, largest warm bytes: ", bytes, " over rounds ", rounds)
    # A round that neither selects controls nor keeps a draw allocates nothing.
    @test bytes["warm-up"] == 0
    for kind in keys(KNOWN_BYTES)
        @test_broken bytes[kind] == 0
        v"1.10" <= VERSION < v"1.11" && @test bytes[kind] <= KNOWN_BYTES[kind]
    end
end

# The triangular target as a kernel, and a chain's keys read from a tape: with
# them a round holds no call that only Julia or only JAX can make.
@kernel triangular_density(position, control) = begin
    c = control[1]
    a = exp(-c * position[3])
    z = (position[1] - c * position[2]) * a
    logdensity = -(z^2 + position[2]^2 + position[3]^2) / 2 - c * position[3]
    gradient = [-z * a, -position[2] + c * z * a, -position[3] + c * z^2 - c]
end
@kernel tape_key(chain_key, transitions) = begin
    key = (chain_key[1][transitions + 1, :], chain_key[2][transitions + 1, :], chain_key[3][transitions + 1, :],
        chain_key[4][transitions + 1, :])
end

@testset "a round lowers to one ReactiveKernels kernel with the schedule's bits" begin
    T = Float64
    tapes = warmuphmc_replay_tapes(Xoshiro(7), T, 3, 200; max_tree_depth=4)[1:4]
    prototype = adaptive_centering_prototype(T, 3; indices=[1], control=T[0.5],
        key=map(tape -> tape[1, :], tapes), chain_key=tapes, max_tree_depth=4, schedule=:fixed,
        max_windows=2, window_length=8, n_draws=10, segment_evaluations=40, segment_length=6)
    method = adaptive_centering_method(; example_kernels(T)...,
        value_and_gradient=PureKernel(triangular_density; have=(:position, :control), want=(:logdensity, :gradient)),
        prototype, randomness=(; nuts_randomness(:injected_graph)...,
            transition_key=PureKernel(tape_key; have=(:chain_key, :transitions), want=:key)))
    carried = warmuphmc_carried(method)
    program = resolve_method(method.method; valid=carried, outputs=carried)
    @test isempty(RKM.resolved_kernel_sites(program))
    state = centering_state(method, prototype; key=tapes, position=T[0.3, -0.2, 0.1])
    prototypes = merge(method.prototypes, NamedTuple{carried}(map(n -> read!(state, n), carried)))
    lowered = prepare(resolved_kernel(program, prototypes); want=:result)
    moved = 0
    for _ in 1:6
        arguments = map(n -> read!(state, n), program.inputs)
        # A local of the tree may be left as a view of its checkpoint rows.
        out = lowered(map(a -> a isa SubArray ? collect(a) : deepcopy(a), arguments)...)
        run!(state, method.method)
        @test keys(out) == carried
        @test [n for (n, v) in zip(carried, out) if !isequal(v, read!(state, n))] == Symbol[]
        read!(state, :reframe_pending) && (moved += 1; RKM._between!(state, method))
    end
    println("lowered round: phase ", read!(state, :phase), ", transitions ", read!(state, :transitions),
        ", windows ", read!(state, :window_index), ", frame changes ", moved)
    @test read!(state, :window_index) == 2
end

end # module CenteringChainTests
