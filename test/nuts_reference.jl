module TestNUTSReference

# The No-U-Turn sampler as the doubling recursion of Hoffman & Gelman, with
# Betancourt's multinomial proposal, in ordinary Julia. `src/nuts.jl` writes
# the same sampler as a loop over leaves, because a method cannot call itself.
# For the same key the compiled loop must make the draw of this recursion bit
# for bit, from a tree of the same size, with the same number of target calls.
using Test
using LinearAlgebra: dot
using ReactiveKernelMethods
import ReactiveKernelsJAX
import ReactiveKernelMethods as RKM
using ReactiveKernelMethods.LogExpFunctions: logaddexp

mutable struct PhasePoint{F}
    target::F
    inverse_mass::Vector{Float64}
    position::Vector{Float64}
    momentum::Vector{Float64}
    logdensity::Float64
    gradient::Vector{Float64}
end
PhasePoint(target, inverse_mass, position, cached) =
    PhasePoint(target, inverse_mass, position, zero(position), cached[1], cached[2])
Base.copy(z::PhasePoint) = PhasePoint(z.target, z.inverse_mass, copy(z.position), copy(z.momentum),
    z.logdensity, copy(z.gradient))
velocity(z) = z.inverse_mass .* z.momentum
energy(z) = dot(z.momentum, velocity(z)) / 2 - z.logdensity
function leapfrog!(z; step_size)
    z.momentum = z.momentum .+ (step_size / 2) .* z.gradient
    z.position = z.position .+ step_size .* velocity(z)
    z.logdensity, z.gradient = z.target(z.position)
    z.momentum = z.momentum .+ (step_size / 2) .* z.gradient
end

# A run of consecutive states: the momenta at its two ends and their sum.
span(z) = (; first=z.momentum, last=z.momentum, rho=z.momentum, turning=false)
reversed(a) = (; a..., first=a.last, last=a.first)
# `against` is `<` as DynamicHMC stops and `<=` as Stan does.
turns(against, M, rho, p, q) = against(dot(M .* p, rho), 0) || against(dot(M .* q, rho), 0)
# Two neighbouring runs as one. It turns as a whole, or when either run turns
# together with the nearest state of the other.
join(against, M, a, b) = (; a.first, b.last, rho=a.rho .+ b.rho, turning=
    turns(against, M, a.rho .+ b.rho, a.first, b.last) ||
    turns(against, M, a.rho .+ b.first, a.first, b.first) ||
    turns(against, M, a.last .+ b.rho, a.last, b.last))

function nuts!(z; draws, step_size, max_depth, divergence_threshold, against=<)
    join(a, b) = TestNUTSReference.join(against, z.inverse_mass, a, b)
    z.momentum = draws.momentum
    energy0, log_weight, log_accept = energy(z), 0.0, -Inf
    # A first state that the target cannot evaluate has no density, as at -Inf.
    (isnan(energy0) || z.logdensity == Inf) && (energy0 = Inf)
    fwd, bwd, proposal, path = copy(z), copy(z), copy(z), span(z)
    n, depth, diverged, turning = 0, 0, false, false
    local sub                   # the new half: weight, acceptance, proposal, size
    # One more state at the open end. The half holds one of its states as its
    # proposal, each with probability proportional to exp(-energy).
    leaf!(z; step_size) = begin
        leapfrog!(z; step_size)
        energy_error = energy0 - energy(z)
        (isnan(energy_error) || z.logdensity == Inf) && (energy_error = -Inf)
        diverged = energy_error < -divergence_threshold
        weight = logaddexp(sub.log_weight, energy_error)
        if sub.n == 0 || draws.leaf(depth, sub.n, inv(1 + exp(sub.log_weight - energy_error)))
            sub = (; sub..., proposal=copy(z))
        end
        sub = (; sub..., log_weight=weight, log_accept=logaddexp(sub.log_accept, min(energy_error, 0.0)), n=sub.n + 1)
        span(z)
    end
    # A subtree of 2^d states: two subtrees of half the size, joined.
    grow!(z, d; step_size) = begin
        d == 0 && return leaf!(z; step_size)
        a = grow!(z, d - 1; step_size)
        (diverged || a.turning) && return a
        b = grow!(z, d - 1; step_size)
        (diverged || b.turning) && return b
        join(a, b)
    end
    while depth < max_depth
        forward = draws.forward(depth)
        sub = (; log_weight=-Inf, log_accept=-Inf, proposal, n=0)
        half = forward ? grow!(fwd, depth; step_size) : grow!(bwd, depth; step_size=-step_size)
        n += sub.n
        log_accept = logaddexp(log_accept, sub.log_accept)
        turning = half.turning
        (diverged || turning) && break
        # The new half takes the proposal with probability min(1, w_new / w_old).
        draws.doubling(depth, exp(min(sub.log_weight - log_weight, 0.0))) && (proposal = sub.proposal)
        log_weight = logaddexp(log_weight, sub.log_weight)
        path = forward ? join(path, half) : reversed(join(reversed(path), half))
        depth += 1
        turning = path.turning
        turning && break
    end
    (; proposal.position, n_states=n, depth, diverged, turning, acceptance_rate=min(exp(log_accept) / n, 1.0))
end

# The draws that the native randomness of `reactive_nuts_method` makes from a key.
function keyed(key, position, inverse_mass)
    momentum, tree = RKM._nuts_momentum(key, position, inverse_mass)
    (; momentum=copy(momentum), forward=depth -> RKM._nuts_doubling(tree, depth)[1],
       leaf=(depth, i, probability) -> RKM._nuts_leaf(RKM._nuts_doubling(tree, depth)[2], i, probability),
       doubling=(depth, probability) -> RKM._nuts_choice(RKM._nuts_doubling(tree, depth)[3], probability))
end

# Both the recursion and the compiled loop use the native draws. Keep one
# independent fixture from 0.1.98 (a98ad8009), including the exact cutoffs
# at which a leaf or a doubling replaces the previous proposal.
@testset "native NUTS draws for a fixed key" begin
    draws = keyed(UInt64(1001), zeros(3), [1.0, 4.0, 0.25])
    @test draws.momentum == [-1.0759241557663726, -0.31013792615699215, -0.5656503133913267]
    @test draws.forward.(0:2) == [false, false, true]
    for (depth, u) in enumerate((0.4414959715596891, 0.40125540120059844, 0.7483537184217902))
        @test !draws.doubling(depth - 1, u)
        @test draws.doubling(depth - 1, nextfloat(u))
    end
    for (leaf, u) in enumerate((0.06858178619151378, 0.4414745985867977, 0.907912828810455))
        @test !draws.leaf(2, leaf, u)
        @test draws.leaf(2, leaf, nextfloat(u))
    end
end

gaussian(q) = (-dot(q, q ./ (1:length(q))) / 2, -q ./ (1:length(q)))
function funnel(q)
    v, x2, k = q[1], sum(abs2, @view q[2:end]), length(q) - 1
    -v^2 / 18 - k * v / 2 - exp(-v) * x2 / 2, vcat(-v / 9 - k / 2 + exp(-v) * x2 / 2, -exp(-v) .* q[2:end])
end

# A Gaussian beside a region where the log density is +Inf. A state there has
# no weight and ends its tree as a divergence, as in DynamicHMC.
wall(q) = (q[1] > 1.2 ? Inf : -dot(q, q) / 2, -q)

# How many of `n` consecutive transitions agree, and what the trees were like.
function agreement(f, d, step_size, max_depth, n; divergence_threshold=1000.0, rule=:dynamichmc,
        position=collect(range(0.3, -0.4; length=d)))
    target = BlackBoxKernel(:eval; native=NativeBinding((q, _) -> f(q)), jax=JAXBinding("target", "value_and_gradient"))
    method = reactive_nuts_method(; value_and_gradient=target, rule)
    inputs, outputs = nuts_inputs(method), nuts_outputs(method)
    inverse_mass = collect(range(0.7, 1.6; length=d))
    cached = f(position)
    entry(key) = reactive_nuts_prototypes(method; key, position, logdensity=cached[1], gradient=cached[2],
        inverse_mass, step_size, max_depth, divergence_threshold, control=())
    native = prepare_julia(resolve_method(method; valid=inputs, outputs), entry(UInt64(1)); gradient=:eval)
    compiled_calls, reference_calls = Ref(0), Ref(0)
    function oracle!(gradient, q, control)
        compiled_calls[] += 1
        value, slope = f(q)
        gradient .= slope
        value
    end
    counted(q) = (reference_calls[] += 1; f(q))
    same = divergent = stopped_early = 0
    for t in 1:n
        key = UInt64(1000 + t)
        values = entry(key)
        compiled_calls[] = reference_calls[] = 0
        destinations = map(o -> values[o] isa AbstractArray ? similar(values[o]) : nothing, outputs)
        compiled = NamedTuple{outputs}(transition!(native, destinations, oracle!; inputs=Tuple(NamedTuple{inputs}(values))))
        reference = nuts!(PhasePoint(counted, inverse_mass, copy(position), cached);
            draws=keyed(key, position, inverse_mass), step_size, max_depth, divergence_threshold,
            against=rule === :stan ? (<=) : (<))
        same += compiled.position == reference.position && compiled.n_states == reference.n_states &&
            compiled.depth == reference.depth && compiled.diverged == reference.diverged &&
            isequal(compiled.acceptance_rate, reference.acceptance_rate) && compiled_calls[] == reference_calls[]
        divergent += compiled.diverged
        stopped_early += compiled.n_states < 2^max_depth - 1
        position, cached = copy(compiled.position), (compiled.logdensity, copy(compiled.gradient))
    end
    (; same, divergent, stopped_early)
end

@testset "the compiled loop over leaves makes the draws of the doubling recursion" begin
    n = 150
    divergent = stopped_early = 0
    # Steps that turn early, that fill the tree, and that leave the funnel's neck.
    for (f, d, step_size, max_depth, threshold) in ((gaussian, 2, 0.4, 10, 1000.0), (gaussian, 5, 0.05, 4, 1000.0),
            (funnel, 5, 0.4, 10, 1000.0), (funnel, 3, 1.3, 6, 0.5), (funnel, 2, 0.4, 1, 1000.0))
        found = agreement(f, d, step_size, max_depth, n; divergence_threshold=threshold)
        @test found.same == n
        divergent += found.divergent
        stopped_early += found.stopped_early
        @info "NUTS loop against the recursion" target=nameof(f) dimension=d step_size max_depth found.divergent found.stopped_early
    end
    # Both ways a tree stops occurred.
    @test divergent > 0 && stopped_early > 0
end

# One native transition from the origin with this momentum, always to the right.
function one_transition(f, rule, momentum, max_depth)
    d = length(momentum)
    target = BlackBoxKernel(:eval; native=NativeBinding((q, _) -> f(q)), jax=JAXBinding("target", "value_and_gradient"))
    method = reactive_nuts_method(; value_and_gradient=target, rule, randomness=nuts_randomness(:injected))
    inputs, outputs = nuts_inputs(method), nuts_outputs(method)
    key = (momentum, fill(true, max_depth), fill(0.5, (1 << max_depth) - 1), fill(0.5, max_depth))
    values = reactive_nuts_prototypes(method; key, position=zeros(d), logdensity=0.0, gradient=zeros(d),
        inverse_mass=ones(d), step_size=0.4, max_depth, control=())
    NamedTuple{outputs}(run_resolved(resolve_method(method; valid=inputs, outputs), map(n -> values[n], inputs)...))
end

@testset "a state whose log density is +Inf diverges" begin
    n = 150
    found = agreement(wall, 2, 0.4, 10, n)
    @test found.same == n
    # Nothing else diverges on this target at this step size.
    @test 0 < found.divergent < n
    @test agreement(gaussian, 2, 0.4, 10, n).divergent == 0
    @test agreement(wall, 2, 0.4, 10, n; rule=:stan) == found
    # So is a start there: the chain leaves it, and then goes on as from elsewhere.
    for rule in (:dynamichmc, :stan)
        beyond = agreement(wall, 2, 0.4, 10, n; rule, position=[1.3, 0.3])
        @test beyond.same == n && 0 < beyond.divergent < n
    end
    # One leapfrog step from the origin onto a state with a log density of +Inf.
    # BlackJAX gives it all the weight, and a chain that takes it never moves
    # again. Under that rule too the transition stays where it was.
    onto(q) = (iszero(q) ? 0.0 : Inf, zero(q))
    momentum = [1.0, -2.0]
    for rule in (:dynamichmc, :stan, :blackjax)
        out = one_transition(onto, rule, momentum, 1)
        @test (out.n_states, out.diverged) == (1, true)
        @test out.position == zeros(2)
    end
end

# With a depth limit of 0 a transition would take no step. The refusals of the
# C++ entries are among the cases of `nuts_cpp.jl` and `nuts_segment.jl`.
@testset "a depth limit of 0 is refused, and 1 is not" begin
    still(q) = (0.0, zero(q))
    refusal = "max_depth must be in 1:$(8sizeof(Int) - 2)"
    @test_throws refusal one_transition(still, :dynamichmc, ones(2), 0)
    @test one_transition(still, :dynamichmc, ones(2), 1).n_states == 1
    @test_throws refusal nuts_advance_state(zeros(2), 0)
    target = BlackBoxKernel(:eval; native=NativeBinding((q, _) -> still(q)))
    segment = nuts_segment_method(; value_and_gradient=target)
    one = (; position=zeros(2), logdensity=0.0, gradient=zeros(2), step_size=0.4, inverse_mass=ones(2), control=(),
        adaptation=dual_averaging_state(0.4), n_transitions=1)
    tapes(depth) = nuts_variates(1, 1, 1, 2, depth)
    @test_throws refusal nuts_segment_prototypes(segment; one..., variates=tapes(0), max_depth=0)
    @test nuts_segment_prototypes(segment; one..., variates=tapes(1), max_depth=1).max_depth == 1
    # The variates of depth 0 are the momentum of a step-size search, which has no tree.
    @test size.(tapes(0)) == ((2, 1), (0, 1), (0, 1), (0, 1))
    @test_throws "max_depth must be in 0:62" tapes(63)
end

# The limit that a call is given is asked by the program, on each way of running it. The limit of a state is among the
# tests of `reactive_nuts.jl`.
@testset "a depth limit out of range is refused at a call" begin
    calls = Ref(0)
    target = BlackBoxKernel(:eval; native=NativeBinding((q, _) -> (calls[] += 1; (0.0, zero(q)))),
        jax=JAXBinding("target", "value_and_gradient"))
    start = (; position=zeros(2), logdensity=0.0, gradient=zeros(2), step_size=0.4, inverse_mass=ones(2), control=(),
        max_depth=1)
    variates = nuts_variates(1, 1, 1, 2, 1)
    place(x) = x isa AbstractArray ? similar(x) : x isa Union{Tuple,NamedTuple} ? map(place, x) : nothing
    transition = reactive_nuts_method(; value_and_gradient=target, randomness=nuts_randomness(:injected))
    segment = nuts_segment_method(; value_and_gradient=target)
    leaf = nuts_advance_method(; value_and_gradient=target)
    cases = (
        (transition, nuts_inputs, nuts_outputs, reactive_nuts_prototypes(transition; start..., key=map(vec, variates))),
        (segment, nuts_segment_inputs, nuts_segment_outputs, nuts_segment_prototypes(segment; start..., variates,
            adaptation=dual_averaging_state(0.4), n_transitions=1)),
        (leaf, nuts_advance_inputs, nuts_advance_outputs, nuts_advance_prototypes(leaf; start..., variates)))
    for (method, inputs, outputs, values) in cases
        program = resolve_method(method; valid=inputs(method), outputs=outputs(method))
        waiting = filter(n -> startswith(String(n), "pending_"), program.inputs)
        @test !isempty(waiting)
        @test [m.captures[1] for m in eachmatch(r"holds at entry: (.*)", program_text(program))] ==
            ["max_depth in 1:62"; ["size($n, 1) >= max_depth" for n in waiting]]
        given(limit) = map(n -> n === :max_depth ? limit : values[n], program.inputs)
        prepared = prepare_julia(program, values)
        room = map(n -> place(values[n]), program.outputs)
        ways = (args -> run_resolved(program, args...), args -> transition!(prepared, room, nothing; inputs=args))
        for run in ways
            run(given(1))
            calls[] = 0
            for limit in (0, -1, 63)
                @test_throws ArgumentError run(given(limit))
                @test_throws "max_depth must be in 1:62" run(given(limit))
            end
            # The arrays of the waiting subtrees have the one level of the example. A tree on this flat target turns
            # at once, so without the test at entry the larger limit would go unnoticed.
            @test_throws DimensionMismatch run(given(2))
            @test_throws "`max_depth` is 2 in this call, which needs 2 entries in `$(first(waiting))`, and the array has 1. " *
                "The array was made for a smaller `max_depth`. Make a new state, or build again, with the larger one." run(given(2))
            @test calls[] == 0
        end
    end
    # JAX asks a number that it knows while it traces, and the words are the same. A segment and the one-step entry have
    # no JAX module of their own with supplied variates, whose type they leave open, so these two draw from a stream.
    stream = nuts_randomness(:stream)
    segment = nuts_segment_method(; value_and_gradient=target, randomness=stream)
    leaf = nuts_advance_method(; value_and_gradient=target, randomness=stream)
    for (method, inputs, outputs, values) in (first(cases),
            (segment, nuts_segment_inputs, nuts_segment_outputs, nuts_segment_prototypes(segment; start..., chain_key=1,
                adaptation=dual_averaging_state(0.4), n_transitions=1)),
            (leaf, nuts_advance_inputs, nuts_advance_outputs, nuts_advance_prototypes(leaf; start..., chain_key=1)))
        source = jax_source(resolve_method(method; valid=inputs(method), outputs=outputs(method)); prototypes=values)
        @test occursin("if not isinstance(max_depth, jax.core.Tracer) and not 1 <= int(max_depth) <= 62:\n", source)
        @test occursin("raise ValueError(\"max_depth must be in 1:62\")", source)
        for n in filter(n -> startswith(String(n), "pending_"), inputs(method))
            @test occursin("elif int(max_depth) > jnp.shape($n)[0]:\n", source)
            @test occursin("checkify.debug_check(max_depth <= jnp.shape($n)[0], ", source)
        end
    end
end

# On a flat target a chain that starts at rest stays at rest, so every dot
# product of a turn test is exactly zero.
flat(q) = (0.0, zero(q))

@testset "Stan's rule counts a dot product of exactly zero as a turn" begin
    d, max_depth = 2, 3
    draws = (; momentum=zeros(d), forward=Returns(true), leaf=Returns(false), doubling=Returns(true))
    for (rule, against) in ((:dynamichmc, <), (:stan, <=))
        compiled = one_transition(flat, rule, zeros(d), max_depth)
        reference = nuts!(PhasePoint(flat, ones(d), zeros(d), flat(zeros(d))); draws, step_size=0.4, max_depth,
            divergence_threshold=1000.0, against)
        # DynamicHMC fills the tree. Stan stops at the first join.
        @test (compiled.n_states, compiled.depth, compiled.turning) ==
            (rule === :stan ? (1, 1, true) : (2^max_depth - 1, max_depth, false))
        @test (reference.n_states, reference.depth, reference.turning) == (compiled.n_states, compiled.depth, compiled.turning)
    end
    # Where no dot product is exactly zero the two rules make the same draws.
    n = 150
    for (f, step_size, max_depth) in ((gaussian, 0.4, 10), (funnel, 0.4, 6))
        found = agreement(f, 3, step_size, max_depth, n; rule=:stan)
        @test found.same == n
        @test found.stopped_early > 0
    end
    # The segment and the one-leaf entry take the rule, with the tree of `:dynamichmc`.
    target = BlackBoxKernel(:eval; native=NativeBinding((q, _) -> flat(q)))
    @test nuts_segment_method(; value_and_gradient=target, rule=:stan) isa MethodSpec
    @test nuts_advance_method(; value_and_gradient=target, rule=:stan) isa MethodSpec
    @test keys(nuts_advance_state(zeros(d), max_depth; rule=:stan, metric=:diagonal)) ==
        keys(nuts_advance_state(zeros(d), max_depth; rule=:dynamichmc, metric=:diagonal))
    @test_throws ArgumentError reactive_nuts_method(; value_and_gradient=target, rule=:other)
end

# With a momentum, a chain on the flat target keeps the energy of its start, so every state is
# accepted with probability 1. The mean of 1,023 such probabilities, summed as logarithms,
# can round to more than 1 (to 1.0000000000000004 where this was written). DynamicHMC limits
# the rate to 1. BlackJAX returns the quotient, so its side of 1 is not tested.
@testset "the acceptance rate is at most 1 as DynamicHMC and Stan stop" begin
    for rule in (:dynamichmc, :stan, :blackjax)
        out = one_transition(flat, rule, [1.0, -2.0], 10)
        @test (out.n_states, out.depth) == (2^10 - 1, 10)
        @test out.acceptance_rate ≈ 1
        rule === :blackjax || @test out.acceptance_rate <= 1
    end
end

end
