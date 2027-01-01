module WarmupHMCInputs

using Test, Random, ReactiveKernelMethods
using ReactiveKernels: random_fold, random_normals
import ReactiveKernelMethods as RKM
include("warmuphmc_bundle.jl")

@testset "warm-up vectors match their prototype" begin
    for d in (1, 2)
        prototype = warmuphmc_prototype(Float32, d)
        method = warmuphmc_method(; prototype, value_and_gradient=gaussian_target(ScaledGaussian(ones(d))))
        position, inverse_mass = zeros(d), ones(d)
        init(; kwargs...) = warmuphmc_state(method, prototype; key=UInt64(17), position, inverse_mass, kwargs...)
        a, b = init(), init()
        for (field, input) in ((:position, position), (:inverse_mass, inverse_mass), (:control, prototype.control))
            @test read!(a, field) isa Vector{Float32}
            @test read!(a, field) == input
            @test read!(a, field) !== read!(b, field)
            @test read!(a, field) !== prototype[field]
        end
        fill!(position, 2)
        fill!(inverse_mass, 3)
        @test read!(a, :position) == zeros(d)
        @test read!(a, :inverse_mass) == ones(d)

        for bad in ((; position=zeros(d, 1)), (; position=zeros(d+1)),
                (; inverse_mass=ones(d, 1)), (; inverse_mass=ones(d-1)),
                (; inverse_mass=1.0), (; control=[0.4]), (; control=zeros(0, 1)))
            @test_throws DimensionMismatch init(; bad...)
            @test_throws DimensionMismatch warmuphmc_prototype(Float32, d; bad...)
        end
        for x in (0.0, -1.0, NaN, Inf, 1e-100, 1e100)
            @test_throws ArgumentError init(; inverse_mass=fill(x, d))
            @test_throws ArgumentError warmuphmc_prototype(Float32, d; inverse_mass=fill(x, d))
        end
    end
    control = [0.4]
    proto = warmuphmc_prototype(Float64, 3; n_cells=1, control)
    method = warmuphmc_method(; prototype=proto, value_and_gradient=one_cell_target(OneCellFunnel(1.5, 0.5)),
        to_model=one_cell_kernels().map)
    args = (; key=UInt64(17), position=zeros(3), inverse_mass=ones(3))
    state = warmuphmc_state(method, proto; args..., control)
    control[1] = 0.7
    @test read!(state, :control) == proto.control == [0.4]
    @test read!(state, :control) !== proto.control
    @test_throws DimensionMismatch warmuphmc_state(method, proto; args..., control=Float64[])
    @test_throws DimensionMismatch warmuphmc_state(method, proto; args..., control=ones(1,1))
end

@testset "a chain keeps no scratch between rounds" begin
    # What the Python drivers read of a chain, whatever its target: the strings
    # of these tuples, which stand as literals in the drivers.
    literal(file, name) = [m[1] for m in eachmatch(r"\"(\w+)\"",
        match(Regex("^ *$name = \\(([^)]*)\\)", "m"), read(joinpath(@__DIR__, "..", "python", file), String))[1])]
    python_reads = union(literal("rkm_replica_memory.py", "TUNING_FIELDS"), literal("rkm_lanes.py", "small"),
        literal("rkm_lanes.py", "_REPORT"))
    @test ["search_iterations", "trace_count", "evaluations"] ⊆ python_reads
    # The unfinished tree of a NUTS transition, what a half in progress needs, and
    # what the last transition returned.
    tree(p) = union(keys(nuts_advance_state(p.position, p.max_depth; rule=:dynamichmc, metric=:diagonal)),
        (:momentum, :turning, :tree_key, :subtree_key, :choice_key, :forward, :signed_step, :depth, :acceptance_rate))
    target = gaussian_target(ScaledGaussian(ones(2)))
    for halo in (:ring, :online)
        prototype = warmuphmc_prototype(Float64, 2; halo)
        method = warmuphmc_method(; value_and_gradient=target, prototype)
        carried = warmuphmc_carried(method)
        @test keys(prototype) ⊆ carried
        @test (:logdensity, :gradient) ⊆ carried
        @test setdiff(carried, keys(prototype), (:logdensity, :gradient)) ⊆ tree(prototype)
        # A later round of the same transition reads these.
        @test (:left_position, :right_position, :proposal_position, :pending_first, :half_weight) ⊆ carried
        @test [x.name for x in warmuphmc_state_spec(method, prototype)] == collect(String.(carried))
        @test python_reads ⊆ String.(carried)
    end
end

# Up to 0.1.96 the prototype had seven more fields: the halo row and the draw that its rounds stored after every
# evaluation. A method that is built from one keeps them as fields that nothing reads or writes, and its chain is
# that of a method built from this version's prototype. So is a chain of the latter from the older prototype.
@testset "a prototype of 0.1.96 gives the same chain" begin
    prototype = warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
        segment_evaluations=24, segment_length=8)
    pending = (; halo_pending=false, halo_pending_slot=1, halo_pending_q=zeros(2), halo_pending_g=zeros(2),
        draw_pending=false, draw_pending_slot=1, draw_pending_column=zeros(2))
    @test isempty(intersect(keys(prototype), keys(pending)))
    older = merge(prototype, pending)
    build(p) = warmuphmc_method(; prototype=p, value_and_gradient=gaussian_target(ScaledGaussian([1.0, 2.0])))
    method, of_older = build(prototype), build(older)
    carried = warmuphmc_carried(method)
    @test issetequal(setdiff(warmuphmc_carried(of_older), carried), keys(pending))
    function chain(method, prototype)
        state = warmuphmc_state(method, prototype; key=UInt64(17), position=[0.3, -0.4], inverse_mass=ones(2))
        foreach(_ -> run!(state, method.method), 1:3)
        state
    end
    reference, own, mixed = chain(method, prototype), chain(of_older, older), chain(method, older)
    @test read!(reference, :transitions) > 5
    for state in (own, mixed)
        @test isempty(filter(n -> !isequal(read!(state, n), read!(reference, n)), carried))
    end
    @test all(n -> isequal(read!(own, n), pending[n]), keys(pending))
end

# A prototype that adapts its centring takes its frame as one argument, so that
# the frame's leaf score cannot be left out. Every refusal comes before any
# kernel is prepared.
@testset "the centring frame is one argument" begin
    k = one_cell_kernels()
    value_and_gradient = one_cell_target(OneCellFunnel(1.5, 0.5))
    fixed = warmuphmc_prototype(Float64, 3; n_cells=1, control=[0.4])
    adapt = warmuphmc_prototype(Float64, 3; n_cells=1, control=[0.4], centering=:adapt, indices=[1])
    plain = warmuphmc_prototype(Float64, 3)
    build(prototype; arguments...) = warmuphmc_method(; value_and_gradient, prototype, arguments...)
    # A frame without `score` is refused, and the message says what to write.
    @test_throws "`score=nothing` if every block has one cell" build(adapt;
        centering=(; k.map, k.from_model, k.geometry))
    @test_throws "kernel `geometry`" build(adapt; centering=(; k.map, k.from_model, score=nothing))
    @test_throws "kernel or `nothing`" build(adapt; centering=(; k.map, k.from_model, k.geometry, score=1))
    # The four keywords the frame replaced are answered with the new spelling, and each kind of prototype with
    # the call that builds a method for it. A prototype with fixed controls is not shown `centering=k`, which the
    # method refuses for it (the case of `fixed` with `centering=k`, further down in this set).
    for old in (:from_model, :geometry, :level, :score)
        given = NamedTuple{(old,)}((nothing,))
        @test_throws "no longer takes `$old`" build(adapt; to_model=k.map, given...)
        @test_throws "no longer takes `$old`. The prototype's centring is fixed" build(fixed; to_model=k.map, given...)
        @test_throws "the frame's map alone: `warmuphmc_method(; value_and_gradient, prototype, to_model=k.map)`" build(
            fixed; to_model=k.map, given...)
        @test_throws "takes no frame: `warmuphmc_method(; value_and_gradient, prototype)`" build(plain; given...)
    end
    # A prototype that adapts names the backend too, with what the backend needs loaded. A caller who passed
    # `to_model` is told that the frame takes its place: with both, the method answers "leave `to_model` out".
    @test_throws "centering=k, ad_backend)" build(adapt; to_model=k.map, score=nothing)
    @test_throws "one argument, in place of `to_model` too: `warmuphmc_method(" build(adapt;
        to_model=k.map, score=nothing)
    @test_throws "one argument: `warmuphmc_method(" build(adapt; score=nothing)
    @test_throws "`ad_backend=AutoEnzyme()` after `using DifferentiationInterface, Enzyme`" build(adapt; score=nothing)
    @test_throws "as `ad_backend`, as in `ad_backend=AutoEnzyme()`" build(adapt; to_model=k.map)
    @test_throws "`centering=k` in place of `to_model`, with `k` what" build(adapt; to_model=k.map)
    @test_throws "pass its frame as `centering=k`, with `k` what" build(adapt)
    @test_throws "`ad_backend=AutoEnzyme()` after `using DifferentiationInterface, Enzyme`" build(adapt)
    @test_throws "has no keyword `scores`" build(adapt; centering=k, scores=nothing)
    # Each prototype takes its own spelling, and the map has one source.
    @test_throws "pass its frame as `centering=k`" build(adapt; to_model=k.map)
    @test_throws "leave `to_model` out" build(adapt; to_model=k.map, centering=k)
    @test_throws "`to_model=k.map`, and no `centering`" build(fixed; centering=k)
    # A prototype without centring cells is not told `to_model=k.map`: the method takes a map exactly when there
    # are cells. With the frame alone and with the map beside it, the answer shows the call without either.
    neither = "takes neither `centering` nor `to_model`: `warmuphmc_method(; value_and_gradient, prototype)`"
    for given in ((; centering=k), (; centering=k, to_model=k.map))
        @test_throws neither build(plain; given...)
    end
end

function regression(q, control)
    # Intercept and slope with independent standard normal priors and unit noise.
    residual = [0.25, 0.5, 1.0] .- (q[1] .+ [-1, 0, 1] .* q[2])
    -(sum(abs2, residual) + sum(abs2, q)) / 2, [sum(residual), residual[3] - residual[1]] .- q
end

function regression_run(seeds; depth=3, record_leaves=false)
    proto = warmuphmc_prototype(Float64, 2; n_draws=6, stepsize_adaptation_limit=4,
        segment_evaluations=1, max_tree_depth=depth, record_leaves)
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding(regression))
    method = warmuphmc_method(; value_and_gradient=target, prototype=proto)
    states = [warmuphmc_state(method, proto; key=UInt64(seed), position=[0.25, -0.5],
        inverse_mass=ones(2)) for seed in seeds]
    carry = quorum_state(states, method)
    traces = advance_streaming!(carry; stop=c -> c.rounds >= 128)
    carry, traces
end

@testset "warm-up depth is checked before drawing variates" begin
    for depth in (0, -1, 1.0, 1.5, true, 8sizeof(Int) - 1)
        for record_leaves in (false, true)
            @test_throws ArgumentError warmuphmc_prototype(Float64, 2; max_tree_depth=depth, record_leaves)
        end
        rng = Xoshiro(17)
        @test_throws ArgumentError warmuphmc_replay_tapes(rng, Float64, 2, 4; max_tree_depth=depth)
        @test rand(rng) == rand(Xoshiro(17))
    end
    tapes = warmuphmc_replay_tapes(Xoshiro(17), Float64, 2, 4; max_tree_depth=Int32(1))
    @test size.(tapes) == ((5,2), (5,1), (5,1), (5,1), (5,2))
    for record_leaves in (false, true)
        carry, traces = regression_run([17]; depth=1, record_leaves)
        @test carry.finished
        @test size(only(traces)[0]) == (2, 6)
    end
end

@testset "depth-three regression preserves independent chain draws" begin
    single, alone = regression_run([17])
    batch, together = regression_run([17, 29])
    @test single.finished && batch.finished
    @test single.admitted == 1 && batch.admitted == 2
    @test size(alone[1][0]) == (2, 6)
    @test alone[1] == together[1]
    @test together[1] != together[2]
end

# `stepsize_adaptation_limit` at its two smallest values. No transition adapts the step size there: the
# transitions that adapt are those with a number below the limit, and the transition whose number is the
# limit only fixes the step size. Dual averaging has then averaged no step, and its average is `exp(0) = 1`
# whatever the search had found. Up to 0.1.96 a chain read that average, at the end of the transition whose
# number is the limit and at every restart, and went on with a step size of 1. With a limit of 0 it also
# sampled until its first restart at the result of a search that had doubled, which is the first step size
# to fail the search's test.
#
# The rule since is that of WarmupHMC 0.3.61 (`_unadapted_stepsize`, `_settled_stepsize`,
# `_restart_unadapted_stepsize!`): such a chain samples with a step size that passed the test of its
# search, half of the search's result where the search doubled, and searches again after each restart, at
# its current point and under the metric of the restart.
#
# The test of the search is one leapfrog step with the search's momentum: the step size passes where the
# logarithm of the acceptance ratio is above `log_acceptance_threshold`. `trial_ratio` is that step in
# plain Julia, so the test set asks of every step size a chain samples with that it passes there, and that
# twice the step size does not. The momentum is the one the chain drew: the search of a new chain draws
# under the key of step 0, and the search after restart `r` under the key of step `transitions + r`,
# because each such search takes a number of its own between those of the transitions.
#
# The settings make the restarts come early. A tree of depth 3 has at most 7 leaves, so the first
# transition does not end a window of 20 evaluations. A ring of one row holds fewer than two leaves, so
# every window restarts (warmuphmc_rules.jl) and no coordinate's metric is refitted, long before the chain
# has its 1000 draws. The windows are of 20, 40 and 80 evaluations.
#
# Two targets, from a start drawn with unit scale under a unit metric. On the wide one the first trial
# step of 0.1 passes and the search doubles; on the narrow one it fails and the search halves.
#
# The chain calls the point of its start, `observe_chain_start!`, after its first search. A search after a
# restart is no start: the observer below counts the calls and keeps the position of the last one, and
# both stay those of the first search. Its count has to outlive a second call, so its own start stands
# behind a flag, which is `false` in a new state. test/extensions.jl holds the point at the default limit.
#
# The set runs for both kinds of draws, the native keys and a stream (`warmuphmc_randomness(:stream)`). The
# numbers of the steps are the same in both, and so is everything that the set asks of a chain. What differs
# is a chain's key, the key of a step, and how a momentum comes from that key. With a stream the set computes
# them by ReactiveKernels' own draws at their named places, and by no kernel of the package: the key of step
# `number` is the chain's integer with the number folded in, and a momentum is the normal numbers at counter
# 0 under that key with purpose 0 folded in, each divided by the square root of its entry of `inverse_mass`.
RKM.@kernel counts_starts() = begin
    observe_chain_start!(; position) = begin
        if !started
            started = true
            starts = 0
        end
        starts += 1
        start_position = position
    end
end
@testset "adaptation limits of 1 and 0: a chain samples with a step size that passed its search, after a restart too, $draws" for
        draws in (:native, :stream)
    d, stream = 3, draws === :stream
    wide = ScaledGaussian(exp.(range(-1, 1; length=d)))
    narrow = ScaledGaussian(exp.(range(-5, -3; length=d)))
    prototype(limit) = warmuphmc_prototype(Float64, d; segment_evaluations=1, max_tree_depth=3, halo=:ring,
        recording_target=1, n_evaluations=20, stepsize_adaptation_limit=limit, (stream ? (; key=0) : (;))...)
    seed = 7
    start = randn(Xoshiro(seed), d)
    # A chain's key, and the key of its step `number`.
    chain_key = stream ? seed : UInt64(seed)
    step_key(number) = stream ? random_fold(seed, number) : RKM._whmc_transition_key(UInt64(seed), number)
    # One leapfrog step of size `step` from `q` with the momentum `p` under the diagonal `inverse_mass`: the
    # logarithm of its acceptance ratio, the energy before the step minus the energy after it.
    function trial_ratio(g, q, p, inverse_mass, step)
        value, gradient = LDP.logdensity_and_gradient(g, q)
        half = p .+ (step / 2) .* gradient
        moved = q .+ step .* inverse_mass .* half
        moved_value, moved_gradient = LDP.logdensity_and_gradient(g, moved)
        arrived = half .+ (step / 2) .* moved_gradient
        (moved_value - sum(inverse_mass .* abs2.(arrived)) / 2) - (value - sum(inverse_mass .* abs2.(p)) / 2)
    end
    # The momentum of the search that drew under the key of step `number`.
    search_momentum(number, q, inverse_mass) = stream ?
        random_normals(random_fold(step_key(number), 0), 0, d) ./ sqrt.(inverse_mass) :
        first(RKM._nuts_momentum(step_key(number), q, inverse_mass))

    for (g, doubles) in ((wide, true), (narrow, false))
        # One method for both chains: the limit is a setting, which a chain's state takes from its prototype.
        method = warmuphmc_method(; value_and_gradient=gaussian_target(g), prototype=prototype(0),
            observers=(counts_starts,), randomness=warmuphmc_randomness(draws))
        round!(state) = (RKM._run!(state, method.method.body); RKM._between!(state, method); state)
        # Rounds of one evaluation until `reached` holds. The second value says whether the chain had the
        # step size `step` after every one of them.
        function advance!(reached, state, step)
            steady = true
            for _ in 1:5_000
                reached(state) && break
                round!(state)
                steady &= read!(state, :step_size) == step
            end
            reached(state), steady
        end
        # What holds of the step size that a search gave the chain: it is the chain's step size, it passed
        # the search's test at the point and under the metric of the search, twice it did not, and the
        # search went the way that the target makes it go from 0.1.
        function searched!(state, number, q, inverse_mass)
            step = read!(state, :step_size)
            threshold = read!(state, :log_acceptance_threshold)
            p = search_momentum(number, q, inverse_mass)
            # The round of a search also takes its one evaluation, which starts a transition. A transition
            # that ends in that evaluation is a draw where the limit is 0, and the chain then samples.
            kept = read!(state, :draw_index)
            @test kept == 0 || read!(state, :stepsize_adaptation_limit) == 0
            @test read!(state, :phase) == (kept == 0 ? 1 : 3)
            @test read!(state, :initial_step) === step
            @test (read!(state, :da_m), read!(state, :da_t)) === (0, 0.0)
            @test step != 1
            @test trial_ratio(g, q, p, inverse_mass, step) >= threshold
            @test trial_ratio(g, q, p, inverse_mass, 2 * step) <= threshold
            @test (step >= read!(state, :initial_step_size)) == doubles
            step
        end

        for limit in (1, 0)
            state = warmuphmc_state(method, prototype(limit); key=chain_key, position=start, inverse_mass=ones(d))
            @test read!(state, :stepsize_adaptation_limit) == limit
            # A new chain searches at the start of its first round, under the key of step 0.
            @test read!(state, :phase) == 2
            @test read!(state, :starts) == 0
            round!(state)
            step = searched!(state, 0, start, ones(d))
            # That search is the chain's start: the point is called once, with the position the chain starts from.
            @test read!(state, :starts) == 1 && read!(state, :start_position) == start
            # The step sizes of the chain's last two window ends, which the judgment of collapsed step sizes
            # compares. A new chain has no window end.
            window_steps(state) = (read!(state, :window_step), read!(state, :previous_window_step))
            @test all(isnan, window_steps(state))
            for restart in 1:3
                shown = window_steps(state)
                # Up to the restart the chain keeps the step size of its search. With a limit of 1 the first
                # transition of the epoch reads the step size to keep, and no update has run before it.
                reached, steady = advance!(state -> read!(state, :restarts) == restart, state, step)
                @test reached && steady
                @test (read!(state, :da_m), read!(state, :da_t)) === (0, 0.0)
                # The restart leaves the chain to search again at the start of its next round, and the
                # chain starts no transition before.
                @test read!(state, :phase) == 2
                @test !read!(state, :in_transition)
                @test read!(state, :epoch_transitions) == 0
                # The window end of a restart leaves the two step sizes as they are: the step size of that
                # end is the one of the search to come, as WarmupHMC publishes it. Moved up at the window
                # end, both would be the step size before the restart, and the judgment between the two
                # rounds would decide on one step size.
                @test isequal(window_steps(state), shown)
                q, inverse_mass = copy(read!(state, :position)), copy(read!(state, :inverse_mass))
                number = read!(state, :transitions) + restart
                round!(state)
                @test read!(state, :restarts) == restart
                step = searched!(state, number, q, inverse_mass)
                # A search after a restart is no start of the chain, which has moved on from where it started.
                @test q != start
                @test read!(state, :starts) == 1 && read!(state, :start_position) == start
                # The search moves the two up: its own step size, and the one of the window end before.
                @test isequal(window_steps(state), (step, shown[1]))
            end
            # Every transition draws under a key of its own, also after a search that took a number: the
            # transition under way is step `transitions + restarts`.
            @test read!(state, :key) == step_key(read!(state, :transitions) + 3)
        end
    end
end

@testset "exported warm-up loader checks the same vector shapes" begin
    if haskey(ENV, "RK_JAX_PYTHON")
        mktempdir() do directory
            write_gaussian_bundle(directory; dimension=2, max_tree_depth=3)
            python = ENV["RK_JAX_PYTHON"]
            script = joinpath(@__DIR__, "warmuphmc_inputs.py")
            @test success(pipeline(`$python $script $directory`; stdout, stderr))
        end
    else
        @test_skip "set RK_JAX_PYTHON to check the exported warm-up loader"
    end
end

end
