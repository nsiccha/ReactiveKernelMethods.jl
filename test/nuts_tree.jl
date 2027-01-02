# The NUTS tree that a state of an author's own holds (src/nuts_tree.jl,
# src/kernel_configured.jl). Runs in the suite (runtests.jl) and alone:
#
#     julia --project test/nuts_tree.jl
#
# With RK_JAX_PYTHON set to a Python that has JAX, the emitted modules are also
# run there.
module HeldNUTSTree
using LinearAlgebra: Diagonal, Symmetric, dot
using Random: Xoshiro
using Test
using ReactiveKernelMethods, ReactiveKernelsJAX
using ReactiveKernelMethods: @kernel, compile_state_transition, nuts_tree
include("portable_gaussian.jl")

# The text of the manual page "Adding code to a sampler".
@kernel scaled_nuts(z, scales, trajectories, visited; step_size, max_depth, key, window) = begin
    tree = nuts(z; step_size, max_depth, key, observe_leaf! = see!)
    see!(; z, energy_error) = begin
        visited += 1
    end
    step!() = begin
        step!(tree)
        states = tree.n_states
        trajectories += 1
        if trajectories == window
            z.inverse_mass = scales .* scales
            trajectories = 0
        end
    end
end

# The tree alone, and every value that it gives to its holder.
@kernel returns_all(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        position, logdensity, gradient, energy = tree.position, tree.logdensity, tree.gradient, tree.energy
        momentum0, n_states, depth = tree.momentum0, tree.n_states, tree.depth
        num_doublings, diverged, turning = tree.num_doublings, tree.diverged, tree.turning
        acceptance_rate = tree.acceptance_rate
        left_position, left_momentum = tree.left_position, tree.left_momentum
        left_logdensity, left_gradient = tree.left_logdensity, tree.left_gradient
        right_position, right_momentum = tree.right_position, tree.right_momentum
        right_logdensity, right_gradient = tree.right_logdensity, tree.right_gradient
    end
end

const RULES, METRICS = (:dynamichmc, :stan, :blackjax), (:diagonal, :dense)
const POSITION, PRECISION = [0.3, -0.2, 0.5], [1.0, 0.25, 4.0]
mass(metric, scales=ones(3)) = metric === :dense ? Matrix(Diagonal(scales)) + 0.1 * [i != j for i in 1:3, j in 1:3] : scales
gaussian_unit(q, control) = (-dot(q, q) / 2, -q)      # a target that reads no control
phase(metric; more...) = (; position=POSITION, inverse_mass=mass(metric), control=PRECISION, more...)
tree(rule, metric; more...) = nuts_tree(; value_and_gradient=TARGET, rule, metric, more...)
given(out, names) = NamedTuple{names}(map(n -> getproperty(out, n), names))
# A compiled program against the interpreter. Both make the same trajectory, and a log density can differ in its last digit:
# the program's `dot` rounds each product and its sum once, and that of BLAS does so on some processors only.
agree(a, b) = a isa Union{AbstractFloat,AbstractArray{<:AbstractFloat}} ? isapprox(a, b; rtol=1e-12) : a == b
agree(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && all(map(agree, values(a), values(b)))

# The same transition by the package's own method.
function by_itself(method, z, key; step_size, max_depth, threshold=1000)
    state = reactive_nuts_state(method; key, z.position, z.control, step_size, z.inverse_mass, max_depth,
        divergence_threshold=threshold)
    run!(state, method)
    NamedTuple{nuts_outputs(method)}(map(n -> copy(read!(state, n)), nuts_outputs(method)))
end

@testset "a held tree makes the transition of reactive_nuts_method" begin
    @testset "$rule with a $metric metric" for rule in RULES, metric in METRICS
        plain = reactive_nuts_method(; value_and_gradient=TARGET, rule, metric)
        names = nuts_outputs(plain)
        settings = (; step_size=0.3, max_depth=5)
        z = phase(metric)
        method = compile_state_transition(returns_all, :step!, (; z, settings..., key=UInt64(1));
            bindings=(; nuts=tree(rule, metric)), outputs=(:z, names...))
        compiled = prepare_julia(method)
        # Ordinary trees, one that reaches the depth limit and one that diverges.
        for (key, step_size) in ((1, 0.3), (2, 0.9), (3, 0.01), (4, 60.0))
            wanted = by_itself(plain, z, UInt64(key); step_size, max_depth=5)
            seen = run!(method; key=UInt64(key), step_size)
            @test given(seen, names) == wanted
            @test seen.z == (; wanted.position, z.inverse_mass, z.control)
            @test agree(given(transition!(compiled; key=UInt64(key), step_size), names), wanted)
        end
        @test by_itself(plain, z, UInt64(4); step_size=60.0, max_depth=5).diverged
    end
end

@testset "a held tree computes in its float type ($rule)" for rule in RULES
    T = Float32
    z, scales = (; position=T.(POSITION), inverse_mass=ones(T, 3)), T[1.5, 0.7, 0.4]
    settings = (; step_size=T(0.3), max_depth=5)
    method = compile_state_transition(scaled_nuts, :step!,
        (; z, scales, trajectories=0, visited=0, settings..., key=UInt64(1), window=1);
        bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit, rule, float_type=T)), outputs=(:z, :states))
    wanted = by_itself(reactive_nuts_method(; value_and_gradient=gaussian_unit, rule, float_type=T),
        (; z..., control=nothing), UInt64(1); settings..., threshold=T(1000))
    # `===` on the elements holds the type as well as the value.
    out = transition!(prepare_julia(method))
    @test all(map(===, out.z.position, wanted.position)) && all(map(===, out.z.inverse_mass, scales .* scales))
    @test out == run!(method) && out.states == wanted.n_states
end

# `visited` counts over all transitions, `states` those of the last one.
@testset "a metric assigned after a window serves the next transition" begin
    @testset "$rule with a $metric metric" for rule in RULES, metric in METRICS
        plain = reactive_nuts_method(; value_and_gradient=TARGET, rule, metric)
        scales = sqrt.(mass(metric, [1.5, 0.7, 0.4]))
        settings = (; step_size=0.4, max_depth=5)
        # With the density and the gradient that belong to the position, and without them.
        logdensity, gradient = gaussian(POSITION, PRECISION)
        @testset "$(keys(z))" for z in (phase(metric), phase(metric; logdensity, gradient))
            method = compile_state_transition(scaled_nuts, :step!,
                (; z, scales, trajectories=0, visited=0, settings..., key=UInt64(1), window=2);
                bindings=(; nuts=tree(rule, metric)), outputs=(:z, :trajectories, :visited, :states))
            compiled = prepare_julia(method)
            for step in (values -> run!(method; values...), values -> transition!(compiled; values...))
                carried, alone = (; z, trajectories=0, visited=0), phase(metric)
                leaves = 0
                for i in 1:5
                    key = UInt64(40 + i)
                    out = step((; carried..., key))
                    wanted = by_itself(plain, alone, key; settings...)
                    leaves += wanted.n_states
                    alone = merge(alone, (; position=wanted.position,
                        inverse_mass=iseven(i) ? scales .* scales : alone.inverse_mass))
                    @test (out.z.position, out.z.inverse_mass) == (alone.position, alone.inverse_mass)
                    @test keys(out.z) == keys(z)
                    haskey(z, :gradient) &&
                        @test agree(out.z.logdensity, wanted.logdensity) && out.z.gradient == wanted.gradient
                    @test (out.trajectories, out.visited, out.states) == (i % 2, leaves, wanted.n_states)
                    carried = deepcopy((; out.z, out.trajectories, out.visited))
                end
            end
        end
    end
end

@testset "a transition from a known density does not ask for it again" begin
    calls = Ref(0)
    counted(q, control) = (calls[] += 1; gaussian(q, control))
    logdensity, gradient = gaussian(POSITION, PRECISION)
    for (more, first_state) in (((;), 1), ((; logdensity, gradient), 0))
        method = compile_state_transition(returns_all, :step!,
            (; z=phase(:diagonal; more...), step_size=0.3, max_depth=5, key=UInt64(1));
            bindings=(; nuts=nuts_tree(; value_and_gradient=counted)), outputs=(:n_states,))
        compiled = prepare_julia(method)
        for step in (() -> run!(method), () -> transition!(compiled))
            calls[] = 0
            out = step()
            @test calls[] == out.n_states + first_state
        end
    end
end

# A listener takes what an observer takes. Both keep the same three values.
@kernel leaf_facts() = begin
    observe_initial!(; z) = begin
        first_energy, worst, last_index, density = z.energy, zero(z.energy), 0, zero(z.energy)
    end
    observe_leaf!(; z, energy_error, index) = begin
        worst = min(worst, energy_error)
        last_index = index
        density += z.logdensity
    end
end
@kernel tells_facts(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key, observe_initial! = start!, observe_leaf! = see!)
    start!(; z) = begin
        first_energy, worst, last_index, density = z.energy, zero(z.energy), 0, zero(z.energy)
    end
    see!(; z, energy_error, index) = begin
        worst = min(worst, energy_error)
        last_index = index
        density += z.logdensity
    end
    step!() = begin
        step!(tree)
    end
end
@testset "a holder's listener hears what an observer hears ($rule)" for rule in RULES
    facts = (:first_energy, :worst, :last_index, :density)
    watched = reactive_nuts_method(; value_and_gradient=TARGET, rule, observers=(leaf_facts,))
    z = phase(:diagonal)
    method = compile_state_transition(tells_facts, :step!, (; z, step_size=0.5, max_depth=5, key=UInt64(1));
        bindings=(; nuts=tree(rule, :diagonal)), outputs=facts)
    for (key, step_size) in ((8, 0.5), (9, 60.0))
        state = reactive_nuts_state(watched; key=UInt64(key), z.position, z.control, step_size, z.inverse_mass, max_depth=5)
        run!(state, watched)
        @test values(given(run!(method; key=UInt64(key), step_size), facts)) == map(n -> read!(state, n), facts)
    end
end

# Two trees of one state, each with its own rule, metric, limits and threshold. One has no listener.
@kernel two_trees(a, b, seen; step_size, max_depth, key, small_step, few, threshold, second_key) = begin
    here = stan(a; step_size, max_depth, key, observe_leaf! = see!)
    there = jax(b; step_size=small_step, max_depth=few, key=second_key, divergence_threshold=threshold)
    see!(; energy_error) = begin
        seen += 1
    end
    step!() = begin
        step!(here)
        step!(there)
        states, others, stopped = here.n_states, there.n_states, there.diverged
    end
end
# Two trees that move one phase point in turn.
@kernel in_turn(z; step_size, max_depth, key, small_step, second_key) = begin
    coarse = stan(z; step_size, max_depth, key)
    fine = jax(z; step_size=small_step, max_depth, key=second_key)
    step!() = begin
        step!(coarse)
        middle = coarse.position
        step!(fine)
    end
end
@testset "two trees keep their settings apart" begin
    stan, jax = tree(:stan, :diagonal), tree(:blackjax, :dense)
    first_alone = reactive_nuts_method(; value_and_gradient=TARGET, rule=:stan)
    second_alone = reactive_nuts_method(; value_and_gradient=TARGET, rule=:blackjax, metric=:dense)
    a, b = phase(:diagonal), (; position=[0.1, 0.4], inverse_mass=[1.0 0.2; 0.2 0.5], control=[1.0, 3.0])
    method = compile_state_transition(two_trees, :step!, (; a, b, seen=0, step_size=0.3, max_depth=5, key=UInt64(1),
            small_step=0.2, few=2, threshold=1000.0, second_key=UInt64(2));
        bindings=(; stan, jax), outputs=(:a, :b, :seen, :states, :others, :stopped))
    for threshold in (1000.0, 1e-6)
        out = run!(method; threshold)
        one = by_itself(first_alone, a, UInt64(1); step_size=0.3, max_depth=5)
        two = by_itself(second_alone, b, UInt64(2); step_size=0.2, max_depth=2, threshold)
        @test (out.a.position, out.b.position) == (one.position, two.position)
        @test (out.seen, out.states, out.others, out.stopped) == (one.n_states, one.n_states, two.n_states, two.diverged)
    end
    z = phase(:diagonal)
    both = compile_state_transition(in_turn, :step!, (; z, step_size=0.3, max_depth=5, key=UInt64(1), small_step=0.2,
        second_key=UInt64(2)); bindings=(; stan, jax=tree(:blackjax, :diagonal)), outputs=(:z, :middle))
    out = run!(both)
    one = by_itself(first_alone, z, UInt64(1); step_size=0.3, max_depth=5)
    two = by_itself(reactive_nuts_method(; value_and_gradient=TARGET, rule=:blackjax), merge(z, (; one.position)),
        UInt64(2); step_size=0.2, max_depth=5)
    @test (out.middle, out.z.position) == (one.position, two.position)
    # One phase point has one target.
    @test_throws "were made with other targets, metrics or float types" compile_state_transition(in_turn, :step!,
        (; z, step_size=0.3, max_depth=5, key=UInt64(1), small_step=0.2, second_key=UInt64(2));
        bindings=(; stan, jax=nuts_tree(; value_and_gradient=gaussian)), outputs=(:z,))
end

# A phase point that the holder joins from its own inputs, and a holder that another state holds.
@kernel joins_a_point(position, scales; step_size, max_depth, key) = begin
    point = (; position, inverse_mass=scales)
    tree = nuts(point; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        scales = 2 .* scales
    end
end
@kernel counts_states(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    count!() = begin
        step!(tree)
        states = tree.n_states
    end
end
@kernel holds_the_holder(z; step_size, max_depth, key) = begin
    part = counts_states(z; step_size, max_depth, key)
    step!() = begin
        count!(part)
        states = part.states
    end
end
@testset "a joined phase point, and a holder that is held" begin
    settings = (; step_size=0.3, max_depth=5, key=UInt64(1))
    nuts = nuts_tree(; value_and_gradient=gaussian_unit)
    z = (; position=POSITION, inverse_mass=ones(3))
    wanted = by_itself(reactive_nuts_method(; value_and_gradient=gaussian_unit), (; z..., control=nothing), UInt64(1);
        step_size=0.3, max_depth=5)
    joined = compile_state_transition(joins_a_point, :step!, (; position=POSITION, scales=ones(3), settings...);
        bindings=(; nuts), outputs=(:position, :scales))
    @test run!(joined) == transition!(prepare_julia(joined)) == (; wanted.position, scales=2 * ones(3))
    held = compile_state_transition(holds_the_holder, :step!, (; z, settings...); bindings=(; nuts), outputs=(:z, :states))
    @test run!(held) == transition!(prepare_julia(held)) ==
        (; z=(; wanted.position, z.inverse_mass), states=wanted.n_states)
end

@kernel reads_inside(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        waiting = tree.pending
    end
end
@kernel assigns_inside(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        tree.n_states = 0
    end
end
@kernel calls_inside(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        begin_transition!(tree)
    end
end
@kernel moves_the_metric(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key, observe_leaf! = see!)
    see!(; energy_error) = begin
        z.inverse_mass = 2 .* z.inverse_mass
    end
    step!() = begin
        step!(tree)
    end
end
# A listener that writes no value of the transition itself, but one from which an equation computes such a value.
@kernel moves_the_step(z, log_step; max_depth, key) = begin
    step_size = exp(log_step)
    tree = nuts(z; step_size, max_depth, key, observe_leaf! = see!)
    see!(; energy_error) = begin
        log_step -= 0.1
    end
    step!() = begin
        step!(tree)
    end
end
@kernel moves_the_scales(position, scales; step_size, max_depth, key) = begin
    variances = scales .* scales
    inverse_mass = 2 .* variances
    point = (; position, inverse_mass)
    tree = nuts(point; step_size, max_depth, key, observe_leaf! = see!)
    see!(; energy_error) = begin
        scales = 1.1 .* scales
    end
    step!() = begin
        step!(tree)
    end
end
# The same equation, a listener that counts, and a new step size after the transition.
@kernel counts_beside(z, log_step, seen; max_depth, key) = begin
    step_size = exp(log_step)
    tree = nuts(z; step_size, max_depth, key, observe_leaf! = see!)
    see!(; energy_error) = begin
        seen += 1
    end
    step!() = begin
        step!(tree)
        log_step -= 0.1
    end
end
@kernel holds_a_counter(n) = begin
    count!() = begin
        n += 1
    end
end
@testset "a listener reaches the transition through no equation" begin
    settings = (; max_depth=5, key=UInt64(1))
    build(text, inputs, outputs) = compile_state_transition(text, :step!, (; inputs..., settings...);
        bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit)), outputs)
    z = (; position=POSITION, inverse_mass=ones(3))
    # The refusal names what the listener writes, and what the transition reads of it.
    @test_throws("writes `log_step`, from which an equation computes `step_size`",
        build(moves_the_step, (; z, log_step=-1.0), (:z,)))
    @test_throws("writes `scales`, from which an equation computes `inverse_mass`",
        build(moves_the_scales, (; position=POSITION, scales=ones(3), step_size=0.3), (:position,)))
    beside = build(counts_beside, (; z, log_step=log(0.3), seen=0), (:z, :log_step, :seen))
    wanted = by_itself(reactive_nuts_method(; value_and_gradient=gaussian_unit), (; z..., control=nothing), UInt64(1);
        step_size=exp(log(0.3)), max_depth=5)
    @test run!(beside) == (; z=(; wanted.position, z.inverse_mass), log_step=log(0.3) - 0.1, seen=wanted.n_states)
end

# A depth limit that the holder's text names, one from `constants`, and one that an equation computes.
@kernel names_the_depth(z; step_size, key) = begin
    deep = 3
    tree = nuts(z; step_size, max_depth=deep, key)
    step!() = begin
        step!(tree)
        states = tree.n_states
    end
end
@kernel names_no_depth(z; step_size, key) = begin
    deep = 0
    tree = nuts(z; step_size, max_depth=deep, key)
    step!() = begin
        step!(tree)
        states = tree.n_states
    end
end
@kernel takes_the_depth(z; step_size, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        states = tree.n_states
    end
end
@kernel computes_the_depth(z, half; step_size, key) = begin
    deep = 2 * half
    tree = nuts(z; step_size, max_depth=deep, key)
    step!() = begin
        step!(tree)
        states = tree.n_states
    end
end
@testset "a depth limit that is known when the method is built" begin
    z = (; position=POSITION, inverse_mass=ones(3))
    build(text; more...) = compile_state_transition(text, :step!, (; z, step_size=0.01, key=UInt64(1));
        bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit)), outputs=(:z, :states), more...)
    # So small a step reaches the limit.
    wanted = by_itself(reactive_nuts_method(; value_and_gradient=gaussian_unit), (; z..., control=nothing), UInt64(1);
        step_size=0.01, max_depth=3)
    @test wanted.n_states == 7
    for method in (build(names_the_depth), build(takes_the_depth; constants=(; max_depth=3)))
        @test run!(method) == transition!(prepare_julia(method)) == (; z=(; wanted.position, z.inverse_mass), states=7)
    end
    @test_throws "`tree.max_depth` must be in 1:62, and the text gives it 0" build(names_no_depth)
    @test_throws "`tree.max_depth` must be in 1:62, and `constants` gives it 0" build(takes_the_depth;
        constants=(; max_depth=0))
    # Each rule keeps an array with an entry for each depth, whose length the build has to know.
    for rule in RULES
        @test_throws "the build has no number of entries for this array" compile_state_transition(computes_the_depth,
            :step!, (; z, half=1, step_size=0.01, key=UInt64(1)); outputs=(:states,),
            bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit, rule)))
    end
end

# Values of the holder under names that the build could give to a function of the tree or to a value of its phase point.
@kernel takes_a_target(z, tree_target; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        off = tree.acceptance_rate - tree_target
    end
end
@kernel keeps_a_target(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        tree_target = tree.acceptance_rate
        z_velocity = 2 * tree_target
        tree_depth = 10 * tree.depth
        tree_left_position = 10 .* tree.left_position
        depth, left = tree.depth, tree.left_position
    end
end
@kernel holds_the_target(z; step_size, max_depth, key) = begin
    part = keeps_a_target(z; step_size, max_depth, key)
    step!() = begin
        step!(part)
        rate = part.tree_target
    end
end
@testset "the holder's names stay its own" begin
    z, settings = (; position=POSITION, inverse_mass=ones(3)), (; step_size=0.9, max_depth=5, key=UInt64(1))
    build(text, more, outputs) = compile_state_transition(text, :step!, (; z, more..., settings...);
        bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit)), outputs)
    wanted = by_itself(reactive_nuts_method(; value_and_gradient=gaussian_unit), (; z..., control=nothing), UInt64(1);
        step_size=0.9, max_depth=5)
    rate, moved = wanted.acceptance_rate, (; wanted.position, z.inverse_mass)
    for (method, out) in (
            build(takes_a_target, (; tree_target=0.8), (:z, :off, :tree_target)) =>
                (; z=moved, off=rate - 0.8, tree_target=0.8),
            build(keeps_a_target, (;), (:z, :tree_target, :z_velocity, :tree_depth, :tree_left_position, :depth, :left)) =>
                (; z=moved, tree_target=rate, z_velocity=2 * rate, tree_depth=10 * wanted.depth,
                    tree_left_position=10 .* wanted.left_position, wanted.depth, left=wanted.left_position),
            build(holds_the_target, (;), (:z, :rate)) => (; z=moved, rate))
        @test run!(method) == transition!(prepare_julia(method)) == out
    end
    # A field that the phase point does not know comes back as it was.
    weighed = compile_state_transition(returns_all, :step!, (; z=(; z..., weight=2.5), settings...);
        bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit)), outputs=(:z,))
    @test run!(weighed).z == (; moved..., weight=2.5)
    # One that follows from the momentum has no value to come in with.
    for more in ((; energy=1.0), (; velocity=ones(3)))
        @test_throws "`$(only(keys(more)))` of the phase point follows from the momentum" compile_state_transition(
            returns_all, :step!, (; z=(; z..., more...), settings...);
            bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit)), outputs=(:z,))
    end
end

struct AnotherRule <: NUTSRule end
@testset "what a held tree refuses" begin
    settings = (; step_size=0.3, max_depth=5, key=UInt64(1))
    build(text, z=phase(:diagonal); nuts=tree(:stan, :diagonal), outputs=(:z,), more...) =
        compile_state_transition(text, :step!, (; z, settings..., more...); bindings=(; nuts), outputs)
    @test_throws "`tree.pending` is no value that `nuts_tree(...)` gives" build(reads_inside)
    @test_throws "`tree.n_states` is a value that `nuts_tree(...)` gives to read" build(assigns_inside)
    @test_throws "has no update `begin_transition!`" build(calls_inside)
    @test_throws "listens at the point `observe_leaf!`, inside a transition, and writes" build(moves_the_metric)
    # A state by itself is no binding, as before.
    @test_throws "`bindings` gives `nuts` a state" build(returns_all; nuts=holds_a_counter)
    @test_throws "has no `inverse_mass`" build(returns_all, (; position=POSITION))
    @test_throws "made for a matrix of Float64" build(returns_all; nuts=tree(:stan, :dense))
    @test_throws "made for a vector of Float32" build(returns_all; nuts=tree(:stan, :diagonal; float_type=Float32))
    @test_throws DimensionMismatch build(returns_all, (; position=POSITION, inverse_mass=ones(2)))
    @test_throws "is a rule type of another package" tree(AnotherRule(), :diagonal)
    @test_throws "takes a key for each transition" tree(:stan, :diagonal; randomness=nuts_randomness(:stream))
    @test_throws "does not take `metric=:lowrank` yet" tree(:stan, :lowrank)
    @test_throws "unknown metric" tree(:stan, :round)
    method = build(returns_all)
    @test_throws "max_depth must be in" run!(method; max_depth=0)
end

# The variates of a transition as its key, so that JAX and Julia compute from the same numbers.
function variates(seed, depth)
    rng = Xoshiro(seed)
    (randn(rng, 3), rand(rng, Bool, depth), rand(rng, 2^depth - 1), rand(rng, depth))
end
literal(x::Bool) = x ? "True" : "False"
literal(x::Integer) = "np.int64($x)"
literal(x::AbstractFloat) = "np.float64($(repr(Float64(x))))"
literal(x::AbstractVector) = "np.array([$(join(map(literal, x), ", "))])"
literal(x::AbstractMatrix) = "np.array([$(join(map(literal, eachrow(x)), ", "))])"
literal(x::Union{Tuple,NamedTuple}) = "($(join(map(literal, values(x)), ", ")),)"
returned(x) = literal(x)
returned(x::NamedTuple) = "{$(join(("\"$k\": $(returned(v))" for (k, v) in pairs(x)), ", "))}"
@testset "the emitted JAX module of a holder gives its values" begin
    depth, cases = 4, Any[]
    for rule in RULES, metric in METRICS
        z = phase(metric)
        inputs = (; z, scales=sqrt.(mass(metric, [1.5, 0.7, 0.4])), trajectories=0, visited=0, step_size=0.4,
            max_depth=depth, key=variates(1, depth), window=1)
        method = compile_state_transition(scaled_nuts, :step!, inputs; outputs=(:z, :trajectories, :visited, :states),
            bindings=(; nuts=tree(rule, metric; randomness=nuts_randomness(:injected_graph))))
        push!(cases, ("$(rule)_$metric", method, deepcopy(run!(method))))
        # The default draws are functions of a JAX module of the package.
        native = compile_state_transition(scaled_nuts, :step!, merge(inputs, (; key=UInt64(1)));
            outputs=(:z, :states), bindings=(; nuts=tree(rule, metric)))
        @test occursin("def ", jax_source(native))
    end
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted modules"
    else
        mktempdir() do dir
            open(joinpath(dir, "cases.py"), "w") do io
                println(io, "import numpy as np\nCASES = [")
                for (name, method, out) in cases
                    write(joinpath(dir, "case_$name.py"), jax_source(method))
                    results = join(map(returned, values(out)), ", ")
                    println(io, "    (\"$name\", ", literal(method.inputs), ", (", results, "), ()),")
                end
                println(io, "]")
            end
            # The runner of update_syntax.jl: each module under jit, against the values given here.
            @test success(pipeline(`$python $(joinpath(@__DIR__, "update_syntax.py")) $dir`; stdout, stderr))
        end
    end
end

end
