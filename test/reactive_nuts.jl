using LinearAlgebra: Symmetric, dot, isposdef
using Random: Xoshiro
using Test
using ReactiveKernelMethods

_nuts_test_target(f) = BlackBoxKernel(:eval; native=NativeBinding(f),
    jax=JAXBinding("nuts_test_target", "value_and_gradient"))
_nuts_gaussian(q, control) = (-dot(q, q) / 2, -q)
function _nuts_funnel(q, control)
    v, x = q
    precision = exp(-v)
    quadratic = x^2 * precision
    -(v^2 + v + quadratic) / 2, [-v - 0.5 + quadratic / 2, -x * precision]
end

@testset "reactive NUTS interpreter" begin
    for T in (Float32, Float64), rule in (:blackjax, :dynamichmc)
        calls = Ref(0)
        target = _nuts_test_target((q, c) -> (calls[] += 1; _nuts_gaussian(q, c)))
        m = reactive_nuts_method(; value_and_gradient=target, float_type=T, rule,
            randomness=nuts_randomness(:injected), record_leaves=true)
        p, q = T[1, 0.5], T[0, 0]
        key = (p, Bool[true, false, true], zeros(T, 7), zeros(T, 3))
        args = (; key, position=q, control=(), step_size=T(0.125), inverse_mass=ones(T, 2), max_depth=3)
        cold = reactive_nuts_state(m; args...)
        warm = reactive_nuts_state(m; args..., logdensity=zero(T), gradient=-q)
        @test calls[] == 0
        run!(cold, m)
        @test calls[] == 1 + read!(cold, :n_states) == 8
        calls[] = 0
        run!(warm, m)
        @test calls[] == 7
        @test all(n -> isequal(read!(cold, n), read!(warm, n)), nuts_outputs(m))
        @test read!(warm, :acceptance_rate) isa T
        @test read!(warm, :depth) == 3
        @test read!(warm, :num_doublings) == 3
        @test !read!(warm, :turning) && !read!(warm, :diverged)
        rows = read!(warm, :leaf_positions)
        weights = read!(warm, :leaf_weights)
        @test rows[1, :] == q
        @test rows[2, :] == args.step_size * p
        @test rows[3, :] == -args.step_size * p
        @test read!(warm, :leaf_gradients) == -rows
        @test sum(weights) ≈ one(T)
        errors = read!(warm, :energy_errors)
        @test read!(warm, :acceptance_rate) ≈ sum(exp.(min.(zero(T), errors[2:end]))) / 7
        @test read!(warm, :position) == rows[end, :]
        @test read!(warm, :gradient) == -read!(warm, :position)
        @test read!(warm, :logdensity) == first(_nuts_gaussian(read!(warm, :position), ()))
        @test q == zeros(T, 2) && p == T[1, 0.5]
        # A depth limit out of range is refused before the first step, and the state keeps its values.
        last_position = read!(warm, :position)
        for limit in (0, -1, 63)
            assign!(warm, :max_depth, limit)
            calls[] = 0
            @test_throws ArgumentError run!(warm, m)
            @test_throws "max_depth must be in 1:62" run!(warm, m)
            @test calls[] == 0 && read!(warm, :position) == last_position
        end
        # A transition keeps the supplied cache, even if it differs from an
        # oracle recomputation. Reset the previously populated tape.
        assign!(warm, :max_depth, 1)
        assign!(warm, (:position, :logdensity, :gradient), (q, T(7), T[4, 3]))
        # The target's joint result has not been computed for the assigned point.
        @test !Base.isvalid(warm, only(dependencies(m.graph, :logdensity)))
        calls[] = 0
        run!(warm, m)
        @test calls[] == read!(warm, :n_states) == 1
        # The start has the log density 7 that it was given, so the one step loses about 7.
        @test read!(warm, :energy_errors)[2] < -6
        @test all(iszero, read!(warm, :leaf_weights)[3:end])
        @test sum(weights) ≈ one(T)  # a retained tape from the preceding transition
        # A new control drops the cache: the start is evaluated again.
        assign!(warm, (:position, :logdensity, :gradient), (q, T(7), T[4, 3]))
        assign!(warm, :control, ())
        calls[] = 0
        run!(warm, m)
        @test calls[] == 2
        @test abs(read!(warm, :energy_errors)[2]) < 1
    end

    for rule in (:blackjax, :dynamichmc)
        target = _nuts_test_target((q, c) -> (NaN, fill(NaN, length(q))))
        m = reactive_nuts_method(; value_and_gradient=target, rule, record_leaves=true)
        s = reactive_nuts_state(m; position=[1.0], logdensity=-0.5, gradient=[-1.0],
            key=UInt64(1), control=(), step_size=1.0, inverse_mass=[1.0], max_depth=3)
        run!(s, m)
        @test read!(s, :diverged)
        @test read!(s, :n_states) == read!(s, :num_doublings) == 1
        @test read!(s, :depth) == (rule === :blackjax ? 1 : 0)
        @test read!(s, :position) == [1.0]
        @test read!(s, :acceptance_rate) == 0
        @test read!(s, :leaf_weights)[1:2] == [1.0, 0.0]
        @test read!(s, :energy_errors)[1:2] == [0.0, -Inf]
    end
    # Exactly zero endpoint products distinguish the two stopping predicates.
    for rule in (:blackjax, :dynamichmc)
        m = reactive_nuts_method(; value_and_gradient=_nuts_test_target(_nuts_gaussian),
            rule, randomness=nuts_randomness(:injected))
        key = ([0.0], [false, true], zeros(3), zeros(2))
        s = reactive_nuts_state(m; key, position=[0.0], control=(), step_size=0.25,
            inverse_mass=[1.0], max_depth=2)
        run!(s, m)
        @test read!(s, :turning) == (rule === :blackjax)
        @test read!(s, :n_states) == (rule === :blackjax ? 1 : 3)
    end

    # With the divergence threshold disabled, an entire valid subtree can have
    # zero density. Its conditional log normalization is -Inf and its mass is 0.
    target = _nuts_test_target((q, _) -> (-Inf, zeros(length(q))))
    m = reactive_nuts_method(; value_and_gradient=target, record_leaves=true,
        randomness=nuts_randomness(:injected))
    key = ([1.0], [true, true], fill(0.5, 3), fill(0.5, 2))
    s = reactive_nuts_state(m; key, position=[0.0], logdensity=0.0, gradient=[0.0],
        control=(), step_size=0.25, inverse_mass=[1.0], max_depth=2, divergence_threshold=Inf)
    run!(s, m)
    @test read!(s, :n_states) == 3
    @test read!(s, :depth) == 2
    @test read!(s, :leaf_weights) == [1.0, 0.0, 0.0, 0.0]

end

@testset "a depth limit above the levels that a state has arrays for" begin
    for rule in (:stan, :dynamichmc, :blackjax)
        calls = Ref(0)
        target = _nuts_test_target((q, c) -> (calls[] += 1; _nuts_gaussian(q, c)))
        m = reactive_nuts_method(; value_and_gradient=target, rule)
        at(depth) = reactive_nuts_state(m; key=UInt64(3), position=[0.3, -0.2], control=(), step_size=0.02,
            inverse_mass=ones(2), max_depth=depth)
        names = filter(n -> startswith(String(n), "pending_"), nuts_inputs(m))
        @test !isempty(names)
        s = at(3)
        assign!(s, :max_depth, 6)
        calls[] = 0
        @test_throws DimensionMismatch run!(s, m)
        @test_throws "`max_depth` is 6 in this call, which needs 6 entries in `$(first(names))`, and the array has 3" run!(s, m)
        @test_throws "write the larger arrays first and `max_depth` after them" run!(s, m)
        @test calls[] == 0 && read!(s, :position) == [0.3, -0.2]
        # A smaller limit fits, and so does the larger one with the larger arrays.
        assign!(s, :max_depth, 2)
        run!(s, m)
        @test read!(s, :depth) == 2
        s, fresh = at(3), at(6)
        foreach(n -> assign!(s, n, read!(fresh, n)), names)
        assign!(s, :max_depth, 6)
        run!(s, m)
        run!(fresh, m)
        @test read!(s, :depth) == read!(fresh, :depth) > 3
        @test read!(s, :position) == read!(fresh, :position)
    end
end

@testset "a dense metric that is not symmetric is refused as such" begin
    m = reactive_nuts_method(; value_and_gradient=_nuts_test_target(_nuts_gaussian), metric=:dense)
    start(mass) = reactive_nuts_prototypes(m; key=UInt64(1), position=zeros(2), control=(), step_size=0.25,
        inverse_mass=mass, max_depth=2)
    # What a product `L * L'` can be: symmetric but for the last digit of one entry.
    rounded = [1.0 0.5; nextfloat(0.5) 1.0]
    @test isposdef(Symmetric(rounded))
    @test_throws ArgumentError start(rounded)
    for said in ("inverse_mass must be symmetric", "`Symmetric(M)`", "`Symmetric(M, :L)`",
            "inverse_mass[2, 1] is 0.5000000000000001 and inverse_mass[1, 2] is 0.5")
        @test_throws said start(rounded)
    end
    # The ways out that the refusal names, each with its half of the matrix.
    @test start(Symmetric(rounded)).inverse_mass == [1.0 0.5; 0.5 1.0]
    @test start(Symmetric(rounded, :L)).inverse_mass == [1.0 nextfloat(0.5); nextfloat(0.5) 1.0]
    for mass in ([1.0 2.0; 2.0 1.0], [1.0 NaN; NaN 1.0], [1.0 Inf; 0.0 1.0])
        @test_throws "inverse_mass must be positive definite" start(mass)
    end
end

@testset "a known gradient that is the target's own array" begin
    # The target fills and returns one gradient array at every call, and the caller hands that array to the
    # state as the known gradient of the start. The state keeps its own copy of it.
    buffer = zeros(2)
    joint(q, control) = (buffer .= .-q; (-dot(q, q) / 2, buffer))
    m = reactive_nuts_method(; value_and_gradient=_nuts_test_target(joint), rule=:dynamichmc)
    q = [0.3, -0.2]
    args = (; key=UInt64(17), position=q, control=(), step_size=0.25, inverse_mass=ones(2), max_depth=5)
    logdensity, gradient = joint(q, ())
    @test gradient === buffer
    given = reactive_nuts_state(m; args..., logdensity, gradient)
    copied = reactive_nuts_state(m; args..., logdensity, gradient=copy(gradient))
    # The target's next call fills its array, as its call at the first leaf of the tree does.
    joint([2.0, 2.0], ())
    @test read!(given, :gradient) == -q
    run!(given, m)
    run!(copied, m)
    @test all(n -> isequal(read!(given, n), read!(copied, n)), nuts_outputs(m))
end

# In the funnel, v and x*exp(-v/2) are independent standard normals. Checking
# both scales and their mixed moment exercises the conditional distribution.
@testset "Gaussian and funnel moments through the interpreter" begin
    for (rule, metric, oracle, step) in ((:blackjax, :dense, _nuts_gaussian, 0.45),
            (:dynamichmc, :diagonal, _nuts_funnel, 0.35))
        target = _nuts_test_target(oracle)
        m = reactive_nuts_method(; value_and_gradient=target, rule, metric)
        rng = Xoshiro(0x5473)
        mass = metric === :dense ? [1.0 0.3; 0.3 0.8] : ones(2)
        s = reactive_nuts_state(m; key=rand(rng, UInt64), position=zeros(2), control=(),
            step_size=step, inverse_mass=mass, max_depth=5)
        moments = zeros(5)
        warmup, retained = 200, 1800
        for i in 1:(warmup + retained)
            assign!(s, :key, rand(rng, UInt64))
            run!(s, m)
            if i > warmup
                v, x = read!(s, :position)
                z = oracle === _nuts_funnel ? x * exp(-v / 2) : x
                moments .+= (v, z, v^2, z^2, v*z)
            end
        end
        moments ./= retained
        @test maximum(abs, moments[[1, 2, 5]]) < 0.13
        @test maximum(abs, moments[3:4] .- 1) < 0.16
        @info "NUTS interpreter moments" rule retained means=Tuple(moments[1:2]) second_moments=Tuple(moments[3:4]) cross_moment=moments[5]
    end
end
