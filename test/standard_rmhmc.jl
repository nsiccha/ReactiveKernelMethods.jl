module TestRiemannianHMC
using Test, LinearAlgebra, Random, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
include("riemannian_fixture.jl")

same_bits(x, y) = x === y
same_bits(x::AbstractArray, y::AbstractArray) =
    eltype(x) === eltype(y) && axes(x) == axes(y) && all(i -> x[i] === y[i], eachindex(x, y))

density(q, c) = (-dot(q,q)/2, -q)

# G = I + q*q' is everywhere SPD, has nonzero off-diagonal entries and
# Derivative[:, :, k] = eₖ q' + q eₖ'.
function metric(q, c)
    Iq = Matrix{eltype(q)}(I, length(q), length(q))
    Iq + q*q', cat((Iq[:,k]*q' + q*Iq[:,k]' for k in eachindex(q))...; dims=3)
end

# Independent Hamiltonian for this rank-one update, via the matrix determinant
# lemma and Sherman–Morrison. The reference differentiates this expression,
# then solves the implicit equations by Newton's method.
function ham(q,p)
    t = 1 + dot(q,q)
    (dot(q,q) + log(t) + dot(p,p) - dot(q,p)^2/t)/2
end
function numerical_gradient(f,x)
    δ = 1e-5
    [(f(x+e*δ)-f(x-e*δ))/(2δ) for e in eachcol(Matrix(1.0I,length(x),length(x)))]
end
function root(f,x)
    δ = 1e-5
    directions = eachcol(Matrix(1.0I,length(x),length(x)))
    for _ in 1:12
        r = f(x)
        maximum(abs,r) < 1e-11 && break
        jac = hcat(((f(x+e*δ)-f(x-e*δ))/(2δ) for e in directions)...)
        x -= jac \ r
    end
    @assert maximum(abs,f(x)) < 1e-10
    x
end
function reference(q,p,h,n)
    for _ in 1:n
        mid = root(v -> v-p + h/2*numerical_gradient(x -> ham(x,v),q),p)
        v0 = numerical_gradient(x -> ham(q,x),mid)
        q = root(x -> x-q - h/2*(v0 + numerical_gradient(y -> ham(x,y),mid)),q)
        p = mid - h/2*numerical_gradient(x -> ham(x,mid),q)
    end
    q,p
end

@testset "Riemannian HMC dense generalized leapfrog" begin
    q = [0.25,-0.5]
    noise = [.31,.27]
    h = 0.11
    s = riemannian_hmc(density,metric;position=q,noise,uniform=0.,step_size=h,n_steps=3)
    @test s.program.inputs == keys(s.inputs)
    @test :next_position ∉ keys(s.inputs)
    startp = cholesky(metric(q,())[1]).L * noise
    q1,p1 = reference(q,startp,h,3)
    expected_log_acceptance = min(ham(q,startp)-ham(q1,p1),0.)
    p = prepare_julia(s)
    for result in (run!(s),transition!(p))
        @test result.forward_converged && result.reverse_converged && result.reversible && result.accepted
        @test result.position ≈ q1 atol=3e-10
        @test result.momentum ≈ p1 atol=3e-10
        @test abs(result.log_acceptance - expected_log_acceptance) < 2e-10
        @test result.reverse_error < 2e-13
        @test result.gradient == -result.position
        @test result.logdensity ≈ -dot(q1,q1)/2 atol=2e-10
    end
    # Evaluate the phase-space map on (q,p), supplying the correct base draw
    # under the new metric each time. Its numerical volume change should be 1.
    function evolve(start)
        x, mom = start[1:2], start[3:4]
        z = cholesky(metric(x,())[1]).L \ mom
        a = transition!(p;position=x,noise=z,uniform=0.)
        @test a.accepted
        vcat(a.position,a.momentum)
    end
    point = vcat(q,startp)
    δ = 2e-5
    basis = eachcol(Matrix(1.0I,4,4))
    J = hcat(((evolve(point+δ*e)-evolve(point-δ*e))/(2δ) for e in basis)...)
    @test det(J) ≈ 1 atol=3e-8
    back = evolve(vcat(q1,-p1))
    @test back ≈ vcat(q,-startp) atol=3e-10
    # The reverse proposal has positive Hamiltonian error. Reject it with a
    # near-one uniform and retain the selected state's density and gradient.
    return_noise = cholesky(metric(q1,())[1]).L \ -p1
    reject = transition!(p; position=q1, noise=return_noise, uniform=prevfloat(1.0))
    @test reject.reversible && !reject.accepted && reject.log_acceptance < 0
    @test reject.position == q1 && reject.gradient == -q1 && reject.momentum ≈ -p1

    for f in ((;kw...)->run!(s;kw...), (;kw...)->transition!(p;kw...))
        fail = f(;step_size=0.5,max_iterations=1,tolerance=eps())
        @test !fail.forward_converged && !fail.accepted && !fail.reversible
        @test fail.position == q && fail.momentum ≈ startp && fail.log_acceptance == -Inf
        nop = f(;n_steps=0)
        @test nop.accepted && nop.position == q && nop.log_acceptance == 0
        rev = f(;tolerance=1e-4, reverse_tolerance=eps()/10)
        @test rev.forward_converged && rev.reverse_converged && !rev.reversible && !rev.accepted
        @test rev.position == q
    end
    bad_inputs = (;position=q,step_size=h,n_steps=1)
    @test_throws ArgumentError riemannian_hmc(density,metric;bad_inputs...,noise)
    @test_throws ArgumentError riemannian_hmc(density,metric;bad_inputs...,max_iterations=0)
    no_calls = (x,c) -> error("valid cached target was evaluated")
    cached = riemannian_hmc(no_calls,metric;position=q,step_size=h,n_steps=0,noise,uniform=0.,
        cached=density(q,()))
    @test run!(cached).accepted
    @test transition!(prepare_julia(cached)).accepted
    @test_throws ArgumentError run!(cached;position=-q)
    @test_throws ArgumentError transition!(prepare_julia(cached);gradient=q)
    @test_throws ArgumentError run!(s;max_iterations=0)
    @test_throws ArgumentError transition!(p;tolerance=-eps())
    @test_throws ArgumentError run!(s;reverse_tolerance=Inf)
    s_rng = riemannian_hmc(density,metric;bad_inputs...)
    a = run!(s_rng,MersenneTwister(109))
    b = transition!(prepare_julia(s_rng),MersenneTwister(109))
    @test a.position ≈ b.position && a.accepted == b.accepted
    replay_rng = MersenneTwister(109)
    replay = riemannian_hmc(density, metric; bad_inputs...,
        noise=randn(replay_rng, length(q)), uniform=rand(replay_rng))
    @test a == run!(replay)
    @test_throws DimensionMismatch riemannian_hmc(density, metric; bad_inputs..., cached=(0., [1.]))

    # Compare with the stored outputs of the original ReactiveHMC integrator
    # at ca9ea4ca41924bb0e1fadc01c717e1333916aba6. That fixture applies four
    # Picard iterations; this implementation stops at its requested residual.
    function original_metric(q,c)
        d = length(q)
        jacobian = zeros(eltype(q),d,d,d)
        for i in eachindex(q)
            jacobian[i,i,i] = 2q[i]
        end
        Matrix(Diagonal(1 .+ q.^2)), jacobian
    end
    initial_p = [.4,.1]
    control = riemannian_hmc(density,original_metric;position=q, step_size=.1,
        n_steps=1, uniform=0., noise=initial_p ./ sqrt.(1 .+ q.^2))
    from_original = transition!(prepare_julia(control))
    @test from_original.accepted
    @test from_original.position ≈ [.28520232104493864,-.4883730958011467] atol=5e-8
    @test from_original.momentum ≈ [.3516002788802706,.18846682960847463] atol=5e-8

    small = riemannian_hmc(density,metric;position=Float32.(q),noise=Float32.(noise),
        uniform=0f0,step_size=.11f0,n_steps=3)
    small_prepared = prepare_julia(small)
    small_run = transition!(small_prepared)
    @test small_run.accepted && small_run.reversible
    @test eltype(small_run.position) === typeof(small_run.logdensity) === Float32
    @test small_run.position ≈ q1 atol=1e-4
    @test small_run.momentum ≈ p1 atol=1e-4

    comparisons = map(((Float32, small, small_prepared), (Float64, s, p))) do (T, sampler, prepared)
        prior = riemannian_hmc(density, metric; position=T.(q), noise=T.(noise), uniform=zero(T),
            step_size=T(h), n_steps=3, bindings=(; generalized_leapfrog! = separate_solves!))
        (T, sampler, prepared, prior)
    end
    @testset "same bits with one loop or two, $T" for (T, sampler, prepared, prior) in comparisons
        prior_prepared = prepare_julia(prior)
        for kw in ((;), (; step_size=T(0.5), max_iterations=1, tolerance=eps(T)), (; n_steps=0),
                (; tolerance=T(1e-4), reverse_tolerance=eps(T) / 10))
            for (f, old, new) in ((run!, prior, sampler), (transition!, prior_prepared, prepared))
                expected, actual = f(old; kw...), f(new; kw...)
                @test keys(actual) == keys(expected)
                for name in keys(expected)
                    @test same_bits(actual[name], expected[name])
                end
            end
        end
    end

    # A fresh dimension and cached entry must infer every temporary without
    # evaluating either external binding, including when trial G is separate.
    opaque(args...) = error("layout inference evaluated a model")
    layout = riemannian_hmc(opaque,opaque; position=zeros(Float32,3),step_size=.1f0,n_steps=2,
        metric_only=opaque,cached=(0f0,zeros(Float32,3)))
    @test size(layout.prototypes.metric_jacobian) == (3,3,3)
    @test size(layout.prototypes.precision) == (3,3)
    copied = [x for (n,x) in pairs(layout.prototypes) if endswith(string(n),"proposal_position")]
    @test typeof(only(copied)) === Vector{Float32}
    @test layout.program.inputs == keys(layout.inputs)

    # Geometry is evaluated on every trial position. The joint density is
    # evaluated only on physical endpoints, once per completed step in each
    # direction, plus one call at an uncached start.
    for warm_start in (false, true)
        targets = Ref(0)
        metrics = Ref(0)
        function counted_target(x,c)
            targets[] += 1
            density(x,c)
        end
        function counted_metric(x,c)
            metrics[] += 1
            metric(x,c)
        end
        function target!(g,x,c)
            targets[] += 1
            g .= .-x
            -dot(x,x)/2
        end
        sampler = riemannian_hmc(counted_target,counted_metric; position=q,noise,uniform=0.,
            step_size=h,n_steps=3,cached=warm_start ? density(q,()) : nothing)
        native = prepare_julia(sampler; oracle! = target!)
        @test targets[] == metrics[] == 0
        # The target is bound once, at preparation: a prepared sampler is of one type for every
        # function. The specialized handle is kept as it is, and carries the function's type.
        @test native.oracle! isa ReactiveKernelMethods._BoundJuliaOracle
        warm_start && @test prepare_julia(sampler; oracle! = specialize_julia_oracle(target!)).oracle! isa
            ReactiveKernelMethods._OwnJuliaOracle{typeof(target!)}
        for f in ((;kw...)->run!(sampler;kw...), (;kw...)->transition!(native;kw...))
            for n in (0,1,3)
                targets[] = metrics[] = 0
                @test f(;n_steps=n).accepted
                @test targets[] == 2n + !warm_start
                @test n == 0 ? metrics[] == 1 : metrics[] > 2n + 1
            end
            targets[] = metrics[] = 0
            @test !f(;step_size=0.5,max_iterations=1,tolerance=eps()).forward_converged
            @test targets[] == !warm_start && metrics[] == 1
        end
    end

    # With a separate G callback, the Jacobian is also confined to physical
    # endpoints. Trial points perform only the cheaper metric evaluation.
    geometry_calls, trial_calls = Ref(0), Ref(0)
    function joint_geometry(x,c)
        geometry_calls[] += 1
        metric(x,c)
    end
    function metric_only(x,c)
        trial_calls[] += 1
        Matrix{eltype(x)}(I,length(x),length(x)) + x*x'
    end
    split = riemannian_hmc(density,joint_geometry; position=q,noise,uniform=0.,
        step_size=h,n_steps=3,metric_only)
    for f in (()->run!(split), ()->transition!(prepare_julia(split)))
        geometry_calls[] = trial_calls[] = 0
        out = f()
        @test out.accepted && out.position ≈ q1 && out.momentum ≈ p1
        @test geometry_calls[] == 7 && trial_calls[] > 6
    end

    # Stop at the first position outside the target's support. Its derivative
    # may still be finite, so checking the solved momentum alone is insufficient.
    calls = Ref(0)
    function restricted(x,c)
        calls[] += 1
        (x == q ? -dot(x,x)/2 : -Inf, -x)
    end
    bounded = riemannian_hmc(restricted,metric; position=q,noise,uniform=0.,step_size=h,n_steps=3)
    for f in (()->run!(bounded), ()->transition!(prepare_julia(bounded)))
        calls[] = 0
        rejected = f()
        @test !rejected.accepted && !rejected.forward_converged && !rejected.reverse_converged
        @test rejected.position == q && rejected.log_acceptance == -Inf
        @test calls[] == 2
    end

    # At what log densities a chain goes on: NaN at 1, Inf at 2, -Inf at 3 and -q^2 / 2 elsewhere, with a gradient of
    # zero and the metric 1. The one step then leads from `a` to `b` without rounding, and back.
    told(x) = (v = only(x); T = typeof(v); v == 1 ? T(NaN) : v == 2 ? T(Inf) : v == 3 ? T(-Inf) : -v^2 / 2)
    flat(x,c) = (told(x), zero(x))
    unit(x,c) = (ones(eltype(x),1,1), zeros(eltype(x),1,1,1))
    for T in (Float32,Float64), cached in (false,true)
        ends = riemannian_hmc(flat,unit; position=T[0],noise=T[0],uniform=T(0),step_size=1,n_steps=1,
            cached=cached ? flat(T[0],()) : nothing)
        prepared = prepare_julia(ends)
        given(a) = cached ? (; logdensity=told(T[a]), gradient=T[0]) : (;)
        for f in ((;kw...)->run!(ends;kw...), (;kw...)->transition!(prepared;kw...))
            move(a,b;kw...) = f(;position=T[a],noise=T[b-a],given(a)...,kw...)
            for (a,b,expected) in ((0,.5,-.125),(.5,0,0),(3,.5,0))
                out = move(a,b)
                @test out.accepted && out.forward_converged
                # The way back stops at a start at -Inf, so the check is not asked there.
                @test out.reverse_converged == out.reversible == (a != 3)
                @test out.position == T[b] && out.logdensity === told(T[b]) && out.log_acceptance === T(expected)
            end
            # The trajectory stops at the first position whose log density is not finite.
            for (a,b) in ((0,1),(0,2),(0,3),(3,1),(3,2),(3,3))
                out = move(a,b)
                @test !out.accepted && !out.forward_converged && out.log_acceptance === T(-Inf)
                @test out.position == T[a] && out.logdensity === told(T[a])
            end
            # With no step the proposal is the start, at -Inf again.
            @test !move(3,3;n_steps=0).accepted
            for a in (1,2)
                @test_throws ArgumentError move(a,.5)
                @test_throws "a chain never leaves" move(a,.5)
                @test_throws (cached ? "`logdensity` is $(told(T[a]))" : "the log density at `position`") move(a,.5)
            end
        end
    end
    for bad in (NaN,Inf)
        @test_throws "the log density of `cached` is $bad" riemannian_hmc(flat,unit; position=[0.],step_size=1.,
            n_steps=1,cached=(bad,[0.]))
    end
    # A start with a gradient that is not finite, under a constant metric and under another.
    bad = Ref(NaN)
    broken(x,c) = (-only(x)^2/2, only(x) == 1 ? [bad[]] : -x)
    for (geometry,cached) in ((unit,false),((x,c) -> (reshape([1 + only(x)^2],1,1), reshape([2only(x)],1,1,1)),true))
        step = riemannian_hmc(broken,geometry; position=[.5],noise=[.1],uniform=0.,step_size=.1,n_steps=1,
            cached=cached ? broken([.5],()) : nothing)
        prepared = prepare_julia(step)
        for value in (NaN,Inf,-Inf), f in ((;kw...)->run!(step;kw...), (;kw...)->transition!(prepared;kw...))
            bad[] = value
            given = cached ? (; logdensity=-.5, gradient=[value]) : (;)
            @test f().forward_converged
            @test_throws ArgumentError f(;position=[1.],given...)
            @test_throws "a chain never leaves" f(;position=[1.],given...)
            @test_throws (cached ? "`gradient` is not finite: its entry 1 is $value" : "the gradient at `position`") f(;
                position=[1.],given...)
            @test_throws "the gradient of `cached` is not finite: its entry 1 is $value" riemannian_hmc(broken,geometry;
                position=[1.],step_size=.1,n_steps=1,cached=broken([1.],()))
        end
    end
    # The reversal check binds a chain whose start has a finite log density, and not one that starts at -Inf. The log
    # density beyond 0.4 is `edge`. From 0.5 the step leads to -0.23. The solves of the way out take up to 19 passes,
    # and those of the way back up to 24.
    edge = Ref(-Inf)
    curved(x,c) = (reshape([1 + only(x)^2],1,1), reshape([2only(x)],1,1,1))
    checked = riemannian_hmc((x,c) -> (only(x) > .4 ? edge[] : -only(x)^2/2, -x),curved;
        position=[.5],noise=[-1.5],uniform=0.,step_size=.5,n_steps=1)
    for f in ((;kw...)->run!(checked;kw...), (;kw...)->transition!(prepare_julia(checked);kw...))
        for (start,kw,converged) in ((-.125,(;),true), (-.125,(;max_iterations=21),false),
                (-.125,(;tolerance=1e-4,reverse_tolerance=eps()/10),true),
                (-Inf,(;),false), (-Inf,(;max_iterations=21),false))
            edge[] = start
            out = f(;kw...)
            @test out.forward_converged && out.reverse_converged == converged
            @test out.reversible == (converged && isempty(kw))
            @test out.accepted == (out.reversible || start == -Inf) && (out.position != [.5]) == out.accepted
        end
    end

    # A positive eigenvalue smaller than a common diagonal jitter stays
    # visible in a zero-step draw from the specified momentum distribution.
    tiny_metric(x,c) = (diagm([1e-16,1.]), zeros(2,2,2))
    tiny = riemannian_hmc(density,tiny_metric; position=q,noise=ones(2),uniform=0.,
        step_size=h,n_steps=0)
    for result in (run!(tiny),transition!(prepare_julia(tiny)))
        @test result.accepted
        @test result.momentum ≈ [1e-8,1.] rtol=0 atol=1e-20
    end

    # For this nonconstant metric the marginal position is still N(0,I).
    chain = prepare_julia(riemannian_hmc(density,metric; position=q,step_size=.25,n_steps=4))
    rng = Xoshiro(9121)
    x = copy(q)
    sums, squares = zero(q), zero(q)
    accepted = 0
    for i in 1:4000
        result = transition!(chain,rng; position=x)
        x = result.position
        accepted += result.accepted
        if i > 500
            sums .+= x
            squares .+= x.^2
        end
    end
    @test 0 < accepted < 4000
    @test maximum(abs, sums ./ 3500) < .17
    @test maximum(abs, squares ./ 3500 .- 1) < .22

    if !isempty(get(ENV,"RK_JAX_PYTHON",""))
        mktempdir() do dir
            for (T, st, _, prior) in comparisons
                write(joinpath(dir,"rmhmc_$(T).py"),jax_source(st))
                write(joinpath(dir,"separate_$(T).py"),jax_source(prior))
            end
            write(joinpath(dir,"rmhmc_metric_only.py"),jax_source(split))
            cmd = `$(ENV["RK_JAX_PYTHON"]) $(joinpath(@__DIR__,"standard_rmhmc.py")) $dir`
            pythonpath = joinpath(dirname(@__DIR__),"python") * ":" * get(ENV,"PYTHONPATH","")
            @test success(pipeline(addenv(cmd,"PYTHONPATH"=>pythonpath); stdout, stderr))
        end
    end
end
end
