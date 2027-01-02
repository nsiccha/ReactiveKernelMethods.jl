module TestStandardMHandHMC
using Test, Random, LinearAlgebra, ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernels: @kernel

@kernel gaussian_target(x::Vector{Float64}, control) = begin
    value = -dot(x,x)/2
    score = .-x
    return value,score
end

# Direct separable-Hamiltonian reference, independent of both RKM emitters.
function hmc_reference(q0, p0, metric, eps, n, u)
    q, p = copy(q0), copy(p0)
    velocity(p) = metric isa AbstractVector ? metric .* p : metric * p
    energy(q,p) = (dot(q,q) + dot(p,velocity(p))) / 2
    H0 = energy(q,p)
    for _ in 1:n
        p .-= (eps/2) .* q
        q .+= eps .* velocity(p)
        p .-= (eps/2) .* q
    end
    error = energy(q,p) - H0
    loga = min(zero(error), -error)
    accept = log(u) < loga
    kept = accept ? q : q0
    (; position=kept, logdensity=-dot(kept,kept)/2, gradient=-kept,
        accepted=accept, log_acceptance=loga, energy_error=error)
end

@testset "Metropolis proposal density, support and retained caches" begin
    for T in (Float32, Float64)
        calls = Ref(0)
        function density(x,c)
            first(x) < 0 && error("density evaluated outside support")
            calls[] += 1
            -dot(x,x)/2
        end
        support(x,c) = first(x) >= 0
        # Independent N(1,1) proposals. q(old|new)/q(new|old) is generally asymmetric.
        function independent(old,z,scale,c)
            candidate = one(T) .+ z
            candidate, (sum(abs2,candidate .- 1) - sum(abs2,old .- 1))/2
        end
        q = T[1]
        cached = density(q,())
        m = metropolis_hastings(density; position=q, noise=T[0], uniform=T(.5),
            proposal=independent, in_support=support, cached_logdensity=cached)
        p = prepare_julia(m)
        for z in (T[-3],T[2],T[-.5]), u in T[0,.99], evaluate in (run!,transition!)
            old = copy(q)
            candidate = 1 .+ z
            loga = first(candidate)<0 ? T(-Inf) : min(zero(T),T(1)-first(candidate))
            keep = log(u) < loga
            calls[] = 0
            result = evaluate(evaluate === run! ? m : p; noise=z, uniform=u)
            @test result.position == (keep ? candidate : old)
            @test result.accepted == keep
            @test result.logdensity == -dot(result.position,result.position)/2
            @test result.log_acceptance ≈ loga
            @test calls[] == (first(candidate) < 0 ? 0 : 1)
            @test q == old
        end
        @test_throws ArgumentError transition!(p;position=T[2])
        @test_throws ArgumentError run!(m;uniform=one(T))
        rwm = metropolis_hastings(density; position=q, scale=.25, cached_logdensity=cached)
        r = prepare_julia(rwm)
        a = transition!(r,Xoshiro(831))
        b = run!(rwm,Xoshiro(831))
        @test a == b
        @test_throws ArgumentError transition!(r;noise=T[-1])
    end
end

@testset "Hamiltonian trajectory, target call schedule and zero-trip exit" begin
    for T in (Float32,Float64), A in (T[1.0,.75], T[1.0 .2; .2 .75]), cached in (false,true)
        calls = Ref(0)
        target(q,c) = (calls[] += 1; (-dot(q,q)/2, -q))
        function oracle!(g,q,c)
            calls[] += 1
            g .= .-q
            -dot(q,q)/2
        end
        q,p = T[.3,-.75],T[.5,1.0]
        initial = cached ? target(q,()) : nothing
        m = hamiltonian_monte_carlo(target; position=q,momentum=p,uniform=T(.5),
            step_size=T(.2),n_steps=3,inverse_mass=A,cached=initial)
        # The acceptance test follows the leapfrog loop once, not once for a
        # loop that ran and once for one that did not (0.1.91: 28 instructions
        # and three call sites of the target without a cached density). The
        # path with no leapfrog step arrives with `velocity`, `logdensity` and
        # `energy` current, so the program computes these three pure fields
        # again after the loop, and its notes say so. With a cached density
        # the two exits of the loop differ and every step is the same code,
        # which the program holds once: the target is called at one place, in
        # the loop. Without one it is also called before the loop.
        scheduled = getfield(m, :program)
        @test ReactiveKernelMethods._program_size(scheduled).instructions == (cached ? 21 : 23)
        @test length(resolved_kernel_sites(scheduled)) == (cached ? 1 : 2)
        @test [(note.rule, note.quantity) for note in program_notes(m)] ==
            (cached ? [] : [(:computed_again, :velocity), (:computed_again, :logdensity), (:computed_again, :energy)])
        @test check_program(m; strict=true) === m
        prepared = prepare_julia(m; oracle!)
        for n in (0,1,4), eps in T[.25,2], u in T[0,.999], evaluate in (run!,transition!)
            expected = hmc_reference(q,p,A,eps,n,u)
            calls[] = 0
            out = evaluate(evaluate === run! ? m : prepared; n_steps=n,step_size=eps,uniform=u)
            @test out.accepted == expected.accepted
            @test out.position ≈ expected.position
            @test out.gradient ≈ expected.gradient
            @test out.logdensity ≈ expected.logdensity
            @test out.energy_error ≈ expected.energy_error atol=(10 * Base.eps(T))
            @test out.log_acceptance ≈ expected.log_acceptance atol=(10 * Base.eps(T))
            @test calls[] == n + !cached
        end
        @test_throws "inverse_mass must be positive definite" transition!(prepared; inverse_mass=-A)
        if A isa Matrix
            rounded = [A[1, 1] A[1, 2]; nextfloat(A[2, 1]) A[2, 2]]
            @test_throws "inverse_mass must be symmetric" transition!(prepared; inverse_mass=rounded)
            @test_throws "inverse_mass must be symmetric" hamiltonian_monte_carlo(target; position=q, momentum=p,
                uniform=T(.5), step_size=T(.2), n_steps=3, inverse_mass=rounded)
        end
        @test_throws DimensionMismatch run!(m; inverse_mass=T[1])
        if cached
            @test_throws ArgumentError transition!(prepared; gradient=-q)
            @test_throws ArgumentError run!(m; logdensity=initial[1])
            a = transition!(prepared)
            nextq = copy(a.position)
            b = transition!(prepared; position=a.position,logdensity=a.logdensity,gradient=a.gradient)
            @test b.position ≈ hmc_reference(nextq,p,A,T(.2),3,T(.5)).position
        end
    end
    plain_target(q,c) = (-dot(q,q)/2, -q)
    m = hamiltonian_monte_carlo(plain_target; position=[.1], step_size=.2, n_steps=3)
    @test run!(m,Xoshiro(831)) == transition!(prepare_julia(m),Xoshiro(831))
    @test_throws ArgumentError hamiltonian_monte_carlo(plain_target;position=[1.],step_size=1.,n_steps=1,inverse_mass=[-1.])
    # A target that fills and returns one gradient array at every call. The step size is far beyond the stable
    # range, so the proposal is rejected, and the step returns the gradient it saved at the start.
    buffer = zeros(2)
    reusing(q,c) = (buffer .= .-q; (-dot(q,q)/2, buffer))
    start = [1.0, -0.5]
    rejected = hamiltonian_monte_carlo(reusing; position=start, momentum=[0.5, 0.25], uniform=0.5, step_size=3.0, n_steps=3)
    interpreted = run!(rejected)
    @test !interpreted.accepted && interpreted.position == start
    @test interpreted.gradient == -start && interpreted.logdensity == -dot(start,start)/2
    compiled = transition!(prepare_julia(rejected))
    @test !compiled.accepted && compiled.gradient == -start
    # A later step at another position leaves the first result as it was.
    run!(rejected; position=[2.0, 2.0])
    @test interpreted.gradient == -start
    # The interpreter of the scheduled program gives the same step: the start, with the gradient at the start.
    scheduled = NamedTuple{Tuple(rejected.program.outputs)}(
        run_resolved(rejected.program, (deepcopy(rejected.inputs[n]) for n in rejected.program.inputs)...))
    @test scheduled.position == start
    @test scheduled.gradient == -start && scheduled.logdensity == -dot(start,start)/2
    # A caller that knows the target at the start hands both to `run!`, and the gradient it hands is the array
    # that the target fills at every call. The step keeps its own copy of it, so the rejected step returns the
    # gradient at the start and not that of the last point the target was asked.
    known = hamiltonian_monte_carlo(reusing; position=start, momentum=[0.5, 0.25], uniform=0.5, step_size=3.0, n_steps=3,
        cached=(-dot(start,start)/2, -start))
    logdensity, gradient = reusing(start, ())
    @test gradient === buffer
    given = run!(known; position=start, logdensity, gradient)
    @test !given.accepted && given.position == start
    @test given.gradient == -start && given.logdensity == -dot(start,start)/2
    # The target has filled its array since, and the step's result is not that array.
    @test buffer != -start && given.gradient !== buffer
    # The compiled step copied such an entry before, and a step that is built with the target's array copies it too.
    logdensity, gradient = reusing(start, ())
    prepared_given = transition!(prepare_julia(known); position=start, logdensity, gradient)
    @test !prepared_given.accepted && prepared_given.gradient == -start
    built = run!(hamiltonian_monte_carlo(reusing; position=start, momentum=[0.5, 0.25], uniform=0.5, step_size=3.0,
        n_steps=3, cached=reusing(start, ())))
    @test !built.accepted && built.gradient == -start
end

@testset "seeded draws replay through the public sampler inputs" begin
    scalar(q,c) = -dot(q,q)/2
    joint(q,c) = (scalar(q,c), -q)
    for T in (Float32, Float64)
        position = T[.25, -.5]
        rng = Xoshiro(831)
        noise, uniform = randn(rng, T, 2), rand(rng, T)
        mh = metropolis_hastings(scalar; position)
        replay = metropolis_hastings(scalar; position, noise, uniform)
        @test run!(mh, Xoshiro(831)) == run!(replay)
        @test run!(mh; noise, uniform) == run!(replay)

        # A mass override must also change the momentum drawn for this step.
        options = (; position, step_size=.125, n_steps=3, cached=joint(position, ()))
        hmc = hamiltonian_monte_carlo(joint; options...)
        inverse_mass = T[4, .25]
        momentum = noise ./ sqrt.(inverse_mass)
        fixed = hamiltonian_monte_carlo(joint; options..., inverse_mass, momentum, uniform)
        @test transition!(prepare_julia(hmc), Xoshiro(831); inverse_mass) == transition!(prepare_julia(fixed))
        @test run!(hmc; inverse_mass, momentum, uniform) == run!(fixed)

        # Both constructors document a pair of replay inputs.
        @test_throws ArgumentError metropolis_hastings(scalar; position, uniform)
        @test_throws ArgumentError hamiltonian_monte_carlo(joint; options..., momentum)
        @test_throws ArgumentError run!(hmc; uniform)
        @test_throws DimensionMismatch hamiltonian_monte_carlo(joint; options..., cached=(0, T[1]))
    end
end

# A one-dimensional target that says by its position what the log density is there: NaN at 1, Inf at 2, -Inf at 3
# and -q^2 / 2 elsewhere. The gradient that goes with it is zero, so one step of size 1 with the momentum `b - a`
# leads from `a` to `b`, in whole numbers and halves without rounding.
told(x, c) = (q = first(x); T = typeof(q); q == 1 ? T(NaN) : q == 2 ? T(Inf) : q == 3 ? T(-Inf) : -q^2 / 2)
flat(x, c) = (told(x, c), zero(x))
# What a chain does from one position to another: the log acceptance probability. `nothing` where the start is refused.
const ENDS = ((0, 1, -Inf), (0, 2, -Inf), (0, 3, -Inf), (0, 0.5, -0.125), (0.5, 0, 0),
    (3, 0.5, 0), (3, 1, -Inf), (3, 2, -Inf), (3, 3, -Inf),
    (1, 0.5, nothing), (2, 0.5, nothing), (1, 1, nothing), (2, 2, nothing))
const NEVER_LEFT = "a chain never leaves"

@testset "one rule for the acceptance of a proposal" begin
    rule = ReactiveKernelMethods._proposal_log_acceptance
    for T in (Float32, Float64)
        # Finite log densities have the log acceptance probability that each sampler gave before the rule was one, to
        # the bit. The energy error of Hamiltonian Monte Carlo is the log ratio with the other sign.
        numbers = T[-700, -3.5, -1e-9, -0.0, 0.0, 1e-9, 2.25, 700]
        for ratio in numbers, logdensity in T[-1e30, -1, 0, 1, 1e30]
            @test rule(ratio, logdensity) === ifelse(isnan(ratio), oftype(ratio, -Inf), min(zero(ratio), ratio))
            error = -ratio
            @test rule(-error, logdensity) ===
                ifelse(isfinite(error), min(zero(error), -error), oftype(error, -Inf))
        end
        @test rule(T(NaN), T(NaN)) === rule(T(Inf), T(Inf)) === rule(T(-Inf), T(-Inf)) === T(-Inf)
        @test rule(T(Inf), T(-1)) === zero(T)       # from -Inf to a finite log density
        @test rule(T(NaN), T(-Inf)) === T(-Inf)     # from -Inf to -Inf
        @inferred rule(T(1), T(1))
    end
end

@testset "a proposal at NaN or Inf is refused, and a start at -Inf is left" begin
    for T in (Float32, Float64), cached in (false, true)
        value(q) = cached ? (; cached_logdensity=told(T[q], ())) : (;)
        pair(q) = cached ? (; cached=flat(T[q], ())) : (;)
        entry(q) = cached ? (; logdensity=told(T[q], ())) : (;)
        walk = metropolis_hastings(told; position=T[0], noise=T[0], uniform=T(0.5),
            proposal=(old, z, scale, c) -> (copy(z), zero(scale)), value(0)...)
        # The Riemannian step has a test of its own in standard_rmhmc.jl.
        flight = hamiltonian_monte_carlo(flat; position=T[0], momentum=T[0], uniform=T(0.5), step_size=1, n_steps=1,
            pair(0)...)
        gradient = cached ? (; gradient=T[0]) : (;)
        for (sampler, inputs) in ((walk, (a, b) -> (; position=T[a], noise=T[b], entry(a)...)),
                (flight, (a, b) -> (; position=T[a], momentum=T[b - a], entry(a)..., gradient...)))
            prepared = prepare_julia(sampler)
            for run in ((; kw...) -> run!(sampler; kw...), (; kw...) -> transition!(prepared; kw...)),
                (a, b, expected) in ENDS

                if isnothing(expected)
                    @test_throws ArgumentError run(; inputs(a, b)...)
                    @test_throws NEVER_LEFT run(; inputs(a, b)...)
                    @test_throws (cached ? "`logdensity` is $(told(T[a], ()))" : "the log density at `position`") run(;
                        inputs(a, b)...)
                    continue
                end
                # A uniform of 0 takes every proposal that is not refused, and 0.95 those with a probability above it.
                for uniform in T[0, 0.95]
                    out = run(; inputs(a, b)..., uniform)
                    @test out.log_acceptance === T(expected)
                    @test out.accepted == (expected > log(uniform))
                    @test out.position == (out.accepted ? T[b] : T[a])
                    @test out.logdensity === told(out.position, ())
                end
            end
        end
    end
    # A step of Hamiltonian Monte Carlo that does not move, from a start at -Inf, has nowhere better to go.
    still = hamiltonian_monte_carlo(flat; position=[3.0], momentum=[1.0], uniform=0.0, step_size=1, n_steps=0)
    @test !run!(still).accepted
    # A given value is asked where the sampler is built too, under the name of the argument.
    for bad in (NaN, Inf)
        @test_throws "`cached_logdensity` is $bad" metropolis_hastings(told; position=[0.0], cached_logdensity=bad)
        @test_throws "the log density of `cached` is $bad" hamiltonian_monte_carlo(flat; position=[0.0], step_size=1,
            n_steps=1, cached=(bad, [0.0]))
    end
    # A value too large for the sampler's precision is Inf there.
    @test_throws "`cached_logdensity` is Inf" metropolis_hastings(told; position=[0f0], cached_logdensity=1e39)
    @test !isnothing(metropolis_hastings(told; position=[0.0], cached_logdensity=-Inf))
    # A proposal out of the support is refused without a look at its log density, and the start is asked all the same.
    guarded = metropolis_hastings(told; position=[0.0], noise=[0.0], uniform=0.5, in_support=(q, c) -> false)
    @test !run!(guarded).accepted
    @test_throws NEVER_LEFT run!(guarded; position=[1.0])
end

@testset "a start with a gradient that is not finite is refused" begin
    for (T, mass, cached) in ((Float32, Float32[1, 1], true), (Float32, Float32[1 0.1; 0.1 0.8], false),
            (Float64, [1.0, 1.0], false), (Float64, [1.0 0.1; 0.1 0.8], true))
        # The gradient has `bad[]` as its second entry where the first coordinate is 1, and is right elsewhere.
        bad = Ref(T(NaN))
        target(x, c) = (-dot(x, x) / 2, x[1] ≈ 1 ? T[-x[1], bad[]] : -x)
        good, start = T[0, 0.5], T[1, 0.5]
        step = hamiltonian_monte_carlo(target; position=good, momentum=T[0.5, 0], uniform=T(0), step_size=1, n_steps=1,
            inverse_mass=mass, cached=cached ? target(good, ()) : nothing)
        prepared = prepare_julia(step)
        for value in T[NaN, Inf, -Inf]
            bad[] = value
            given = cached ? (; logdensity=target(start, ())[1], gradient=target(start, ())[2]) : (;)
            words = cached ? "`gradient` is not finite: its entry 2 is $value" : "the gradient at `position`"
            for run in ((; kw...) -> run!(step; kw...), (; kw...) -> transition!(prepared; kw...))
                @test_throws ArgumentError run(; position=start, given...)
                @test_throws NEVER_LEFT run(; position=start, given...)
                @test_throws words run(; position=start, given...)
                @test_throws words run(; position=start, given..., n_steps=0)
                @test isfinite(run().log_acceptance)
                # No chain gets to such a start by itself: a trajectory that ends there is refused.
                origin = cached ? (; logdensity=T(0), gradient=T[0, 0]) : (;)
                there = run(; position=T[0, 0], momentum=mass isa Vector ? T[1, 0] : mass \ T[1, 0], origin...)
                @test !there.accepted && there.position == T[0, 0] && there.log_acceptance === T(-Inf)
            end
            @test_throws "the gradient of `cached` is not finite: its entry 2 is $value" hamiltonian_monte_carlo(target;
                position=start, step_size=1, n_steps=1, cached=target(start, ()))
        end
    end
end

@testset "emitted MH and HMC programs" begin
    mktempdir() do dir
        for T in (Float32,Float64)
            q = T[.5,-.3]
            scalar(x,c) = -dot(x,x)/2
            joint(x,c) = (scalar(x,c),-x)
            mh = metropolis_hastings(scalar; position=q, proposal=(args...) -> error("Julia proposal executed"),
                in_support=(args...) -> error("Julia guard executed"), cached_logdensity=scalar(q,()))
            hmc = hamiltonian_monte_carlo(joint; position=q,step_size=T(.3),n_steps=3,
                inverse_mass=T[1 .1;.1 .8], cached=joint(q,()))
            for (name,sampler) in (("mh",mh),("hmc",hmc))
                @test Set(sampler.program.inputs) == Set(keys(sampler.inputs))
                write(joinpath(dir, "$(name)_$(T).py"), jax_source(sampler))
            end
        end
        # The table of `ENDS` on JAX, without a cached log density: the module finds the start's own.
        walk = metropolis_hastings(told; position=[0.0], proposal=(old, z, scale, c) -> (copy(z), zero(scale)))
        flight = hamiltonian_monte_carlo(flat; position=[0.0], step_size=1, n_steps=1)
        write(joinpath(dir, "ends_mh.py"), jax_source(walk; runtime_checks=:checkify))
        write(joinpath(dir, "ends_hmc.py"), jax_source(flight; runtime_checks=:checkify))
        rows = [join((a, b, something(expected, "refused")), ' ') for (a, b, expected) in ENDS]
        write(joinpath(dir, "ends.txt"), join(rows, '\n'))
        pure = hamiltonian_monte_carlo(gaussian_target; position=[.2],momentum=[.4],
            step_size=.2,n_steps=2,uniform=.5)
        @test run!(pure) == transition!(prepare_julia(pure))
        write(joinpath(dir,"pure_hmc.py"),jax_source(pure))
        py = get(ENV,"RK_JAX_PYTHON","")
        if isempty(py)
            @test_skip "set RK_JAX_PYTHON to run compiled sampler checks"
        else
            cmd = `$py $(joinpath(@__DIR__,"standard_mh_hmc.py")) $dir`
            paths = [joinpath(pkgdir(ReactiveKernelMethods), "python"), get(ENV, "PYTHONPATH", "")]
            pythonpath = join(filter(!isempty, paths), Sys.iswindows() ? ';' : ':')
            @test success(pipeline(addenv(cmd, "PYTHONPATH" => pythonpath); stdout, stderr))
        end
    end
end

@testset "seeded standard-normal chains" begin
    q = [0.]
    scalar(x,c) = -dot(x,x)/2
    joint(x,c) = (scalar(x,c),-x)
    mh = metropolis_hastings(scalar; position=q,scale=1.6,cached_logdensity=0.)
    hmc = hamiltonian_monte_carlo(joint; position=q,step_size=.3,n_steps=5,cached=joint(q,()))
    for sampler in (mh,hmc)
        rng = Xoshiro(539)
        prepared = prepare_julia(sampler)
        state = transition!(prepared,rng)
        first_moment, second_moment = 0., 0.
        for i in 1:6000
            state = if haskey(state,:gradient)
                transition!(prepared,rng;position=state.position,logdensity=state.logdensity,gradient=state.gradient)
            else
                transition!(prepared,rng;position=state.position,logdensity=state.logdensity)
            end
            if i > 500
                x = only(state.position)
                first_moment += x
                second_moment += x^2
            end
        end
        @test abs(first_moment/5500) < .12
        @test abs(second_moment/5500 - 1) < .15
    end
end
end
