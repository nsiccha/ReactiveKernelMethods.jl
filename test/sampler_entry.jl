module TestSamplerEntry

using Test, LinearAlgebra, Random, ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernelMethods: @kernel

density(q, _) = -dot(q, q) / 2
joint(q, c) = (density(q, c), -q)
metric(q, _) = (Matrix{Float64}(I, length(q), length(q)), zeros(ntuple(_ -> length(q), 3)))

mh(q; kwargs...) = metropolis_hastings(density; position=q, scale=.25, kwargs...)
hmc(q; kwargs...) = hamiltonian_monte_carlo(joint; position=q, step_size=.125, n_steps=0,
    cached=joint(q, ()), kwargs...)
rmhmc(q; kwargs...) = riemannian_hmc(joint, metric; position=q, step_size=.125, n_steps=0,
    cached=joint(q, ()), kwargs...)

# A singleton must not broadcast into a multidimensional proposal. Check the
# cached gradient even when a zero-step trajectory never evaluates the target.
@testset "one replay component per coordinate" begin
    q = [.25, -.5]
    for (build, name) in ((mh, :noise), (hmc, :momentum), (rmhmc, :noise))
        pair(z) = (; name => z, uniform=0.)
        s = build(q; pair([1., -1.])...)
        @test check_program(s.program) === s.program
        graph = ReactiveKernelMethods._resolved_storage_graph(s.program)
        @test all(q -> ReactiveKernelMethods._proven_layout(graph.declared[q.name]), graph.quantities)
        p = prepare_julia(s)
        for bad in ([1.], ones(3), ones(2, 1))
            @test_throws DimensionMismatch build(q; pair(bad)...)
            @test_throws DimensionMismatch run!(s; pair(bad)...)
            @test_throws DimensionMismatch transition!(p; pair(bad)...)
            if build !== mh
                @test_throws DimensionMismatch build(q; cached=(0., bad))
                @test_throws DimensionMismatch run!(s; logdensity=0., gradient=bad)
                @test_throws DimensionMismatch transition!(p; logdensity=0., gradient=bad)
            end
        end
        for position in (q, [.25])
            z = position === q ? [1., -1.] : [1.]
            one_step = build(position; pair(z)...)
            result = run!(one_step)
            @test result == transition!(prepare_julia(one_step))
            @test result.position == (build === mh ? position + .25z : position)
        end
    end
    # Interpreted steps use the effective position, not the example length.
    s = mh(q; noise=ones(2), uniform=0.)
    @test_throws DimensionMismatch run!(s; position=[.25])
    @test run!(s; position=[.25], noise=[1.]).position == [.5]
end

function retry_after_error(step, sampler, exception, bad, valid=(;))
    rng = Xoshiro(831)
    clean = Xoshiro(831)
    @test_throws exception step(sampler, rng; bad...)
    @test rand(copy(rng), 4) == rand(copy(clean), 4)
    retry = deepcopy(step(sampler, rng; valid...))
    @test retry == step(sampler, clean; valid...)
    @test rand(rng, 4) == rand(clean, 4)
end

@testset "entry errors preserve the caller's RNG" begin
    q = [.25, -.5]
    mass = [4., .25]
    for explicit in (false, true)
        walk = mh(q; (explicit ? (; noise=ones(2), uniform=.5) : (;))...)
        trajectory = hmc(q; n_steps=2, (explicit ? (; momentum=ones(2), uniform=.5) : (;))...)
        for step in (run!, transition!)
            m = step === run! ? walk : prepare_julia(walk)
            h = step === run! ? trajectory : prepare_julia(trajectory)
            for bad in ((; uniform=.6), (; noise=ones(2)), (; scale=-1.), (; unexpected=1))
                retry_after_error(step, m, ArgumentError, bad)
            end
            valid = (; inverse_mass=mass)
            for bad in ((; position=-q), (; control=()), (; gradient=q), (; momentum=q),
                        (; step_size=0.), (; n_steps=-1), (; inverse_mass=-mass))
                retry_after_error(step, h, ArgumentError, bad, valid)
            end
            retry_after_error(step, h, DimensionMismatch, (; logdensity=0., gradient=[1.]), valid)
            retry_after_error(step, h, DimensionMismatch, (; inverse_mass=[1.]), valid)
            if step === transition!
                # Valid scalar value but incompatible with the prepared layout.
                retry_after_error(step, m, ArgumentError, (; scale=1f0))
                retry_after_error(step, m, DimensionMismatch, (; position=[.1]))
            end
            for (sampler, options) in ((m, (;)), (h, valid))
                rng, clean = Xoshiro(831), Xoshiro(831)
                actual = deepcopy(step(sampler, rng; options...))
                z, u = randn(clean, 2), rand(clean)
                pair = sampler === m ? (; noise=z, uniform=u) : (; momentum=z ./ sqrt.(mass), uniform=u)
                @test actual == step(sampler; options..., pair...)
                @test rand(rng, 4) == rand(clean, 4)
            end
        end
    end
    for settings in ((;), (; noise=ones(2), uniform=.5))
        s = rmhmc(q; settings...)
        for (step, sampler) in ((run!, s), (transition!, prepare_julia(s)))
            retry_after_error(step, sampler, ArgumentError, (; max_iterations=0))
            retry_after_error(step, sampler, ArgumentError, (; tolerance=-1.))
            retry_after_error(step, sampler, ArgumentError, (; uniform=.25))
            retry_after_error(step, sampler, DimensionMismatch, (; logdensity=0., gradient=ones(3)))
        end
    end
end

# These names in user equations need not denote per-coordinate variates.
@kernel user_state(position, noise) = begin
    translated = position .+ noise
    advance!() = begin
        position = translated
    end
end

@testset "built-in vector checks leave model data and authored equations alone" begin
    position = [.25, -.5]
    user = compile_state_transition(user_state, :advance!, (; position, noise=[1.]); outputs=:position)
    text = jax_source(user)
    @test occursin("BINDINGS = ()", text)
    @test !occursin("STATIC_", text)
    @test !occursin("_static_size", text)
    @test run!(user).position == transition!(prepare_julia(user)).position == position .+ 1
    model(q, data) = density(q, data) + sum(data)
    s = metropolis_hastings(model; position, control=[1.], noise=ones(2), uniform=0., scale=0.)
    p = prepare_julia(s; data=:control)
    for control in ([1.], [1., 2., 3.])
        @test transition!(p; control).logdensity == model(position, control)
    end
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON for the JAX entry checks"
    else
        mktempdir() do dir
            write(joinpath(dir, "authored.py"), jax_source(user))
            write(joinpath(dir, "walk.py"), jax_source(s; data=(:control, :noise)))
            write(joinpath(dir, "trajectory.py"), jax_source(hmc(position)))
            write(joinpath(dir, "riemannian.py"), jax_source(rmhmc(position)))
            script = joinpath(@__DIR__, "sampler_entry.py")
            @test success(pipeline(`$python $script $dir`; stdout, stderr))
        end
    end
end

end
