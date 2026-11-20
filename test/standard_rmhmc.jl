module TestRiemannianHMC
using Test, LinearAlgebra, Random, ReactiveKernelMethods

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
    s_rng = riemannian_hmc(density,metric;bad_inputs...)
    a = run!(s_rng,MersenneTwister(109))
    b = transition!(prepare_julia(s_rng),MersenneTwister(109))
    @test a.position ≈ b.position && a.accepted == b.accepted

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
    small_run = transition!(prepare_julia(small))
    @test small_run.accepted && small_run.reversible
    @test eltype(small_run.position) === typeof(small_run.logdensity) === Float32
    @test small_run.position ≈ q1 atol=1e-4
    @test small_run.momentum ≈ p1 atol=1e-4

    if !isempty(get(ENV,"RK_JAX_PYTHON",""))
        mktempdir() do dir
            for T in (Float32, Float64)
                st = riemannian_hmc(density,metric;position=T.(q),noise=T.(noise),
                    uniform=T(0),step_size=T(h),n_steps=3)
                write(joinpath(dir,"rmhmc_$(T).py"),jax_source(st))
            end
            cmd = `$(ENV["RK_JAX_PYTHON"]) $(joinpath(@__DIR__,"standard_rmhmc.py")) $dir`
            pythonpath = joinpath(dirname(@__DIR__),"python") * ":" * get(ENV,"PYTHONPATH","")
            @test success(addenv(cmd,"PYTHONPATH"=>pythonpath))
        end
    end
end
end
