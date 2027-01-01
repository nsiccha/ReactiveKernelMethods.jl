# Probe both estimates before combining them with the loss improvement.
# The production window supplies the start and tolerance itself.
import ReactiveKernels as RK
import ReactiveKernelsJAX
@RK.kernel probe_shape(a::Vector{Float64}, b::Vector{Float64}, H::Matrix{Float64},
        start::Vector{Float64}, rtol::Float64) = begin
    A = RKM._metric_frame(1, H, 0, a, a, a)
    B = RKM._metric_frame(1, H, 0, b, b, b)
    pair = RKM._shape_estimates(A, B, nothing, start, rtol)
    (f, f_ok) = pair.forward
    (g, g_ok) = pair.backward
    evidence = RKM._shape_evidence(10.0, pair.forward, pair.backward)
end

@testset "residual checks and missing directions" begin
    want = (:f, :f_ok, :g, :g_ok, :evidence)
    probe = RK.prepare(probe_shape; want)
    for T in (Float32, Float64), d in (1, 2, 5)
        v = ones(T, d)
        A = RKM._metric_frame(1, zeros(T, d, 1), 0, v, v, v)
        B = (; A..., variance=4v)
        start = RKM._shape_start(v)
        @test start isa Vector{T} && start ≈ T[1 + (i-1)/d for i in 1:d]
        result = RKM._shape_estimates(A, B, nothing, start, sqrt(eps(T)))
        @test last(result.forward) && last(result.backward)
        @test first(result.forward) ≈ 4 && first(result.backward) ≈ 0.25
        @test RKM._shape_change(T(10), A, B, nothing) ≈ 1
    end
    d = 6
    a, b, H = ones(d), collect(1.:d).^2, zeros(d, 1)
    start = RKM._shape_start(a)
    # The first basis vector misses the leading direction exactly. Both
    # residuals pass but the apparent condition is 1 instead of 6.
    @test probe(a, b, H, [1.; zeros(d - 1)], 1e-8) == (1., true, 1., true, 1.)
    @test last(probe(a, b, H, start, 1e-8)) ≈ d
    for (values, tol) in ((zeros(d), 1e-8), (b, 0.0))
        f, ok, g, reverse_ok, evidence = probe(a, values, H, start, tol)
        @test !ok && isnan(f)
        @test !reverse_ok && isnan(g)
        @test evidence == 1
    end
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to test the two estimates in JAX"
    else
        mktempdir() do dir
            write(joinpath(dir, "probe.py"), RK.jax_source(probe_shape; want))
            script = joinpath(@__DIR__, "reflection_shape.py")
            @test success(pipeline(`$python -B $script $dir`; stdout, stderr))
        end
    end
end
