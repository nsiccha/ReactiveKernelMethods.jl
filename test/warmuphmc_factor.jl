module WarmupHMCFactor

using Test, LinearAlgebra, ReactiveKernelMethods
import ReactiveKernelsJAX
import ReactiveKernelMethods as RKM
import WarmupHMC as WH
include("warmuphmc_bundle.jl")

const TARGET = gaussian_target(ScaledGaussian([0.75, 1.25, 2.0]))
const SETTINGS = (; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
    segment_evaluations=24, segment_length=8)

# Compare the bytes, including the payload of NaNs, signed zeros and the unused columns of the trace.
bits(x::Number) = bitstring(x)
bits(x::AbstractArray) = (size(x), reinterpret(UInt8, vec(x)))
bits(x::Tuple) = map(bits, x)
function diagonal(; options...)
    prototype = warmuphmc_prototype(Float64, 3; SETTINGS..., options...)
    method = warmuphmc_method(; prototype, value_and_gradient=TARGET)
    state = warmuphmc_state(method, prototype; key=UInt64(17), position=[0.3, -0.4, 0.1], inverse_mass=ones(3))
    carried = warmuphmc_carried(method)
    locals = Tuple(q.name for q in method.method.graph.quantities if isnothing(q.kernel) && q.name ∉ carried)
    program = resolve_method(method.method; valid=carried, outputs=carried, locals)
    for _ in 1:3
        run!(state, method.method)
    end
    @test read!(state, :transitions) > 0
    (; prototype, method, carried, program=program_text(program), state)
end

@testset "omitting metric and choosing the diagonal give the same program, state, draws and export" begin
    a, b = diagonal(), diagonal(; metric=:diagonal)
    @test isequal(a.prototype, b.prototype)
    @test !haskey(a.method.prototypes, :pulled_gradient) && !haskey(a.method.prototypes, :pushed_velocity)
    @test a.carried == b.carried
    @test (a.program == b.program) === true
    @test :draws in a.carried
    @test isempty(filter(n -> bits(read!(a.state, n)) != bits(read!(b.state, n)), a.carried))
    spec(c) = warmuphmc_state_spec(c.method, c.prototype)
    @test isequal(spec(a), spec(b))
    source(c) = jax_source(c.method, c.carried; runtime_checks=:checkify)
    @test (source(a) == source(b)) === true
    start(; options...) = pathfinder_start_method(; value_and_gradient=TARGET, position=zeros(3),
        control=Float64[], rng=random_stream(13), options...)
    old, explicit = start(), start(; metric=:diagonal)
    @test (program_text(old) == program_text(explicit)) === true
    @test (jax_source(old; runtime_checks=:checkify) == jax_source(explicit; runtime_checks=:checkify)) === true
    @test isequal(run!(old), run!(explicit))
    @test_throws ArgumentError start(; metric=:unknown)
    @test_throws ArgumentError warmuphmc_prototype(Float64, 3; metric=:unknown)
end

# Independent oracle for a stretch by a along u. WarmupHMC changes basis by a reflection taking
# e₁ to u, scales the first coordinate, then undoes the reflection. The two stretches below do
# not commute. Padding the history tests the unused columns as well.
function stretch(u, a)
    h = WH.SuccessiveReflections(3)
    push!(h.idxs, collect(1:3))
    push!(h.reflections, normalize([1.0, 0.0, 0.0] - u))
    WH.MatrixFactorization(h, WH.MatrixFactorization(Diagonal([a, 1.0, 1.0]), h'))
end

@testset "the drift, kick and refit agree with WarmupHMC matrix expressions" begin
    u, v = normalize([1.0, 2.0, -0.5]), normalize([-0.5, 1.0, 3.0])
    a, b = 0.5, 3.0
    unit, scale = [0.2, 1.0, 1.7], [1.1, 0.5, 2.0]
    # Conjugate the first stretch by a nonuniform diagonal so transposing a single
    # rank-one update changes its action too.
    d = [1.0, 0.3, 0.7]
    along = hcat(u .* d, v, zeros(3))
    across = hcat((a - 1) * u ./ d, (b - 1) * v, zeros(3))
    gain = [a, b, 1.0]
    left = WH.MatrixFactorization(Diagonal(unit), stretch(v, b))
    right = WH.MatrixFactorization(Diagonal(d), WH.MatrixFactorization(stretch(u, a), Diagonal(scale ./ d)))
    C = WH.MatrixFactorization(left, right)
    for x in ([0.7, -1.3, 0.1], [1.0, 0.0, 0.0])
        @test RKM._pf_apply(unit, scale, along, across, x) ≈ C * x
        @test RKM._pf_transpose(unit, scale, along, across, x) ≈ C' * x
        @test RKM._pf_solve(unit, scale, along, across, gain, x) ≈ C \ x
    end
end

# Test the shared step apart from the tree. A non-symmetric factor and a non-unit
# diagonal distinguish the two products, their order and the frame of the energy.
@kernel transformed(position, momentum, C, m) = begin
    gradient = .-position
    pulled_gradient = transpose(C) * gradient
    velocity = m .* momentum
    pushed_velocity = C * velocity
    energy = (dot(position, position) + dot(momentum, velocity)) / 2
end
@testset "one step holds w, kicks with the pullback and drifts in position coordinates" begin
    q, w = [0.2, 0.7], [-0.5, 1.4]
    C, m, h = [0.4 0.2; -0.3 1.1], [1.5, 0.8], 0.125
    out = (:position, :momentum, :gradient, :energy)
    step = compile_state_transition(transformed, RKM._factor_leapfrog!,
        (; position=q, momentum=w, C, m, step_size=h); outputs=out)
    half = w - (h/2) * (C' * q)
    q1 = q + h * (C * (m .* half))
    w1 = half - (h/2) * (C' * q1)
    result = run!(step)
    @test result.position ≈ q1
    @test result.gradient ≈ -q1
    @test result.momentum ≈ w1
    @test result.energy ≈ (dot(q1, q1) + dot(w1, m .* w1))/2
    back = run!(step; position=q1, momentum=w1, step_size=-h)
    @test back.position ≈ q
    @test back.momentum ≈ w
end

@testset "six moderate stretches can lose a direction" begin
    u = Float32[0.5, 0.5, 0.5, 0.5, 0]
    scale = ones(Float32, 5)
    along = repeat(u, 1, 6)
    resolves(a) = RKM._pf_resolved(scale, along, (a - 1) .* along, fill(a, 6))
    @test resolves(0.25f0)
    @test !resolves(0.0625f0)  # variance 2⁻⁴⁸, all six determinants are positive
    @test !RKM._pf_resolved(scale, along, -along, fill(eps(Float32), 6))
end

# two4. The first step follows u and the second one moves the fifth coordinate.
# Accumulate the target and the projection of each draw in Float64 to measure
# the error in the integrator, with every point, gradient and factor in Float32.
function narrow(r)
    u = [0.5, 0.5, 0.5, 0.5, 0.0]
    function joint(q, control)
        x = Float64.(q)
        a = dot(u, x)
        orthogonal = x .- a .* u
        -Float32((dot(orthogonal, orthogonal) + a^2 / r)/2), Float32.(-orthogonal .- (a/r) .* u)
    end
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding(joint))
    entry = pathfinder_start_method(; metric=:pathfinder, value_and_gradient=target, rng=random_stream(7),
        position=Float32[0.5, 0.5, 0.5, 0.5, 1], control=Float32[], init_radius=nothing, max_iterations=2)
    start = run!(entry)
    @test start.usable && start.pf_active
    @test !iszero(start.pf_along[:, 2])
    pull = RKM._pf_transpose(start.pf_unit, start.pf_scale, start.pf_along, start.pf_across, Float32.(u))
    @test dot(pull, pull) ≈ r rtol=0.1

    # One leaf per transition, with a fixed step and no window boundary. Start
    # at zero so losing the narrow direction gives zero variance, even at full
    # acceptance. The draws are from the actual warm-up tree and refresh.
    n, block = 8192, 128
    proto = warmuphmc_prototype(Float32, 5; metric=:pathfinder, max_tree_depth=1, n_draws=2n,
        n_evaluations=2n, segment_evaluations=block, segment_length=block, stepsize_adaptation_limit=0)
    method = warmuphmc_method(; prototype=proto, value_and_gradient=target)
    for name in (:pulled_gradient, :pushed_velocity)
        example = method.prototypes[name]
        @test example isa Vector{Float32} && axes(example) == axes(proto.position)
    end
    state = warmuphmc_state(method, proto; key=UInt64(79), start=merge(start, (; position=zeros(Float32, 5))))
    assign!(state, :phase, 1)
    assign!(state, :step_size, 0.9f0)
    assign!(state, :logdensity, 0f0)
    assign!(state, :gradient, zeros(Float32, 5))
    draws = Float64[]
    for _ in 1:div(n, block)
        run!(state, method.method)
        @test read!(state, :trace_count) == block
        append!(draws, Float64.(read!(state, :draws))' * u)
    end
    @test read!(state, :restarts) == 0
    @test length(draws) == n
    variance = sum(abs2, draws .- sum(draws)/n)/(n-1)
    @info "Float32 variance along the narrow direction" r ratio=variance/r
    @test variance ≈ r rtol=0.15
end
@testset "Float32 samples the narrow direction of a two-pair fit" begin
    for r in (1e-8, 2e-12)
        narrow(r)
    end
end

@testset "the winning path supplies the factor, including the unit of a retry" begin
    for scales in ([0.75, 1.25, 2.0], [1e-12, 0.5])
        target = gaussian_target(ScaledGaussian(scales))
        d = length(scales)
        start(metric) = pathfinder_start_method(; value_and_gradient=target, position=zeros(d),
            control=Float64[], rng=random_stream(1), metric)
        a, b = start(:diagonal), start(:pathfinder)
        for key in 1:3
            ref, out = map(m -> run!(m; rng=random_stream(key)), (a, b))
            @test all(n -> isequal(ref[n], out[n]), keys(ref))
            @test out.usable && out.pf_active
            if scales[1] < 1e-10
                @test out.refused == 4 && out.pf_unit[1] < 1e-8
            end
            # The squared norm of row i of C is variance i, even when the last
            # path is not the winner. Read one row at a time.
            for i in 1:d
                e = zeros(d)
                e[i] = 1
                row = RKM._pf_transpose(out.pf_unit, out.pf_scale, out.pf_along, out.pf_across, e)
                @test dot(row, row) ≈ ref.inverse_mass[i] rtol=1e-7
            end
        end
    end
    fallback = pathfinder_start_method(; value_and_gradient=gaussian_target(ScaledGaussian([1e-12, 0.5])),
        init_radius=nothing, position=[0.0, 1.5], control=Float64[], rng=random_stream(1), metric=:pathfinder)
    for iters in (0, 100)
        out = run!(fallback; max_iterations=iters, rng=random_stream(1))
        @test out.usable && !out.pf_active
        @test iszero(out.pf_along) && iszero(out.pf_across) && all(isone, out.pf_gain)
        @test all(isone, out.pf_unit) && all(isone, out.pf_scale)
    end
end

@testset "the prototype, method and start agree on the metric" begin
    proto(metric) = warmuphmc_prototype(Float64, 3; SETTINGS..., metric)
    diagonal, factor = proto(:diagonal), proto(:pathfinder)
    build(p) = warmuphmc_method(; prototype=p, value_and_gradient=TARGET)
    a, b = build(diagonal), build(factor)
    path(metric) = run!(pathfinder_start_method(; value_and_gradient=TARGET, position=zeros(3),
        control=Float64[], rng=random_stream(13), metric))
    x, y = path(:diagonal), path(:pathfinder)
    init(m, p, start) = warmuphmc_state(m, p; key=UInt64(17), start)
    @test_throws ArgumentError init(a, factor, y)
    @test_throws ArgumentError init(b, diagonal, x)
    @test_throws ArgumentError init(a, diagonal, y)
    @test_throws ArgumentError init(b, factor, x)
    @test_throws ArgumentError init(b, factor, merge(y, (; usable=false)))
    @test_throws DimensionMismatch init(b, factor, merge(y, (; pf_gain=ones(1))))
    @test_throws ArgumentError init(b, factor, merge(y, (; pf_gain=zeros(6))))
    @test_throws ArgumentError warmuphmc_state(b, factor; key=UInt64(17), position=x.position,
        inverse_mass=x.inverse_mass)
    state = init(b, factor, y)
    @test read!(state, :pf_active)
    @test read!(state, :pf_along) == y.pf_along
    @test read!(state, :pf_along) !== y.pf_along
    C = Matrix(Diagonal(y.pf_scale))
    for (a, v) in zip(eachcol(y.pf_along), eachcol(y.pf_across))
        C = (I + a * v') * C
    end
    C = Diagonal(y.pf_unit) * C
    m = [0.5, 1.0, 1.5]
    assign!(state, :pf_variance, m)
    run!(state, b.method)
    @test read!(state, :evaluations) > 0
    @test all(isfinite, read!(state, :position))
    w = read!(state, :momentum)
    @test read!(state, :velocity) ≈ m .* w
    @test read!(state, :pushed_velocity) ≈ C * (m .* w)
    @test read!(state, :pulled_gradient) ≈ C' * read!(state, :gradient)
    @test read!(state, :energy) ≈ dot(w, m .* w)/2 - read!(state, :logdensity)
    # A fallback is marked even when the method has room for a factor.
    inactive = merge(y, (; pf_active=false))
    plain, retained = init(a, diagonal, x), init(b, factor, inactive)
    run!(plain, a.method)
    run!(retained, b.method)
    for n in (:step_size, :position, :evaluations, :transitions)
        @test bits(read!(plain, n)) == bits(read!(retained, n))
    end
end

@testset "a checked JAX round takes the factor of its own start" begin
    if haskey(ENV, "RK_JAX_PYTHON")
        mktempdir() do directory
            write_gaussian_bundle(directory; dimension=3, SETTINGS..., metric=:pathfinder, starts=true)
            script = joinpath(@__DIR__, "warmuphmc_factor.py")
            cmd = `$(ENV["RK_JAX_PYTHON"]) -B $script $directory`
            @test success(pipeline(addenv(cmd, "JAX_PLATFORMS" => "cpu"); stdout, stderr))
        end
    else
        @test_skip "set RK_JAX_PYTHON for the emitted Pathfinder metric"
    end
end

@testset "a JAX restart that changes the centring leaves the diagonal's chain" begin
    if haskey(ENV, "RK_JAX_PYTHON")
        mktempdir() do directory
            for metric in (:pathfinder, :diagonal)
                write_one_cell_bundle(joinpath(directory, string(metric)); SETTINGS..., metric,
                    starts=metric === :pathfinder)
            end
            script = joinpath(@__DIR__, "warmuphmc_factor_centring.py")
            cmd = `$(ENV["RK_JAX_PYTHON"]) -B $script $directory`
            @test success(pipeline(addenv(cmd, "JAX_PLATFORMS" => "cpu"); stdout, stderr))
        end
    else
        @test_skip "set RK_JAX_PYTHON for the emitted Pathfinder metric"
    end
end

end
