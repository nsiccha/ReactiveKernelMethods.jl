module WarmupHMCFactor

using Test, LinearAlgebra, ReactiveKernelMethods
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

@testset "the four products agree with WarmupHMC matrix expressions" begin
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
        @test RKM._pf_solve_transpose(unit, scale, along, across, gain, x) ≈ C' \ x
        mass = [0.6, 1.2, 0.9]
        @test RKM._pf_velocity(unit, scale, along, across, mass, x) ≈ C * (mass .* (C' * x))
        p = RKM._pf_solve_transpose(unit, scale, along, across, gain, x ./ sqrt.(mass))
        @test dot(p, RKM._pf_velocity(unit, scale, along, across, mass, p)) ≈ dot(x, x)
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
    run!(state, b.method)
    @test read!(state, :evaluations) > 0
    @test all(isfinite, read!(state, :position))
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

end
