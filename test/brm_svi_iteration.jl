# Run with the BRM + ReactiveKernels extension and PythonCall installed.
module BRMSVIIterationTests
using Test, Random, LinearAlgebra
using ReactiveKernelMethods, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels, PythonCall
import ReactiveKernels
import BayesianRegressionModels as BRM
const RKM = ReactiveKernelMethods

struct GaussianStations
    globals::Vector{Int}
    units::Vector{Vector{Int}}
    plan::NamedTuple
    plans::Vector{NamedTuple}
    work::Vector{Nothing}
    sd_prior::Vector{Float64}
end

global_term(g) = (-sum(abs2, g) / 2, -g)
function station_term(i, g, z)
    isempty(z) && return (i * sum(g), Float64[], fill(Float64(i), length(g)))
    residual = z .- i / 3 .- sum(g)
    score = (1 + i / 4) .* residual
    (-dot(residual, score) / 2, -score, fill(sum(score), length(g)))
end
BRM._brm_svi_global_term(::GaussianStations, g) = global_term(g)
function BRM._brm_svi_unit_term!(gg, gz, ::GaussianStations, i, g, z, plan, work)
    value, local_gradient, global_gradient = station_term(i, g, z)
    gg .= global_gradient
    gz .= local_gradient
    value
end
function station_terms(g, points, batch)
    terms = [station_term(i, g, points[:,j,k]) for j in axes(points, 2), (k,i) in enumerate(batch)]
    (first.(terms), stack(getindex.(terms, 2)), stack(last.(terms)))
end

function state(run)
    q, a = run.q, run.adam
    factors = if first(q.unit_opt) === nothing
        (; unit_root=stack(q.U), unit_precision=stack(q.Λ))
    else
        (; unit_log_scale=stack(x.factor.ρ for x in q.Λ), unit_loading=stack(x.factor.Β for x in q.Λ))
    end
    (; mean=copy(q.μ), log_scale=copy(q.ρ), loading=copy(q.Β), moment=copy(a.m),
       variance=copy(a.v), step_count=a.t, clipped=a.clipped, unit_mean=stack(q.M),
       factors..., unit_entropy=copy(run.unit_entropy),
       entropy_sum=run.entropy_sum)
end

# Every intermediate's prototype is observable on this straight-line method.
function compile_iteration(built, inputs)
    values = Dict{Symbol,Any}(pairs(inputs))
    for node in built.method.body.instructions
        args = map(n -> values[n], node.inputs)
        result = invoke_kernel(node.kernel, args...)
        for (name, v) in zip(node.outputs, length(node.outputs) == 1 ? (result,) : result)
            values[name] = v
        end
    end
    prepare_julia(built.program, (; values...))
end

function device_transition(built)
    source = RKM.jax_source(built.program)
    scope = pydict()
    pybuiltins.exec(source, scope)
    pybuiltins.exec("""
import jax
import jax.numpy as jnp
def global_term(g):
    return -jnp.vdot(g, g) / 2, -g
def station_terms(g, points, batch):
    if points.shape[0] == 0:
        values = batch[None, :] * jnp.sum(g)
        return values, points, jnp.broadcast_to(batch, (len(g), *values.shape)).astype(g.dtype)
    residual = points - batch[None, None, :] / 3 - jnp.sum(g)
    score = (1 + batch[None, None, :] / 4) * residual
    values = -jnp.sum(residual * score, axis=0) / 2
    shared = jnp.broadcast_to(jnp.sum(score, axis=0), (len(g), *values.shape))
    return values, -score, shared
step = jax.jit(bind(global_term=global_term, station_terms=station_terms).transition)
""", scope)
    scope["step"]
end

function check(family, curvature; unit_rank=nothing, dimension=3)
    structured = !isnothing(unit_rank)
    N, B, d, D = 5, 3, dimension, 2
    units = [collect(D+(i-1)*d+1:D+i*d) for i in 1:N]
    plan = (; footprints=[vcat(1:D, u) for u in units])
    t = GaussianStations(collect(1:D), units, plan, [plan], [nothing], [0.3,0.7])
    c = BRM._brm_svi_controls(N; batch_size=B, max_iterations=100, lr_global=0.02,
        unit_step=0.1, polish_lr=0.01, window=10, patience=2, min_windows=10, polish_windows=5,
        stationarity=false, unit_curvature=curvature, unit_sampling=:work, sd_bound=1.0)
    q = BRM._brm_svi_params(t, [-0.2, 0.3], family; global_scale=0.4, unit_scale=0.8,
        unit_dense_limit=structured ? 0 : 64, unit_rank=something(unit_rank, 0))
    if structured
        for x in q.Λ
            x.factor.Β .= 0.09
        end
    end
    q.Β .= 0.12
    run = BRM._brm_svi_run(Xoshiro(81), q, c, t)
    built = minibatch_svi_method(BRM._rk_svi_kernels();
        global_term=BlackBoxKernel(:global_term; native=NativeBinding(global_term)),
        station_terms=BlackBoxKernel(:station_terms; native=NativeBinding(station_terms)),
        structured, orthogonal=curvature === :orthogonal, globals=D, rank=size(q.Β,2), unit_dimension=d, units=N, batch_size=B)
    compiled = device = nothing
    np = pyimport("numpy")
    for phase in (:exploring, :exploring, :settling)
        next_rng = copy(run.rng)
        draw = only(BRM._brm_svi_iteration_draws(t, run, c, phase, 1; rng=next_rng))
        opt = BRM._brm_svi_iteration_controls(run, c, phase, run.iteration+1)
        indices = draw.batch.indices
        slots = [min(k, length(indices)) for k in 1:B]
        mask = [k <= length(indices) for k in 1:B]
        unit_inputs = if structured
            selected = q.unit_opt[indices[slots]]
            (; unit_moment=stack(o.m for o in selected), unit_variance=stack(o.v for o in selected),
                unit_count=[o.t for o in selected], structured_rate=opt.structured_step, opt.structured_rank)
        else
            (;)
        end
        clipped_before = structured ? [o.clipped for o in q.unit_opt[indices[slots]]] : Int[]
        normals = structured ? stack(draw.units[slots]) : stack(u isa AbstractVector ? reshape(u, length(u), 1) : u for u in draw.units[slots])
        inputs = (; state(run)..., unit_inputs..., batch=indices[slots], mask, weights=mask .* draw.batch.weights[slots],
            draw.epsilon, draw.eta, normals, unit_ids=collect(1:N),
            rate=opt.lr, unit_rate=opt.β, opt.whiten, opt.rank_step, positive=opt.positive_part,
            sd_bound=opt.sd_bound .* t.sd_prior, beta1=run.adam.β1, beta2=run.adam.β2,
            clip_multiplier=BRM._BRM_SVI_GLOBAL_CLIP, unit_trust=BRM._BRM_SVI_UNIT_TRUST,
            mean_trust=BRM._BRM_SVI_UNIT_MEAN_TRUST)
        BRM._brm_svi_numerical_step!(run, t, c, phase)
        @test rand(copy(next_rng), UInt64) == rand(copy(run.rng), UInt64)
        unit_expected = if structured
            selected = q.unit_opt[indices[slots]]
            (stack(o.m for o in selected), stack(o.v for o in selected), [o.t for o in selected],
                [o.clipped for o in selected] .> clipped_before)
        else
            ()
        end
        expected = (state(run)..., last(run.trace), unit_expected...)
        @test length(expected) == length(built.outputs)
        args = Tuple(inputs[n] for n in built.inputs)
        check_result(result) = foreach(zip(built.outputs, result, expected)) do (name, actual, reference)
            @testset "$name" begin
                @test actual ≈ reference atol=2e-11 rtol=2e-11
            end
        end
        check_result(run_resolved(built.program, args...))
        compiled === nothing && (compiled = compile_iteration(built, inputs))
        destinations = map(x -> x isa AbstractArray ? similar(x) : nothing, expected)
        check_result(transition!(compiled, destinations, nothing, args...))
        device === nothing && (device = device_transition(built))
        pyresult = device((np.asarray(x) for x in args)...)
        actual = map(zip(pyresult, expected)) do (x, ref)
            ref isa Number ? pyconvert(typeof(ref), x.item()) : pyconvert(typeof(ref), np.asarray(x))
        end
        check_result(actual)
    end
end

# The Gaussian station problem behind the device-runner checks: by default
# three dense dimensions (including zero) and a structured bucket, with linear
# coupling. The model labels are one-based in the original fit.
function station_fixture(; dimensions=[3, 1, 0, 3, 2], unit_dense_limit=2)
    N, B, D = length(dimensions), 3, 2
    stops = D .+ cumsum(dimensions)
    units = [collect(last-d+1:last) for (last,d) in zip(stops, dimensions)]
    plan = (; footprints=[vcat(1:D, u) for u in units])
    t = GaussianStations(collect(1:D), units, plan, [plan], [nothing], [0.3,0.7])
    c = BRM._brm_svi_controls(N; batch_size=B, max_iterations=100, lr_global=0.02, unit_step=0.1,
        polish_lr=0.01, window=10, patience=2, min_windows=10, polish_windows=5,
        stationarity=true, unit_curvature=:orthogonal, unit_sampling=:work, sd_bound=1.0)
    q = BRM._brm_svi_params(t, [-0.2, 0.3], BRM.LowRankGlobal(1); global_scale=0.4,
        unit_scale=0.8, unit_dense_limit, unit_rank=1)
    q.Β .= 0.12
    for f in q.Λ
        f isa BRM._BRMSVIUnitPrecision && (f.factor.Β .= 0.09)
    end
    _, q = BRM._brm_svi_with_coupling(t, q, BRM.LinearCoupling())
    # Partial rows exercise low-rank block geometry; dense stations use all rows.
    for i in findall(==(3), dimensions)
        q.coupling.rows[i] = [1, 3]
        q.coupling.V[i] = q.coupling.V[i][[1,3], :]
        q.coupling.noise[i] = q.coupling.noise[i][[1,3]]
    end
    foreach(V -> fill!(V, 0.05), q.coupling.V)
    ref = BRM._brm_svi_run(Xoshiro(123), q, c, t)
    run = deepcopy(ref)
    draws(args...; kwargs...) = BRM._brm_svi_iteration_draws(t, args...; kwargs...)
    p = (; t.globals, t.units, t.sd_prior, point=zeros(last(stops)), centering=nothing,
        iteration_draws=draws, iteration_controls=BRM._brm_svi_iteration_controls,
        kernels=BRM._rk_svi_kernels(), global_clip=BRM._BRM_SVI_GLOBAL_CLIP,
        unit_trust=BRM._BRM_SVI_UNIT_TRUST, unit_mean_trust=BRM._BRM_SVI_UNIT_MEAN_TRUST,
        coupling_trust=BRM._BRM_SVI_COUPLING_TRUST)
    owner = zeros(Int, last(stops))
    for (i, u) in enumerate(units)
        owner[u] .= i
    end
    (; N, D, t, c, p, ref, run, owner)
end

# Bind the Gaussian station model of `f` and pass its device program on.
function with_station_program(body, f)
    (; D, owner, p, run, c) = f
    ext = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)
    py = ext._jax_runtime()
    mktempdir() do dir
        path = joinpath(dir, "gaussian.py")
        write(path, """
import jax.numpy as jnp
DATA = ()
def prepare_data(): return {}
def prepare_partition(prepared, owners): return {"owners": jnp.asarray(owners)}
def global_log_density(point, **_): return -jnp.vdot(point[:$D], point[:$D]) / 2
def unit_log_density(point, label, owners):
    mask = owners == label
    g = jnp.sum(point[:$D])
    residual = jnp.where(mask, point - label / 3 - g, 0.)
    return jnp.where(jnp.any(mask), -(1 + label / 4) * jnp.vdot(residual, residual) / 2, label * g)
""")
        body(ext._svi_bind(py, py.modules.load_module(path), pydict(), py.np.asarray(owner), p, run, c, dir), ext, py)
    end
end

# A single checkpoint advanced through all three phases against native BRM.
function check_buckets()
    f = station_fixture()
    (; N, t, c, p, ref, run) = f
    with_station_program(f) do program, ext, py
        @test length(program.buckets) == 4
        ext._svi_advance(program, py, p, run, c) do step!, sync!
            for (phase, count) in ((:exploring, 4), (:settling, 2), (:polishing, 3))
                if phase === :polishing
                    for r in (run,ref)
                        BRM._brm_svi_start_polishing!(r, r.q, r.iteration)
                    end
                end
                for _ in 1:count
                    BRM._brm_svi_numerical_step!(ref, t, c, phase)
                end
                step!(count, phase)
                sync!(:state)
                @test run.trace ≈ ref.trace
                @test run.q.μ ≈ ref.q.μ
                @test run.q.ρ ≈ ref.q.ρ
                @test run.q.Β ≈ ref.q.Β
                @test run.adam.m ≈ ref.adam.m
                @test run.adam.v ≈ ref.adam.v
                @test run.unit_entropy ≈ ref.unit_entropy
                @test run.entropy_sum ≈ ref.entropy_sum
                @test run.sampling.visits == ref.sampling.visits
                @test run.sampling.draws == ref.sampling.draws
                @test run.averaged_through == ref.averaged_through
                @test rand(copy(run.rng), UInt64, 64) == rand(copy(ref.rng), UInt64, 64)
                for i in 1:N
                    @test run.q.M[i] ≈ ref.q.M[i]
                    @test run.q.coupling.V[i] ≈ ref.q.coupling.V[i]
                    @test run.q.coupling.noise[i] ≈ ref.q.coupling.noise[i]
                    @test run.q.coupling.updates[i] == ref.q.coupling.updates[i]
                    phase === :polishing && (@test run.average.coupling.V[i] ≈ ref.average.coupling.V[i])
                    @test run.sampling.stationarity.units[i].values ≈ ref.sampling.stationarity.units[i].values nans=true
                    if isnothing(run.q.unit_opt[i])
                        @test run.q.U[i] ≈ ref.q.U[i]
                        @test run.q.Λ[i] ≈ ref.q.Λ[i]
                        phase === :polishing && (@test run.average.Λ[i] ≈ ref.average.Λ[i])
                    else
                        @test run.q.Λ[i].factor.ρ ≈ ref.q.Λ[i].factor.ρ
                        @test run.q.Λ[i].factor.Β ≈ ref.q.Λ[i].factor.Β
                        @test run.q.unit_opt[i].m ≈ ref.q.unit_opt[i].m
                        @test run.q.unit_opt[i].v ≈ ref.q.unit_opt[i].v
                        @test run.q.unit_opt[i].t == ref.q.unit_opt[i].t
                        @test run.q.unit_opt[i].clipped == ref.q.unit_opt[i].clipped
                        if phase === :polishing
                            @test run.average.Λ[i].factor.ρ ≈ ref.average.Λ[i].factor.ρ
                            @test run.average.Λ[i].factor.Β ≈ ref.average.Λ[i].factor.Β
                        end
                    end
                end
            end
        end
    end
end

# BRM 0.2.382 and later: its diagonal-plus-low-rank kernels are valid while
# `narrow_geometry` is false. The runner stops at the first update that reads a
# narrow factor (the global one, or a structured unit that update steps), names
# it, and records nothing of the block, so the host keeps its previous state.
function check_narrow_geometry()
    if !haskey(BRM._rk_svi_kernels(), :narrow_geometry)
        @test_skip "this BayesianRegressionModels has no narrow_geometry kernel"
        return
    end
    structured(run) = findall(f -> f isa BRM._BRMSVIUnitPrecision, run.q.Λ)
    first_visit(f, unit) = findfirst(d -> unit in d.batch.indices,
        f.p.iteration_draws(f.run, f.c, :exploring, 8; rng=copy(f.run.rng)))
    # One bucket of structured stations, and the mixed buckets above.
    for layout in ((; dimensions=[2, 2, 2, 2, 2], unit_dense_limit=0), (;)), factor in (:global, :unit)
        f = station_fixture(; layout...)
        run = f.run
        if factor === :global
            run.q.ρ .= -20.0
            expected, update = "the global factor", 1
        else
            # The structured station whose first visit comes latest in the block.
            visits = [(something(first_visit(f, i), 0), i) for i in structured(run)]
            update, unit = maximum(visits)
            @test update > 0
            run.q.Λ[unit].factor.ρ .= -20.0
            @test first_visit(f, unit) == update
            expected = "the factor of unit $unit"
        end
        before = deepcopy(run)
        err = with_station_program(f) do program, ext, py
            try
                ext._svi_advance(program, py, f.p, run, f.c) do step!, _
                    step!(8, :exploring)
                end
                nothing
            catch e
                e
            end
        end
        @test err isa ErrorException
        @test occursin("cannot continue at iteration $(before.iteration + update - 1). ", err.msg)
        @test occursin("scale of $expected is so small", err.msg)
        @test run.iteration == before.iteration && run.trace == before.trace
        @test run.sampling.visits == before.sampling.visits
        @test run.q.μ == before.q.μ && run.q.ρ == before.q.ρ
        @test rand(copy(run.rng), UInt64, 8) == rand(copy(before.rng), UInt64, 8)
    end
end

pyimport("jax").config.update("jax_enable_x64", true)
@testset "BRM Gaussian station iteration" begin
    for family in (BRM.MeanFieldGlobal(), BRM.LowRankGlobal(1)), curvature in (:orthogonal, :pair)
        @testset "$(typeof(family)) $curvature" begin
            check(family, curvature)
        end
    end
    @testset "mixed station buckets" begin
        check_buckets()
    end
    @testset "narrow geometry stops the device runner" begin
        check_narrow_geometry()
    end
    @testset "promoted local coordinates" begin
        check(BRM.MeanFieldGlobal(), :orthogonal; dimension=0)
    end
    for rank in (0, 2)
        @testset "structured local rank $rank" begin
            check(BRM.LowRankGlobal(1), :pair; unit_rank=rank)
        end
    end
end
end
