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
    (; mean=copy(q.μ), log_scale=copy(q.ρ), loading=copy(q.Β), moment=copy(a.m),
       variance=copy(a.v), step_count=a.t, clipped=a.clipped, unit_mean=stack(q.M),
       unit_root=stack(q.U), unit_precision=stack(q.Λ), unit_entropy=copy(run.unit_entropy),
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
    residual = points - batch[None, None, :] / 3 - jnp.sum(g)
    score = (1 + batch[None, None, :] / 4) * residual
    values = -jnp.sum(residual * score, axis=0) / 2
    shared = jnp.broadcast_to(jnp.sum(score, axis=0), (len(g), *values.shape))
    return values, -score, shared
step = jax.jit(bind(global_term=global_term, station_terms=station_terms).transition)
""", scope)
    scope["step"]
end

function check(family, curvature)
    N, B, d, D = 5, 3, 3, 2
    units = [collect(D+(i-1)*d+1:D+i*d) for i in 1:N]
    plan = (; footprints=[vcat(1:D, u) for u in units])
    t = GaussianStations(collect(1:D), units, plan, [plan], [nothing], [0.3,0.7])
    c = BRM._brm_svi_controls(N; batch_size=B, max_iterations=100, lr_global=0.02,
        unit_step=0.1, polish_lr=0.01, window=10, patience=2, min_windows=10, polish_windows=5,
        stationarity=false, unit_curvature=curvature, unit_sampling=:work, sd_bound=1.0)
    q = BRM._brm_svi_params(t, [-0.2, 0.3], family; global_scale=0.4, unit_scale=0.8)
    q.Β .= 0.12
    run = BRM._brm_svi_run(Xoshiro(81), q, c, t)
    built = minibatch_svi_method(BRM._rk_svi_kernels();
        global_term=BlackBoxKernel(:global_term; native=NativeBinding(global_term)),
        station_terms=BlackBoxKernel(:station_terms; native=NativeBinding(station_terms)),
        orthogonal=curvature === :orthogonal, globals=D, rank=size(q.Β,2), unit_dimension=d, units=N, batch_size=B)
    compiled = device = nothing
    np = pyimport("numpy")
    for phase in (:exploring, :exploring, :settling)
        next_rng = copy(run.rng)
        draw = only(BRM._brm_svi_iteration_draws(t, run, c, phase, 1; rng=next_rng))
        opt = BRM._brm_svi_iteration_controls(run, c, phase, run.iteration+1)
        indices = draw.batch.indices
        slots = [min(k, length(indices)) for k in 1:B]
        mask = [k <= length(indices) for k in 1:B]
        inputs = (; state(run)..., batch=indices[slots], mask, weights=mask .* draw.batch.weights[slots],
            draw.epsilon, draw.eta, normals=stack([reshape(u, d, :) for u in draw.units[slots]]), unit_ids=collect(1:N),
            rate=opt.lr, unit_rate=opt.β, opt.whiten, opt.rank_step, positive=opt.positive_part,
            sd_bound=opt.sd_bound .* t.sd_prior, beta1=run.adam.β1, beta2=run.adam.β2,
            clip_multiplier=BRM._BRM_SVI_GLOBAL_CLIP, unit_trust=BRM._BRM_SVI_UNIT_TRUST,
            mean_trust=BRM._BRM_SVI_UNIT_MEAN_TRUST)
        BRM._brm_svi_numerical_step!(run, t, c, phase)
        @test rand(copy(next_rng), UInt64) == rand(copy(run.rng), UInt64)
        expected = (state(run)..., last(run.trace))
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

pyimport("jax").config.update("jax_enable_x64", true)
@testset "BRM Gaussian station iteration" begin
    for family in (BRM.MeanFieldGlobal(), BRM.LowRankGlobal(1)), curvature in (:orthogonal, :pair)
        @testset "$(typeof(family)) $curvature" begin
            check(family, curvature)
        end
    end
end
end
