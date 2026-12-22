# The SVI iteration's row of `sampler_forms.jl`: Gaussian stations, the
# problem of `brm_svi_iteration.jl` at a smaller size. BRM builds the
# optimizer's first state and its first draws; its ReactiveKernels extension
# holds the kernels the method is composed from.
import BayesianRegressionModels as BRM
using ReactiveKernelsPPL, ReactiveKernelsDistributionKernels

struct FormStations{T<:NamedTuple}
    globals::Vector{Int}
    units::Vector{Vector{Int}}
    plan::T
    plans::Vector{T}
    work::Vector{Nothing}
    sd_prior::Vector{Float64}
    touched::Vector{Vector{Int}}
    prior::Nothing
end

svi_global_term(g) = (-sum(abs2, g) / 2, -g)
# Station `i` at the point `z`: every station reads every global.
function svi_station_term(i, g, z)
    residual = z .- i / 3 .- sum(g)
    score = (1 + i / 4) .* residual
    (-dot(residual, score) / 2, -score, fill(sum(score), length(g)))
end
function svi_station_terms(g, points, batch)
    terms = [svi_station_term(i, g, points[:, j, k]) for j in axes(points, 2), (k, i) in enumerate(batch)]
    (first.(terms), stack(getindex.(terms, 2)), stack(last.(terms)))
end
BRM._brm_svi_unit_touched(t::FormStations, i) = t.touched[i]
BRM._brm_svi_global_term(::FormStations, g) = svi_global_term(g)
function BRM._brm_svi_unit_term!(gg, gz, ::FormStations, i, g, z, plan, work)
    value, local_gradient, global_gradient = svi_station_term(i, g, z)
    gg .= global_gradient
    gz .= local_gradient
    value
end

const SVI_PYTHON = """
def global_term(g):
    return -jnp.vdot(g, g) / 2, -g

def station_terms(g, points, batch):
    residual = points - batch[None, None, :] / 3 - jnp.sum(g)
    score = (1 + batch[None, None, :] / 4) * residual
    values = -jnp.sum(residual * score, axis=0) / 2
    shared = jnp.sum(score, axis=0)[None, :, :] * jnp.ones((g.shape[0], 1, 1), dtype=g.dtype)
    return values, -score, shared

bindings = dict(global_term=global_term, station_terms=station_terms)
"""

# One exploring iteration of three stations of dimension 2 with two globals,
# in batches of two: the method, its entry values, and a prototype of every
# quantity, found by running the method's kernels in order.
function svi_case()
    N, B, d, D = 3, 2, 2, 2
    units = [collect(D+(i-1)*d+1:D+i*d) for i in 1:N]
    plan = (; footprints=[vcat(1:D, u) for u in units])
    t = FormStations(collect(1:D), units, plan, [plan], [nothing], [0.3, 0.7], [[1, 2] for _ in 1:N], nothing)
    c = BRM._brm_svi_controls(N; batch_size=B, max_iterations=100, lr_global=0.02, unit_step=0.1,
        polish_lr=0.01, window=10, patience=2, min_windows=10, polish_windows=5, stationarity=false,
        unit_curvature=:orthogonal, unit_sampling=:work, sd_bound=1.0)
    q = BRM._brm_svi_params(t, [-0.2, 0.3], BRM.LowRankGlobal(1); global_scale=0.4, unit_scale=0.8,
        unit_dense_limit=64, unit_rank=0)
    q.Β .= 0.12
    run = BRM._brm_svi_run(Xoshiro(81), q, c, t)
    built = minibatch_svi_method(BRM._rk_svi_kernels();
        global_term=BlackBoxKernel(:global_term; native=NativeBinding(svi_global_term)),
        station_terms=BlackBoxKernel(:station_terms; native=NativeBinding(svi_station_terms)),
        globals=D, rank=size(q.Β, 2), unit_dimension=d, units=N, batch_size=B)
    draw = only(BRM._brm_svi_iteration_draws(t, run, c, :exploring, 1; rng=copy(run.rng)))
    opt = BRM._brm_svi_iteration_controls(run, c, :exploring, run.iteration + 1)
    indices = draw.batch.indices
    slots = [min(k, length(indices)) for k in 1:B]
    mask = [k <= length(indices) for k in 1:B]
    adam = run.adam
    width = 2D + length(q.Β) + (opt.whiten ? size(q.Β, 2) : 0)
    grown(x) = vcat(x, zeros(width - length(x)))
    inputs = (; mean=copy(q.μ), log_scale=copy(q.ρ), loading=copy(q.Β), moment=grown(adam.m),
        variance=grown(adam.v), step_count=adam.t, clipped=adam.clipped, unit_mean=stack(q.M),
        unit_root=stack(q.U), unit_precision=stack(q.Λ), unit_entropy=copy(run.unit_entropy),
        entropy_sum=run.entropy_sum, batch=indices[slots], mask, weights=mask .* draw.batch.weights[slots],
        draw.epsilon, draw.eta,
        normals=stack(u isa AbstractVector ? reshape(u, length(u), 1) : u for u in draw.units[slots]),
        unit_ids=collect(1:N), rate=opt.lr, unit_rate=opt.β, opt.whiten, opt.rank_step,
        positive=opt.positive_part, sd_bound=opt.sd_bound .* t.sd_prior, beta1=adam.β1, beta2=adam.β2,
        clip_multiplier=BRM._BRM_SVI_GLOBAL_CLIP, unit_trust=BRM._BRM_SVI_UNIT_TRUST,
        mean_trust=BRM._BRM_SVI_UNIT_MEAN_TRUST)
    values = Dict{Symbol,Any}(pairs(inputs))
    for node in built.method.body.instructions
        result = invoke_kernel(node.kernel, map(n -> values[n], node.inputs)...)
        for (name, value) in zip(node.outputs, length(node.outputs) == 1 ? (result,) : result)
            values[name] = value
        end
    end
    (; built.program, prototypes=(; values...))
end
