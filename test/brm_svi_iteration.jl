# Run with the BRM + ReactiveKernels extension and PythonCall installed.
module BRMSVIIterationTests
using Test, Random, LinearAlgebra
using ReactiveKernelMethods, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels, PythonCall
import ReactiveKernelsJAX
import ReactiveKernels
import BayesianRegressionModels as BRM
const RKM = ReactiveKernelMethods

# Runs `f` with the hand-written station term of a fit, and with the generated one,
# whose derivative is built with Enzyme. It is loaded here and not above: the sets
# before the first of these show that a fit by default does not need it.
function with_both_terms(f)
    chosen = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)._SVI_GENERATED_TERMS
    before = chosen[]
    try
        for generated in (false, true)
            generated && @eval import Enzyme
            chosen[] = generated
            @testset "$(generated ? "generated" : "hand-written") station term" begin
                Base.invokelatest(f)
            end
        end
    finally
        chosen[] = before
    end
end

struct GaussianStations{T<:NamedTuple,P}
    globals::Vector{Int}
    units::Vector{Vector{Int}}
    plan::T
    plans::Vector{T}
    work::Vector{Nothing}
    sd_prior::Vector{Float64}
    touched::Vector{Vector{Int}}
    prior::P
end

global_term(g) = (-sum(abs2, g) / 2, -g)
function station_term(t, i, g, z)
    reads = t.touched[i]
    total = sum(g[reads])
    gg = zeros(length(g))
    if isempty(z)
        gg[reads] .= i
        return (i * total, Float64[], gg)
    end
    residual = z .- i / 3 .- total
    score = (1 + i / 4) .* residual
    gg[reads] .= sum(score)
    (-dot(residual, score) / 2, -score, gg)
end
BRM._brm_svi_unit_touched(t::GaussianStations, i) = t.touched[i]
BRM._brm_svi_global_term(t::GaussianStations, g) = isnothing(t.prior) ? global_term(g) :
    BRM._brm_svi_global_term(t.prior, t, g)
function BRM._brm_svi_unit_term!(gg, gz, t::GaussianStations, i, g, z, plan, work)
    value, local_gradient, global_gradient = station_term(t, i, g, z)
    gg .= global_gradient
    gz .= local_gradient
    if !isnothing(t.prior) && t.prior.carried[i]
        value += BRM._brm_svi_unit_prior!(gg, gz, t.prior, t, i, g, z)
    end
    value
end
function station_terms(t, g, points, batch)
    terms = [station_term(t, i, g, points[:,j,k]) for j in axes(points, 2), (k,i) in enumerate(batch)]
    (first.(terms), stack(getindex.(terms, 2)), stack(last.(terms)))
end

# With RKM_SVI_STATE_BITS naming a file, each check of the device program
# appends a digest of the bits of its results, one line per value. Two
# revisions of the program write the same file exactly when they compute the
# same bits. The digest is Julia's `hash`, so compare files of one Julia version.
# The file is a record: no test reads it, and equal bits are no condition. The
# checks below compare within the tolerances they state.
bits(x::Float64, h::UInt) = hash(reinterpret(UInt64, x), h)
bits(x::Float32, h::UInt) = hash(reinterpret(UInt32, x), h)
bits(x::Union{Integer,Symbol,AbstractString,Nothing}, h::UInt) = hash(x, h)
bits(::Union{Function,Type,Module}, h::UInt) = h
bits(x::AbstractArray, h::UInt) = foldl((h, v) -> bits(v, h), x; init=hash(size(x), h))
bits(x::Union{Tuple,NamedTuple}, h::UInt) = foldl((h, v) -> bits(v, h), x; init=hash(length(x), h))
bits(x::AbstractDict, h::UInt) = foldl((h, k) -> bits(x[k], bits(k, h)), sort!(collect(keys(x)); by=repr); init=h)
bits(x, h::UInt) = foldl((h, n) -> isdefined(x, n) ? bits(getfield(x, n), h) : h, fieldnames(typeof(x)); init=h)
function record_bits(label, values)
    path = get(ENV, "RKM_SVI_STATE_BITS", "")
    isempty(path) && return
    open(path, "a") do io
        for name in propertynames(values)
            println(io, label, '\t', name, '\t', string(bits(getproperty(values, name), zero(UInt)); base=16))
        end
    end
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

function device_transition(built, t)
    source = RKM.jax_source(built.program)
    scope = pydict()
    scope["reads"] = pyimport("numpy").asarray([p in row for p in t.globals, row in t.touched])
    pybuiltins.exec(source, scope)
    pybuiltins.exec("""
import jax
import jax.numpy as jnp
def global_term(g):
    return -jnp.vdot(g, g) / 2, -g
def station_terms(g, points, batch):
    touched = jnp.asarray(reads)[:, batch - 1]
    total = g @ touched
    if points.shape[0] == 0:
        values = batch[None, :] * total
        return values, points, (batch * touched)[:, None, :].astype(g.dtype)
    residual = points - batch[None, None, :] / 3 - total
    score = (1 + batch[None, None, :] / 4) * residual
    values = -jnp.sum(residual * score, axis=0) / 2
    shared = jnp.sum(score, axis=0) * touched[:, None, :]
    return values, -score, shared
step = jax.jit(bind(global_term=global_term, station_terms=station_terms).transition)
""", scope)
    scope["step"]
end

function check(family, curvature; unit_rank=nothing, dimension=3, sites=false)
    structured = !isnothing(unit_rank)
    N, B, d, D = 5, 3, dimension, 2
    units = [collect(D+(i-1)*d+1:D+i*d) for i in 1:N]
    plan = (; footprints=[vcat(1:D, u) for u in units])
    touched = [sites && i != 2 ? [1] : [1,2] for i in 1:N]
    t = GaussianStations(collect(1:D), units, plan, [plan], [nothing], [0.3,0.7], touched, nothing)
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
        station_terms=BlackBoxKernel(:station_terms; native=NativeBinding((args...) -> station_terms(t, args...))),
        sites,
        structured, orthogonal=curvature === :orthogonal, globals=D, rank=size(q.Β,2), unit_dimension=d, units=N, batch_size=B)
    compiled = device = nothing
    previous_width = 0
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
        initial = state(run)
        width = 2D + length(q.Β) + (opt.whiten ? size(q.Β, 2) : 0)
        for moments in (initial.moment, initial.variance)
            append!(moments, zeros(width - length(moments)))
        end
        inputs = (; initial..., unit_inputs..., batch=indices[slots], mask, weights=mask .* draw.batch.weights[slots],
            draw.epsilon, draw.eta, normals, unit_ids=collect(1:N),
            rate=opt.lr, unit_rate=opt.β, opt.whiten, opt.rank_step, positive=opt.positive_part,
            sd_bound=opt.sd_bound .* t.sd_prior, beta1=run.adam.β1, beta2=run.adam.β2,
            clip_multiplier=BRM._BRM_SVI_GLOBAL_CLIP, unit_trust=BRM._BRM_SVI_UNIT_TRUST,
            mean_trust=BRM._BRM_SVI_UNIT_MEAN_TRUST)
        BRM._brm_svi_numerical_step!(run, t, c, phase)
        if sites
            @test run.sites.globals == [2]
            inputs = (; inputs..., site_slot=run.sites.slot, run.sites.precision_sum, run.sites.pull_sum)
        end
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
        if width != previous_width
            compiled = compile_iteration(built, inputs)
            previous_width = width
        end
        destinations = map(x -> x isa AbstractArray ? similar(x) : nothing, expected)
        check_result(transition!(compiled, destinations, nothing, args...))
        device === nothing && (device = device_transition(built, t))
        pyresult = device((np.asarray(x) for x in args)...)
        actual = map(zip(pyresult, expected)) do (x, ref)
            ref isa Number ? pyconvert(typeof(ref), x.item()) : pyconvert(typeof(ref), np.asarray(x))
        end
        check_result(actual)
        record_bits("step $(typeof(family)) $curvature rank=$unit_rank dimension=$dimension sites=$sites iteration=$(run.iteration)",
            NamedTuple{Tuple(built.outputs)}(Tuple(actual)))
    end
end

# The Gaussian station problem behind the device-runner checks: by default
# three dense dimensions (including zero) and a structured bucket, with linear
# coupling. The model labels are one-based in the original fit.
function station_fixture(; dimensions=[3, 1, 0, 3, 2], unit_dense_limit=2, sites=false, streaming=false,
        unit_reoptimize=0)
    N, B, D = length(dimensions), 3, 2
    stops = D .+ cumsum(dimensions)
    units = [collect(last-d+1:last) for (last,d) in zip(stops, dimensions)]
    plan = (; footprints=[vcat(1:D, u) for u in units])
    touched = [sites && i > 2 ? [1] : [1,2] for i in 1:N]
    t = GaussianStations(collect(1:D), units, plan, [plan], [nothing], [0.3,0.7], touched, nothing)
    c = BRM._brm_svi_controls(N; batch_size=B, max_iterations=100, lr_global=0.02, unit_step=0.1,
        polish_lr=0.01, window=10, patience=2, min_windows=10, polish_windows=5,
        stationarity=true, unit_curvature=:orthogonal, unit_sampling=:work, sd_bound=1.0, unit_reoptimize)
    family = sites ? BRM.MeanFieldGlobal() : BRM.LowRankGlobal(1)
    q = BRM._brm_svi_params(t, [-0.2, 0.3], family; global_scale=0.4,
        unit_scale=0.8, unit_dense_limit, unit_rank=1)
    q.Β .= 0.12
    for f in q.Λ
        f isa BRM._BRMSVIUnitPrecision && (f.factor.Β .= 0.09)
    end
    if streaming
        # A structured reader and a dense one return. Only the former
        # carries a conditional shift on a subset of its rows.
        old = deepcopy((; q.M, q.Λ, q.U))
        old.M[1] .= 0.17
        old.M[2] .= -0.24
        couplings = Vector{Union{Nothing,NamedTuple}}(nothing, N)
        couplings[1] = (; rows=[1,3], columns=[1], W=reshape([0.3, -0.4], 2, 1), center=[-0.1])
        controls = Vector{Union{Nothing,Vector{Float64}}}(nothing, N)
        # This window carries individual reader sites and no joint factor.
        prior = BRM._BRMSVIStreamingPrior(BRM._brm_svi_global_factor(q), BRM._brm_svi_global_geometry(q),
            old, BitVector(1:N .<= 2), nothing, controls, couplings, nothing)
        t = GaussianStations(t.globals, units, plan, t.plans, t.work, t.sd_prior, touched, prior)
    end
    _, q = BRM._brm_svi_with_coupling(t, q, BRM.LinearCoupling())
    # Partial rows exercise low-rank block geometry; dense stations use all rows.
    for i in findall(==(3), dimensions)
        q.coupling.rows[i] = [1, 3]
        q.coupling.V[i] = q.coupling.V[i][[1,3], :]
        q.coupling.noise[i] = q.coupling.noise[i][[1,3]]
    end
    ref = BRM._brm_svi_run(Xoshiro(123), q, c, t)
    foreach(V -> fill!(V, 0.05), q.coupling.V)
    run = deepcopy(ref)
    draws(args...; kwargs...) = BRM._brm_svi_iteration_draws(t, args...; kwargs...)
    p = (; t.globals, t.units, t.sd_prior, t.touched, sites=BRM._brm_svi_device_sites(ref.sites),
        point=zeros(last(stops)), centering=nothing,
        prior=BRM._brm_svi_device_prior((; field_states=:global), t.prior),
        iteration_draws=draws, iteration_controls=BRM._brm_svi_iteration_controls,
        kernels=BRM._rk_svi_kernels(), global_clip=BRM._BRM_SVI_GLOBAL_CLIP,
        unit_trust=BRM._BRM_SVI_UNIT_TRUST, unit_mean_trust=BRM._BRM_SVI_UNIT_MEAN_TRUST,
        coupling_trust=BRM._BRM_SVI_COUPLING_TRUST,
        # What BRM reads from the run and its controls (`brm_svi_device_runner`).
        unit_curvature=BRM._brm_svi_unit_curvature_mode(c), unit_reoptimize=BRM._brm_svi_unit_reoptimize(c),
        coupling=(; run.q.coupling.step, run.q.coupling.rows, run.q.coupling.columns),
        adam=(; beta1=run.adam.β1, beta2=run.adam.β2))
    owner = zeros(Int, last(stops))
    for (i, u) in enumerate(units)
        owner[u] .= i
    end
    (; N, D, t, c, p, ref, run, owner)
end

@testset "global density and slope" begin
    # The joint point keeps its station entries. Both writes and slope reads
    # use the order of the globals, which can differ from their joint order.
    # Each entry has a weight of its own, its position: with equal weights, the
    # same wrong order in the write and in the read would leave both results
    # unchanged. With the entries sorted the value is 20.1 and the slope [1, 3, 5].
    base, entries, globals = collect(1.0:5.0), [5, 1, 3], [0.3, -0.4, 0.2]
    weighted(p) = (sum(i * p[i] for i in eachindex(p)), collect(float.(eachindex(p))))
    density = BlackBoxKernel(:global_logdensity_slope; native=NativeBinding(weighted))
    model = RKM._svi_model_term(density; base, entries, globals)
    for term in (run!(model), transition!(prepare_julia(model)))
        @test term.value ≈ 21.7
        @test term.slope ≈ [5, 1, 3]
        @test base == 1:5
    end

    f = station_fixture(; streaming=true)
    prior = f.p.prior
    h = prior.geometry
    g = [0.3, -0.4]
    frozen = RKM._svi_frozen_term(f.p.kernels; globals=g, mean=prior.global_factor.μ,
        scale=h.s, h.V, h.lower, h.logdet_cov)
    value, slope = BRM._brm_svi_global_term(f.t, g)
    for term in (run!(frozen), transition!(prepare_julia(frozen)))
        @test term.value ≈ value rtol=1e-9
        @test term.slope ≈ slope rtol=1e-9
    end
end

# Bind the Gaussian station model of `f` and pass its device program on.
# With `counted`, the model counts the evaluations of a station's density that
# the device runs, one per point, and `body` takes a fourth argument that
# returns the count so far.
function with_station_program(body, f; counted=false)
    (; owner, p, run, c) = f
    ext = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)
    py = ext._jax_runtime()
    mktempdir() do dir
        path = joinpath(dir, "gaussian.py")
        # `point` differs between the evaluations of every map over points, so
        # the callback runs once per evaluation. Tracing does not run it.
        counter = counted ? "import jax\nEVALUATIONS = [0]\ndef evaluated(point):\n    EVALUATIONS[0] += 1\n" : ""
        count = counted ? "    jax.debug.callback(evaluated, point)\n" : ""
        write(path, """
import jax.numpy as jnp
$(counter)DATA = ()
def prepare_data(): return {}
def prepare_partition(prepared, data): return {k: jnp.asarray(v) for k, v in data.items()}
def global_log_density(point, reads, **_):
    g = point[:reads.shape[0]]
    return -jnp.vdot(g, g) / 2
def unit_log_density(point, label, owners, reads):
$(count)    mask = owners == label
    g = point[:reads.shape[0]] @ reads[:, label - 1]
    residual = jnp.where(mask, point - label / 3 - g, 0.)
    return jnp.where(jnp.any(mask), -(1 + label / 4) * jnp.vdot(residual, residual) / 2, label * g)
""")
        reads = [j in row for j in p.globals, row in p.touched]
        data = ext._input(py.np, (; owners=owner, reads))
        model = py.modules.load_module(path)
        program = ext._svi_bind(py, model, pydict(), data, p, run, c, dir)
        counted || return body(program, ext, py)
        function evaluations()
            # A callback may still be pending when the device's results are back.
            pyimport("jax").effects_barrier()
            pyconvert(Int, model.EVALUATIONS[0])
        end
        body(program, ext, py, evaluations)
    end
end

function check_site_order()
    # Explicit repeats (unlike merged work draws), two readers of one
    # coordinate, two entries in one reader, an empty reader and padding.
    t = (; globals=1:3, units=1:4, touched=[[1,2,3], [1,3], [1], [1]])
    ref = BRM._brm_svi_sites(t, 1, fill(0.25, 4))
    actual = deepcopy(ref)
    batch = [1, 2, 1, 3]
    q = (; μ=[0., 1., 0.5], ρ=zeros(3), Β=zeros(3, 0))
    epsilon = [0., 0.5, -0.3]
    gradients = [2. 4. 3. 1.; -12. 0. 40. 0.; 10. -2. 3. 0.]
    terms = [(; gg=gradients[t.touched[i], k]) for (k,i) in enumerate(batch)]
    BRM._brm_svi_update_sites!(ref, t, q, q.μ + epsilon, epsilon, batch, terms, 0.1, 0.25)
    ext = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)
    py = ext._jax_runtime()
    problem = (; t.globals, t.touched, sites=BRM._brm_svi_device_sites(actual), kernels=BRM._rk_svi_kernels())
    layout = ext._svi_site_layout(problem)
    # The fifth batch slot is padding. Its gradient column must not be read.
    visits = ext._svi_site_visits(problem, length(batch) + 1)
    inputs = (; layout.offsets, layout.coordinate, layout.position, batch=vcat(batch, 0), mean=q.μ, log_scale=q.ρ,
        draw=q.μ + epsilon, epsilon, gradient=hcat(gradients, fill(100., 3)), step=0.1, scale=0.25)
    flat(sites) = (; precision=reduce(vcat, sites.precision), pull=reduce(vcat, sites.pull),
        seen=collect(sites.seen), sites.precision_sum, sites.pull_sum)
    expected = flat(ref)
    check_result(result) = foreach(keys(expected)) do name
        @testset "$name" begin
            @test getproperty(result, name) ≈ getproperty(expected, name) atol=2e-11 rtol=2e-11
        end
    end
    check_result(run!(visits; flat(actual)..., inputs...))
    check_result(transition!(prepare_julia(visits); flat(actual)..., inputs...))
    # A running sum can differ from a fresh reduction by a rounding error.
    # The device's copy keeps it, whatever the host writes meanwhile.
    parts = BRM._brm_svi_site_parts(actual)
    upload() = ext._svi_upload_sites(py, BRM._brm_svi_part(parts))
    download!(device) = BRM._brm_svi_set_part!(parts, ext._svi_download_sites(py, device))
    actual.pull_sum[1] = eps()
    checkpoint = upload()
    actual.pull_sum[1] = 0.0
    download!(checkpoint)
    @test actual.pull_sum[1] == eps()
    actual.pull_sum[1] = 0.0
    uploaded = upload()
    mktempdir() do dir
        path = joinpath(dir, "sites.py")
        write(path, jax_source(visits))
        visit = py.modules.load_module(path)
        values = merge(NamedTuple{keys(expected)}(Tuple(uploaded)), map(py.np.asarray, inputs))
        result = py.jax.jit(visit.transition)((values[Symbol(pyconvert(String, name))] for name in visit.INPUTS)...)
        download!(result)
    end
    record_bits("site order", (; actual.precision, actual.pull, seen=collect(actual.seen), actual.precision_sum, actual.pull_sum))
    @test actual.seen == ref.seen == [true, true, false, false]
    check_result(flat(actual))
end

# The toy station of `check_newton_trials`, at the single column of `z`.
# The first two steps move the mean by one with unit precision.
# At means 1, 2 and 3 the global pair scores are 2, 4 and 6.
function newton_trial_terms(g, z, i, logits)
    p = round(Int, z[1, 1]) + 1
    value = (0., -1., 0., -1., 2.)[p]
    i == 2 && (value = -1.)
    i >= 4 && (value = max(value, 0.))
    gradient = i == 6 && p == 4 ? Inf : (2., 2., 0., 0., -2.)[p]
    [value], fill(gradient, 1, 1), i == 5 ? fill(NaN, 1, 1) : copy(z)
end
# The neighbor objective turns each finite trial into a tie.
function newton_trial_neighbors(g, z, i, logits, j)
    value, gradients... = newton_trial_terms(g, z, i, logits)
    value, gradients..., 1.5 .- value
end

function check_newton_trials()
    ext = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)
    py = ext._jax_runtime()
    ids = collect(1:6)
    means, roots = zeros(1, 6), ones(1, 1, 6)
    inputs = (; scores=means .- 1, g=zeros(1), batch=ids, mask=ids .!= 3, means, roots, values=zeros(6),
        gradients=means .+ 1, curvatures=roots, positive=true, normals=ones(6, 3, 1, 1), logits=zeros(0, 6))
    # Give unit 4 a larger initial objective so its first trial must stop.
    old = [i == 4 ? 2. : 1.5 for _ in 1:1, i in ids]
    plain = RKM.newton_copies(BRM._rk_svi_kernels(), newton_trial_terms; inputs...)
    around = RKM.newton_copies(BRM._rk_svi_kernels(), newton_trial_neighbors; inputs..., neighbor_plus=old, neighbor_minus=old)
    # Tie then decrease, immediate decrease, padding, all accepted,
    # invalid first global gradient, invalid second local gradient.
    expected = [2., -1., -1., 6., -1., 2.]
    expected_around, expected_trials = [6., 6., -1., -1., -1., 2.], [3, 3, 0, 1, 1, 2]
    for run in (run!, s -> transition!(prepare_julia(s)))
        @test vec(only(values(run(plain)))) ≈ expected
        scores, trials = values(run(around))
        @test vec(scores) ≈ expected_around
        @test trials == expected_trials
    end
    mktempdir() do dir
        write(joinpath(dir, "plain.py"), jax_source(plain))
        write(joinpath(dir, "around.py"), jax_source(around))
        path = joinpath(dir, "trials.py")
        write(path, """
import jax
import jax.numpy as jnp
from rkm_svi import by_name

def station(g, z, i, logits, *slot):
    p = jnp.rint(z[0]).astype(jnp.int32)
    value = jnp.array([0., -1., 0., -1., 2.])[p]
    grad = jnp.array([2., 2., 0., 0., -2.])[p]
    value = jnp.where(i == 2, -1., value)
    value = jnp.where(i >= 4, jnp.maximum(value, 0.), value)
    local = jnp.where((i == 6) & (p == 3), jnp.inf, grad)
    shared = jnp.where(i == 5, jnp.nan, z)
    return (value, local[None, :], shared) + ((1.5 - value,) if slot else ())

def inputs():
    ids = jnp.arange(1, 7)
    means = jnp.zeros((1, 6))
    roots = jnp.ones((1, 1, 6))
    return dict(scores=means - 1., g=jnp.zeros(1), batch=ids, mask=ids != 3, means=means, roots=roots,
                values=jnp.zeros(6), gradients=means + 1., curvatures=roots, positive=True,
                normals=jnp.ones((6, 3, 1, 1)), logits=jnp.zeros((0, 6)))

def run(module, **neighbors):
    result = jax.jit(by_name(module, station_terms=station))(**inputs(), **neighbors)
    return tuple(result[name] for name in module.OUTPUTS)

def neighbors(module):
    old = jnp.where(jnp.arange(1, 7)[None] == 4, 2., 1.5)
    return run(module, neighbor_plus=old, neighbor_minus=old)

def refusal(call):
    try:
        call()
    except (TypeError, ValueError) as error:
        return f"{type(error).__name__}: {error}"
    return ""

def without_roots(module):
    given = inputs()
    del given["roots"]
    return refusal(lambda: by_name(module, station_terms=station)(**given, root=given["means"]))

def unknown_axis(module):
    return refusal(lambda: by_name(module, mapped=dict(mean=0), station_terms=station))
""")
        trials = py.modules.load_module(path)
        plain_module = py.modules.load_module(joinpath(dir, "plain.py"))
        scores, = trials.run(plain_module)
        @test pyconvert(Vector{Float64}, scores[0].tolist()) ≈ expected
        scores, steps = trials.neighbors(py.modules.load_module(joinpath(dir, "around.py")))
        @test pyconvert(Vector{Float64}, scores[0].tolist()) ≈ expected_around
        @test pyconvert(Vector{Int}, steps.tolist()) == expected_trials
        # A generated module is called by the names of its inputs, never by
        # position (design/svi-source.md, point 22): a call that leaves an
        # input out or names one that the module does not take is refused
        # with both names, and so is an axis given for a name that is no input.
        refused = pyconvert(String, trials.without_roots(plain_module))
        @test startswith(refused, "TypeError") && occursin("not given ['roots']", refused) &&
            occursin("not an input ['root']", refused)
        refused = pyconvert(String, trials.unknown_axis(plain_module))
        @test startswith(refused, "ValueError") && occursin("has no input ['mean']", refused)
    end
end

# What one block takes from `brm_svi_state` and gives back for
# `brm_svi_set_state!` is the same, for each kind of group: with and without
# centering controls, coupling, a coupling's scale, an own optimizer and an
# average. The Gaussian stations have no centering, so the values here are
# written by hand, a different one in every place.
function check_state_round_trip()
    ext = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)
    py = ext._jax_runtime()
    last_value = Ref(0)
    value() = last_value[] += 1
    values(n...) = [Float64(value()) for _ in CartesianIndices(n)]
    counts(n) = [value() for _ in 1:n]
    n, d, r, D = 3, 2, 1, 4
    for structured in (false, true), controls in (0, 5), coupled in (0, 1, 2), averaged in (false, true)
        scales() = (; structured, log_scale=values(d, n), loading=values(d, r, n))
        globals = (; mean=values(D), log_scale=values(D), loading=values(D, r),
            adam=(; moment=values(3D + r), variance=values(3D + r), count=value(), clipped=value()),
            entropy_sum=Float64(value()),
            average=averaged ? (; mean=values(D), log_scale=values(D), loading=values(D, r)) : nothing)
        units = (; mean=values(d, n),
            factor=structured ? scales() : (; structured, precision=values(d, d, n), root=values(d, d, n)),
            adam=structured ? (; moment=values(6, n), variance=values(6, n), count=counts(n), clipped=counts(n)) : nothing,
            centering=controls == 0 ? nothing : (; logits=values(controls, n), adam=(; moment=values(controls, n),
                variance=values(controls, n), count=counts(n), rate=values(n))),
            # An older checkpoint has a coupling without its scale.
            coupling=coupled == 0 ? nothing : (; loading=values(1, 3, n), noise=coupled == 1 ? nothing : values(1, n),
                updates=coupled == 1 ? nothing : counts(n)),
            entropy=values(n),
            average=averaged ? (; mean=values(d, n), factor=structured ? scales() : (; structured, covariance=values(d, d, n)),
                coupling=coupled == 0 ? nothing : values(1, 3, n)) : nothing,
            averaged_through=counts(n))
        for centered in (controls == 0 ? (false, true) : (true,))
            block = ext._svi_upload(py, globals, units, globals.entropy_sum, centered)
            # A group without controls has empty ones in a fit that has some.
            @test pylen(block[1]) == (centered ? 5 : 0)
            @test all(pyconvert(Int, x.shape[-1]) == n for x in block[1])
            back = ext._svi_download(py, py.jax.device_get(block), ext._svi_outline(units))
            same(a::NamedTuple, b) = b isa NamedTuple && issetequal(keys(a), keys(b)) && all(k -> same(a[k], b[k]), keys(a))
            same(a, b) = isequal(a, b) && size(a) == size(b) && eltype(a) == eltype(b)
            same(::Nothing, b) = b === nothing
            @test same(globals, back.globals)
            @test same(units, back.units)
        end
    end
end
@testset "a block gives BRM's state back as it took it" begin
    check_state_round_trip()
end

@testset "the bound SVI callbacks do not specialize on the kernel table" begin
    ext = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)
    (; p, run, c) = station_fixture()
    function callback_types(problem)
        types = Ref{Tuple}()
        # Inspect the callbacks without executing them, so no device program is needed.
        ext._svi_advance(nothing, nothing, problem, run, c) do step!, sync!
            types[] = (typeof(step!), typeof(sync!))
        end
        types[]
    end
    @test callback_types(p) == callback_types(merge(p, (; kernels=nothing)))
end

# Only units 1 and 2 have sites. Check each direction against the five
# buffers themselves, since the same swap on both sides survives a round trip.
function check_site_checkpoint(run, buckets, ext, py)
    s = run.sites
    @test length.(s.entries) == [1,1,0,0,0,0,0,0,0]
    expected = ([1.25, 2.5], [-4.5, 7.25], [i == 1 for i in 1:9],
        [nextfloat(3.75)], [prevfloat(2.75)]) # Keep the rounding of the running totals.
    # Omit both readers, then reverse group order so reader 2 precedes reader 1.
    for groups in ([[last(b.ids)] for b in buckets], reverse([b.ids for b in buckets]))
        s.precision[1][1], s.precision[2][1] = expected[1]
        s.pull[1][1], s.pull[2][1] = expected[2]
        s.seen .= expected[3]
        s.precision_sum .= expected[4]
        s.pull_sum .= expected[5]
        state = BRM.brm_svi_state(run; groups)
        # Clear the source before upload. The checkpoint must own its data.
        foreach(row -> fill!(row, 0), s.precision)
        foreach(row -> fill!(row, 0), s.pull)
        fill!(s.seen, false)
        fill!(s.precision_sum, 0)
        fill!(s.pull_sum, 0)
        raw = py.jax.device_get(ext._svi_upload_sites(py, state.sites))
        @test Tuple(pyconvert(Array, x) for x in raw) == expected

        restored = ext._svi_download_sites(py, ext._svi_put(py, expected))
        BRM.brm_svi_set_state!(run, merge(state, (; sites=restored)); groups)
        foreach(x -> fill!(x, 0), restored)
        @test s.precision[1:2] == [[1.25], [2.5]]
        @test s.pull[1:2] == [[-4.5], [7.25]]
        @test all(isempty, s.precision[3:end]) && all(isempty, s.pull[3:end])
        @test s.seen == expected[3]
        @test s.precision_sum == expected[4]
        @test s.pull_sum == expected[5]
    end
end

# A single checkpoint advanced through all three phases against native BRM.
function check_buckets(; expected_buckets=4, site_checkpoint=false, fixture...)
    f = station_fixture(; fixture...)
    (; N, t, c, p, ref, run) = f
    sites = !isnothing(p.sites)
    with_station_program(f) do program, ext, py
        @test (program isa NamedTuple ? length(program.buckets) : 1) == expected_buckets
        site_checkpoint && check_site_checkpoint(deepcopy(run), program.buckets, ext, py)
        ext._svi_advance(program, py, p, run, c) do step!, sync!
            for (phase, count) in ((:exploring, 4), (:settling, 4), (:settling, 2), (:polishing, 3))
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
                record_bits("buckets $(NamedTuple(fixture)) $phase iteration=$(run.iteration)", run)
                if sites
                    @test run.sites.globals == [2]
                    @test run.sites.seen == ref.sites.seen
                    for field in (:precision, :pull, :precision_sum, :pull_sum)
                        @test getproperty(run.sites, field) ≈ getproperty(ref.sites, field)
                    end
                    # A second sync must not overwrite edits made on the host.
                    saved = run.sites.pull_sum[1]
                    run.sites.pull_sum[1] = 123.0
                    sync!(:state)
                    @test run.sites.pull_sum[1] == 123.0
                    run.sites.pull_sum[1] = saved
                    if site_checkpoint && phase === :exploring
                        # The next step must upload this edit, even if the device
                        # still has the state from just before synchronization.
                        for r in (ref, run)
                            r.sites.pull[1][1] += 0.125
                            r.sites.pull_sum[1] += 0.125
                        end
                    end
                end
                @test run.trace ≈ ref.trace
                @test run.q.μ ≈ ref.q.μ
                @test run.q.ρ ≈ ref.q.ρ
                @test run.q.Β ≈ ref.q.Β
                @test run.adam.m ≈ ref.adam.m
                @test run.adam.v ≈ ref.adam.v
                @test run.adam.t == ref.adam.t
                @test run.adam.clipped == ref.adam.clipped
                @test run.unit_entropy ≈ ref.unit_entropy
                @test run.entropy_sum ≈ ref.entropy_sum
                @test run.sampling.visits == ref.sampling.visits
                @test run.sampling.draws == ref.sampling.draws
                @test run.unit_gradient_calls == ref.unit_gradient_calls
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
    if sites
        @test all(run.sites.seen[1:2]) && !any(run.sites.seen[3:end])
        @test sum(run.sampling.visits) < sum(run.sampling.draws)
    end
end

# The coupling's baseline is one more gradient of a station's density for each
# slot of the batch, at the station's variational mean. Only the coupling's
# update reads it, and that update changes nothing at rate zero, where BRM holds
# it while a fit explores with `coupling_warmup`. Those iterations must not
# evaluate the baseline; the ones after them must.
function check_idle_baseline(; dimension=2, count=4)
    f = station_fixture(; dimensions=fill(dimension, 5))
    (; c, p, run) = f
    @test c.coupling_baseline && c.coupling_warmup
    with_station_program(f; counted=true) do program, ext, py, evaluations
        # One bucket, so every slot of a batch holds a station of this dimension.
        @test !(program isa NamedTuple)
        ext._svi_advance(program, py, p, run, c) do step!, sync!
            for (phase, baseline) in ((:exploring, 0), (:settling, 1))
                scales = [p.iteration_controls(run, c, phase, run.iteration + k).coupling_scale for k in 1:count]
                @test all(baseline == 1 ? scales .> 0 : scales .== 0)
                before = evaluations()
                step!(count, phase)
                sync!(:state)
                # A dense station of dimension d with orthogonal curvature
                # takes the gradients of 2d points, and the device evaluates
                # every slot of the batch, a padded one too.
                @test evaluations() - before == count * c.batch_size * (2dimension + baseline)
            end
        end
    end
end

# BRM's diagonal-plus-low-rank kernels are valid while
# `narrow_geometry` is false. The runner stops at the first update that reads a
# narrow factor (the global one, or a structured unit that update steps), names
# it, and records nothing of the block, so the host keeps its previous state.
function check_narrow_geometry()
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

# A two-channel row with a sampled correlation. Read the same pattern as
# a full row, a scale-only parent and a constant. Check that the selected
# derivatives agree with perturbations of the native conditional.
function check_sweep_rows(mod, py, inp)
    ext = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)
    footprint = BRM._brm_vecchia_footprint([0.,1.,0.,1.,2.], [1.,2.,1.,2.,1.],
        [0.,0.,2.,2.,2.], 2; neighbors=3)
    counts = diff(footprint.item_ptr)
    p = argmax(counts)
    m = footprint.max_items + 1
    geo = BRM._brm_svi_field_pattern(footprint, p; parents=m)
    n = counts[p]
    function native(g)
        K = [first(BRM._svi_sweep_correlation(geo.east, geo.north, geo.lag, geo.active,
            i, j, 0.1+exp(g[1]), exp(g[2]))) for i in 1:m+1, j in 1:m+1]
        b, v, _, _ = BRM._svi_field_pattern_solve(K[2:end,2:end], K[2:end,1])
        values = BRM._svi_sweep_row(b, v, n, BRM._svi_lkj_constrain(g[3:3], 2), 2)
        values[end] = log(values[end])
        values
    end
    g = [log(2.6), log(1.4), 0.3]
    field = (; pattern=[0,0], hyper=[0,1,2], values=nothing,
        geometry=ext._svi_field_stack([geo]), known=nothing, channels=[1,2],
        places=[2], spatial=(; known=NaN, floor=0.1, place=0),
        temporal=(; known=NaN, floor=0., place=1), count=[n], c=[2])
    plan = (; ids=[0,1,0], parent=zeros(Int,3,2m+1), row=[0,0,2], active=[true,true,false])
    evaluate = mod.sweep(mod)
    expected = native(g)
    slopes = stack([(native(g+d) - native(g-d)) / 2e-5 for d in eachcol(1e-5 .* Matrix(I,3,3))])
    for (full, scale) in ((true,false), (false,true), (false,false))
        opts = (; plan..., full=plan.active .& full, scale_only=plan.active .& scale)
        values, jac, valid = evaluate(inp(field), inp(opts), inp(g))
        @test pyconvert(Bool, valid.item())
        v, J = map(x -> pyconvert(Array, py.np.asarray(x)), (values, jac))
        @test v[1,:] ≈ expected atol=2e-10
        @test isapprox(v[2,:], v[1,:]; rtol=2e-11) && isapprox(J[2,:,:], J[1,:,:]; rtol=2e-11)
        @test iszero(v[3,:]) && iszero(J[3,:,:])
        @test J[1,end,:] ≈ (full || scale ? slopes[end,:] : zeros(3)) atol=2e-8
        @test J[1,1:end-1,:] ≈ (full ? slopes[1:end-1,:] : zeros(2m+1,3)) atol=2e-8
    end
end

# Compare padded, compact plans with BRM's full-coordinate scratch, including
# an owner with no states, a shared state and scores from neighbours' terms.
function check_field_scores()
    ext = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)
    py = ext._jax_runtime()
    inp(x) = ext._input(py.np, x)
    mat(y) = pyconvert(Matrix{Float64}, py.np.asarray(y))
    # prepare_data addresses nested record fields positionally. Two
    # equal-length records still have to form a vector of objects.
    support = BRM.brm_gmrf_footprint_support([0., 1.], [1., 0.], [0., 1.], [1, 1], 1)
    column = inp([support, support])
    @test pyconvert(Tuple, column.shape) == (2,)
    geometry = findfirst(==(:geometry), fieldnames(typeof(support))) - 1
    width = findfirst(==(:ncoordinates), fieldnames(typeof(support.geometry))) - 1
    @test pyconvert(Int, column[1][geometry][width]) == support.geometry.ncoordinates
    mktempdir() do dir
        path = joinpath(dir, "fields.py")
        write(path, jax_kernels(RKM._svi_field_kernels(BRM._rk_svi_kernels(); sweep=true)), """
import jax
import jax.numpy as jnp
from rkm_svi_fields import _law, _readers, piece

def sweep(k):
    from rkm_svi_sweep import _rows
    return jax.jit(lambda f, plan, g: _rows(k, f, plan, g))

def build(k):
    def evaluate(x, field, g, plan):
        law, valid = _law(k, field, g, jnp.arange(field["geometry"]["active"].shape[0]))
        L, jac, multiplier, _, patterns = law
        value, own, total, lengths, dL = piece(k, L, patterns, plan, x)
        dlkj = 0. if jac is None else k.field_law_gradient(jac, dL)[0]
        return value, own, total, lengths * multiplier, dL, dlkj, valid
    return jax.jit(evaluate)

def narrow(k):
    b = {"labels": jnp.array([2, 1])}
    state = (None,) * 7 + (jnp.zeros((1, 2)), jnp.array([[-20., 0.]]), jnp.ones((1, 1, 2)))
    row = {"index": jnp.array([0, -1]), "noise": jnp.zeros((2, 2))}
    return _readers(k, [b], [(state, (), ())], [row], None, None)[1]
""")
        mod = py.modules.load_module(path)
        check_sweep_rows(mod, py, inp)
        evaluate = mod.build(mod)
        for channels in 1:2
            f = BRM._brm_vecchia_footprint([0.,1.,0.,1.,2.], [1.,2.,1.,2.,1.],
                [0.,0.,2.,2.,2.], channels; neighbors=3)
            owners = [1,0,2,1,2]
            plans = BRM._brm_vecchia_local_plans(f, owners, 3)
            owner = repeat(owners; inner=channels)
            slot = [count(==(o), owner[1:j]) for (j,o) in enumerate(owner)]
            factor(v) = BRM._svi_lkj_constrain([v], 2)
            L = channels == 1 ? ones(1,1) : factor(0.3)
            x = sin.(1.0:f.ncoordinates)
            geo = [BRM._brm_svi_field_pattern(f, p; parents=f.max_items+1)
                for p in 1:(length(f.pattern_ptr)-1)]
            field = (; geometry=ext._svi_field_stack(geo), known=channels == 1 ? L : nothing,
                channels=collect(1:channels), places=[2], spatial=(; known=NaN, floor=0.1, place=0),
                temporal=(; known=NaN, floor=0., place=1))
            for i in 0:3
                a = BRM._brm_svi_field_bucket((; f, plans, owner, slot), i;
                    states=6, parents=f.max_items+1, terms=6)
                plan = (; state=a.state.-1, parent=a.parent.-1, a.parent_mask,
                    pattern=a.pattern.-1, a.active, a.owned)
                data = reshape(x, channels, :)[:,a.ids]
                value, own, total, lengths, dL, dlkj, valid = evaluate(inp(data), inp(field),
                    inp([log(2.6), log(1.4), 0.3]), inp(plan))
                work = BRM._BRMVecchiaLocalWork(f)
                p = plans[i+1]
                native = BRM._brm_vecchia_local!(work, p, f, x, 2.7, 1.4, L)
                @test pyconvert(Bool, valid.item())
                @test pyconvert(Float64, value.item()) ≈ native.value atol=2e-10
                @test pyconvert(Vector{Float64}, py.np.asarray(lengths)) ≈
                    [2.6 * native.spatial_length, 1.4 * native.temporal_length] atol=2e-10
                @test mat(dL) ≈ native.L atol=2e-10
                if channels == 2
                    slope = (factor(0.3+1e-5) - factor(0.3-1e-5)) / 2e-5
                    @test pyconvert(Float64, dlkj.item()) ≈ dot(native.L, slope) atol=2e-9
                end
                @test mat(own)[:,a.state_mask] ≈ reshape(work.gown, channels, :)[:,p.states] atol=2e-10
                @test mat(total)[:,a.state_mask] ≈ reshape(work.gall, channels, :)[:,p.states] atol=2e-10
            end
        end
        # A structured reader can need QR even when the batch visits only unit 1.
        reader = pyconvert(Int, mod.narrow(mod).item())
        @test reader == 2
        flags = pytuple((py.np.asarray([false]), pytuple(()), py.np.asarray([reader])))
        @test_throws "the factor of unit 2" ext._svi_require_geometry(py, flags,
            (; iteration=5), [(; batch=(; indices=[1]))], 1, true)
    end
end

pyimport("jax").config.update("jax_enable_x64", true)
@testset "BRM Gaussian station iteration" begin
    @testset "packed field scores" begin
        check_field_scores()
    end
    @testset "sparse reader sites" begin
        check_site_order()
        check(BRM.MeanFieldGlobal(), :orthogonal; sites=true)
        check(BRM.LowRankGlobal(1), :orthogonal; sites=true)
        check(BRM.LowRankGlobal(2), :orthogonal; sites=true)
        check_buckets(; sites=true, dimensions=[3,1,0,3,2,1,2,1,2], site_checkpoint=true)
        check_buckets(; sites=true, dimensions=fill(1, 9), expected_buckets=1)
    end
    for family in (BRM.MeanFieldGlobal(), BRM.LowRankGlobal(1)), curvature in (:orthogonal, :pair)
        @testset "$(typeof(family)) $curvature" begin
            check(family, curvature)
        end
    end
    @testset "mixed station buckets" begin
        with_both_terms() do
            check_buckets()
        end
    end
    @testset "no baseline while the coupling is held at zero" begin
        with_both_terms() do
            check_idle_baseline()
        end
    end
    @testset "carried and new stations" begin
        with_both_terms() do
            check_buckets(; streaming=true, sites=true, dimensions=[3,1,0,3,2,1,2,1,2], expected_buckets=6)
        end
    end
    @testset "dense Newton copies" begin
        with_both_terms() do
            check_newton_trials()
            check_buckets(; unit_reoptimize=1, dimensions=fill(2, 5), expected_buckets=1)
            check_buckets(; sites=true, streaming=true, unit_reoptimize=3,
                          dimensions=[3,1,0,3,2,1,2,1,2], expected_buckets=6)
        end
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

# An authored Gaussian vector whose mean has one number per element and whose
# scale is one number for all of them. The device centering of a station must
# equal BRM's own: the packed point, the log-Jacobian, and the slopes of a
# function of both in the station's point, in its control logits and in the
# globals. The device takes the slopes in reverse mode, as its station terms do.
function check_shared_law_argument()
    ext = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)
    py = ext._jax_runtime()
    runtime = pyimport("rkm_svi")
    # Port 1 is the mean and port 2 the scale. Station i owns elements 3i-2:3i.
    stations = [[BRM._BRMSVICenteringVector(1, 2, [1, 2, 3], collect(3i-2:3i), 1:3)] for i in 1:2]
    plan = (; ports=[:mu, :sigma], families=(), instances=stations, base=zeros(8),
        log_scale_floor=BRM._ADAPTIVE_HSGP_LOG_SCALE_FLOOR, log_scale_exact=BRM._ADAPTIVE_HSGP_LOG_SCALE_EXACT)
    problem = (; globals=[1, 2], centering=plan, expected_layout=(; name_paths=Dict{Symbol,Tuple}()))
    law_mean(g) = [g[1], g[2], g[1] + g[2], g[1] - g[2], 2g[1], 3g[2]]
    mean_jacobian = [1.0 0.0; 0.0 1.0; 1.0 1.0; 1.0 -1.0; 2.0 0.0; 0.0 3.0]
    law_scale(g) = exp(g[2])
    g, weights = [0.3, -0.4], [1.0, -2.0, 0.5]
    points = [[0.2, -0.7, 1.1], [-0.5, 0.4, 0.9]]
    logits = [[0.4, -1.2, 2.0], [-0.3, 0.8, 0.1]]
    mktempdir() do dir
        write(joinpath(dir, "law.py"), """
import jax.numpy as jnp
def constrain(point):
    a, b = point[0], point[1]
    return {"mu": jnp.stack([a, b, a + b, a - b, 2 * a, 3 * b]), "sigma": jnp.exp(b)}
""")
        write(joinpath(dir, "helpers.py"), RKM._svi_auxiliary_source(BRM._rk_svi_kernels()))
        model, helpers = map(n -> py.modules.load_module(joinpath(dir, n * ".py")), ("law", "helpers"))
        spec = ext._input(py.np, ext._svi_centering_metadata(problem, 1:2))
        scope = pydict()
        scope["transform"] = runtime._centering(model, pydict(), py.jax.numpy.zeros(8), py.jax.numpy.arange(2), spec,
            runtime._centering_values(spec), helpers)
        scope["weights"] = py.jax.numpy.asarray(weights)
        pybuiltins.exec("""
import jax
import jax.numpy as jnp
def weighted(g, unit, z, logits):
    y, jacobian = transform(g, unit, z, logits)
    return jnp.vdot(weights, y) + jacobian, (y, jacobian)
slopes = jax.jit(jax.value_and_grad(weighted, argnums=(0, 2, 3), has_aux=True))
""", scope)
        for (i, (instances, z, logit)) in enumerate(zip(stations, points, logits))
            frame = (; values=Any[law_mean(g), law_scale(g)], A=Matrix{Float64}[])
            c = BRM._brm_svi_control.(logit)
            y = similar(z)
            logjac, μ, ℓ = BRM._brm_svi_unit_centering!(y, z, instances, 3, c, frame, g, plan.base)
            gy, gc = copy(weights), zeros(3)
            adjoint = BRM._BRMSVICenteringAdjoint(frame, instances, 3)
            BRM._brm_svi_unit_centering_backward!(gy, gc, adjoint, y, μ, ℓ, instances, c, frame)
            cot = Any[zeros(6), 0.0]
            BRM._brm_svi_adjoint_terms!(Matrix{Float64}[], cot, zeros(2), adjoint, 1.0)
            native = (; point=y, log_jacobian=logjac, point_slope=gy, logit_slope=gc .* c .* (1 .- c),
                global_slope=mean_jacobian' * cot[1] .+ [0.0, law_scale(g) * cot[2]])
            (_, (dy, dlj)), (dg, dz, dl) = scope["slopes"](py.np.asarray(g), i - 1, py.np.asarray(z), py.np.asarray(logit))
            device = (; point=pyconvert(Vector{Float64}, dy), log_jacobian=pyconvert(Float64, pyfloat(dlj)),
                point_slope=pyconvert(Vector{Float64}, dz), logit_slope=pyconvert(Vector{Float64}, dl),
                global_slope=pyconvert(Vector{Float64}, dg))
            for name in keys(native)
                @test device[name] ≈ native[name] rtol=1e-12
            end
            record_bits("shared law argument station $i", device)
        end
    end
end
@testset "a law argument shared by the elements of a vector" begin
    check_shared_law_argument()
end

# The fits above bind a model written by hand. This one exports BRM's own model
# with its stations apart, as a GPU fit does, and runs it on the CPU: two
# correlated coefficients per subject with learned centering, so the program also
# reads the model's constrained values. The iterations equal BRM's, and the
# compiled program never calls the host: a failed check is a value it returns.
# BRM's own iterations take their gradients with Enzyme.
import Enzyme
using DifferentiationInterface: AutoEnzyme
using Distributions: Exponential, Normal
function check_exported_model()
    ext = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)
    py = ext._jax_runtime()
    rng = Xoshiro(1)
    data = (; subject=repeat(1:5, inner=4), x=randn(rng, 20), y=randn(rng, 20))
    backend = BRM.RKBRMI(BRM.@brm data begin
        sigma ~ Exponential(1)
        mu ~ 1 + x + (1 + x | p | subject)
        y .~ Normal.(mu, sigma)
    end)
    model = BRM.brm_nlme_model(backend; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse), subject_group=:subject)
    t = BRM._brm_svi_target(model)
    q = BRM._brm_svi_params(t, model.unit[t.globals], BRM.LowRankGlobal(1); global_scale=0.1, unit_scale=0.5)
    t, q = BRM._brm_svi_with_centering(t, q, BRM.LearnedCentering(; delay=false))
    t, q = BRM._brm_svi_with_coupling(t, q, BRM.LinearCoupling())
    c = BRM._brm_svi_controls(length(t.units); batch_size=3, max_iterations=100, lr_global=0.02, unit_step=0.1,
        polish_lr=0.01, window=10, patience=2, min_windows=10, polish_windows=5, unit_curvature=:orthogonal)
    run = BRM._brm_svi_run(Xoshiro(3), q, c, t)
    ref = deepcopy(run)
    problem = BRM._brm_svi_device_problem(t, run, c)
    @test !isempty(problem.centering.ports)
    scope = pydict()
    pybuiltins.exec("""
import jax

# A block that keeps the text of each program it lowers.
class Recorded:
    def __init__(self, block):
        self.block, self.programs = block, []

    def lower(self, *args, **static):
        lowered = self.block.lower(*args, **static)
        self.programs.append(lowered.as_text())
        return lowered

    def calls_host(self):
        return ["callback" in program for program in self.programs]

def control(x):
    jax.debug.callback(lambda: None)
    return x
CONTROL = "callback" in jax.jit(control).lower(1.0).as_text()
""", scope)
    # The word that the test looks for is the one JAX writes for such a call.
    @test pyconvert(Bool, scope["CONTROL"])
    mktempdir() do dir
        block = ext._svi_compile(py, problem, run, c, dir)
        @test !(block isa NamedTuple)
        recorded = scope["Recorded"](block)
        ext._svi_advance(recorded, py, problem, run, c) do step!, sync!
            for (phase, count) in ((:exploring, 2), (:polishing, 2))
                phase === :polishing && foreach(r -> BRM._brm_svi_start_polishing!(r, r.q, r.iteration), (run, ref))
                foreach(_ -> BRM._brm_svi_numerical_step!(ref, t, c, phase), 1:count)
                step!(count, phase)
                sync!(:state)
                @testset "$phase" begin
                    near(a, b) = isapprox(a, b; atol=1e-9, rtol=1e-9)
                    @test near(run.trace, ref.trace)
                    @test near(run.q.μ, ref.q.μ) && near(run.q.ρ, ref.q.ρ) && near(run.q.Β, ref.q.Β)
                    @test all(map(near, run.q.M, ref.q.M)) && all(map(near, run.q.Λ, ref.q.Λ))
                    @test all(map(near, run.q.coupling.V, ref.q.coupling.V))
                    @test near(run.adam.m, ref.adam.m) && near(run.adam.v, ref.adam.v)
                    @test rand(copy(run.rng), UInt64, 64) == rand(copy(ref.rng), UInt64, 64)
                end
            end
        end
        @test run.iteration == 4
        # One program for each phase.
        @test pyconvert(Vector{Bool}, recorded.calls_host()) == [false, false]
    end
end
@testset "the exported model returns its failed checks" begin
    with_both_terms(check_exported_model)
end
end
