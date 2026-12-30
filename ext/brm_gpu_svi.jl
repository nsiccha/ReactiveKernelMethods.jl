# Julia owns the exact optimizer RNG. Only its inputs, small iterate records
# and explicitly synchronized checkpoints cross the PythonCall boundary.
function _svi_centering_metadata(problem, ids)
    plan = problem.centering
    plan === nothing && return nothing
    D, N = length(problem.globals), length(ids)
    groups = view(plan.instances, ids)
    port(x) = isnothing(x) ? nothing : something(findfirst(==(x), plan.ports)) - 1
    paths = [String.(get(problem.expected_layout.name_paths, p, (p,))) for p in plan.ports]
    families = map(plan.families) do f
        r = f.record
        known_cor = get(r, :known_cor, nothing)
        cor = isnothing(known_cor) ? nothing : collect(BRM.cholesky(BRM.Symmetric(known_cor)).L)
        (; f.spectral, stratum=isnothing(f.stratum) ? nothing : f.stratum - 1,
            scale=isnothing(r.scales) ? port(r.scale) : nothing, scales=isnothing(r.scales) ? nothing : map(port, r.scales),
            known=get(r, :known_scales, fill(1.0, f.K)), L=port(r.L), cor)
    end
    all(==(length(first(groups))), length.(groups)) ||
        throw(ArgumentError("device SVI needs equal centering instance layouts in each dense bucket"))
    instances = map(eachindex(first(groups))) do k
        blocks = getindex.(groups, k)
        b = first(blocks)
        all(x -> typeof(x) == typeof(b) && length(x.positions) == length(b.positions), blocks) ||
            throw(ArgumentError("device SVI needs aligned centering blocks in the station bucket"))
        positions = permutedims(stack([x.positions .- 1 for x in blocks]))
        cells = permutedims(stack([x.cells .- 1 for x in blocks]))
        if hasproperty(b, :family)
            location = zeros(N, length(b.positions), D)
            constant = zeros(N, length(b.positions))
            for (i, block) in enumerate(blocks), (j, terms) in enumerate(block.location), (coord, weight) in terms
                if coord > 0
                    location[i,j,coord] += weight
                else
                    constant[i,j] += weight * plan.base[-coord]
                end
            end
            ids = getproperty.(blocks, :family) .- 1
            choices = unique(ids)
            return (; positions, cells, families=choices,
                family_index=[findfirst(==(id),choices)-1 for id in ids], location, constant)
        end
        all(x -> (x.mean,x.scale) == (b.mean,b.scale), blocks) ||
            throw(ArgumentError("device SVI needs matching vector-law ports in the station bucket"))
        (; positions, cells, mean=b.mean-1, scale=b.scale-1,
           elements=permutedims(stack([max.(0, x.elements .- 1) for x in blocks])))
    end
    (; paths, families, instances, scale_floor=exp(BRM._ADAPTIVE_HSGP_LOG_SCALE_FLOOR),
       exact_scale=exp(BRM._ADAPTIVE_HSGP_LOG_SCALE_EXACT))
end

_svi_structured(q) = first(q.Λ) isa BRM._BRMSVIUnitPrecision
_svi_coupled(q) = hasproperty(q, :coupling) && any(!isempty, q.coupling.V)
function _svi_coupling_metadata(q, problem, c)
    _svi_coupled(q) || return nothing
    h = q.coupling
    allequal(size.(h.V)) || throw(ArgumentError("device SVI needs equally sized coupling blocks"))
    scaled = hasproperty(h, :noise)
    (; rows=permutedims(stack([Int.(r) .- 1 for r in h.rows])),
       columns=permutedims(stack([Int.(r) for r in h.columns])),
       baseline=get(c, :coupling_baseline, false), scaled,
       trust=scaled ? problem.coupling_trust : problem.unit_mean_trust)
end

# The update of one station's coupling, from the first station of the bucket
# as the example of every value.
function _svi_coupling_step(q, problem)
    h = q.coupling
    scaled = hasproperty(h, :noise)
    V, Λ = first(h.V), first(q.Λ)
    factor = _svi_structured(q) ? (; log_scale=Λ.factor.ρ, low_rank=Λ.factor.Β) :
        (; root=Matrix(first(q.U)), precision=Matrix(Λ))
    RKM.station_coupling_step(problem.kernels; loading=V, noise=scaled ? first(h.noise) : zeros(size(V, 1)),
        updates=scaled ? first(h.updates) : 0, rows=Int.(first(h.rows)), gradient=zero(first(q.M)),
        zeta=zeros(size(V, 2)), factor, rate=1.0, trust=scaled ? problem.coupling_trust : problem.unit_mean_trust, scaled)
end

# The Newton copies of a batch of the bucket, with zeros as the example of every value.
function _svi_newton_copies(q, problem, c; centered, sweep)
    D, d, B = length(q.μ), length(first(q.M)), c.batch_size
    slots(n...) = zeros(n..., B)
    neighbors = sweep ? (; neighbor_plus=slots(d), neighbor_minus=slots(d)) : (;)
    RKM.newton_copies(problem.kernels, _svi_device_only; scores=slots(D), g=zeros(D), batch=ones(Int, B),
        mask=fill(true, B), means=slots(d), roots=slots(d, d), values=slots(), gradients=slots(d),
        curvatures=slots(d, d), positive=true, normals=zeros(B, BRM._brm_svi_unit_reoptimize(c), d, d),
        logits=slots(centered ? length(first(q.centering.x)) : 0), neighbors...)
end

_svi_device_only(args...) = error("the device SVI method binds its station and global terms in JAX")

function _svi_compile(py, problem, run, c, dir)
    part = problem.partition
    ports = isnothing(problem.centering) ? () : problem.centering.ports
    # The field plans replace the joint prior. Export just the retained
    # events so PPL need not translate that prior a second time.
    packed = !isnothing(problem.fields) || !isnothing(problem.field_geometry)
    options = packed ? (; partition_only=true) : (;)
    density = ReactiveKernels.jax_source(part.built, part.bound, part.observations; values=ports,
        part.by, part.partitioned, problem.global_factors, problem.unit_factors, problem.expected_layout,
        options...)
    path = joinpath(dir, "model.py")
    write(path, density.source)
    raw = _inputs(py.np, problem.bound_data(density.source))
    _svi_bind(py, py.modules.load_module(path), raw, _py(density.partition_data), problem, run, c, dir)
end

function _svi_bind(py, model, raw, owners, problem, run, c, dir)
    function load(name, source)
        path = joinpath(dir, name * ".py")
        write(path, source)
        py.modules.load_module(path)
    end
    centered = !isnothing(problem.centering)
    native = NativeBinding(_svi_device_only)
    runtime = pyimport("rkm_svi")
    data = runtime.prepare(model, raw, owners)
    prior = problem.prior
    streaming = !isnothing(prior)
    frozen = if streaming
        py.jax.device_put(_input(py.np, (; mean=prior.global_factor.μ, prior.geometry...)))
    end
    globals = zeros(eltype(problem.point), length(problem.globals))
    term = if streaming
        h = prior.geometry
        RKM._svi_frozen_term(problem.kernels; globals, mean=prior.global_factor.μ, scale=h.s,
            h.V, h.lower, h.logdet_cov)
    else
        RKM._svi_model_term(BlackBoxKernel(:global_logdensity_slope; native);
            base=problem.point, entries=collect(Int, problem.globals), globals)
    end
    global_step = load("global_term", jax_source(term))
    buckets = _svi_buckets(problem, run.q)
    # Reader sites need unweighted gradients in original batch order. Fields
    # need one draw of each external reader before any factor is updated.
    sites = !isnothing(problem.sites)
    fields = get(problem, :fields, nothing)
    sweep = get(problem, :field_sweep, nothing)
    partial = length(buckets) > 1 || sites || !isnothing(fields) || !isnothing(sweep)
    methods = Py[]
    shared = nothing
    helpers = nothing
    for (i, bucket) in enumerate(buckets)
        ids = bucket.ids
        q = partial ? _svi_bucket_q(run.q, ids) : run.q
        structured = _svi_structured(q)
        orthogonal = BRM._brm_svi_unit_curvature_mode(c) === :orthogonal
        copies = BRM._brm_svi_unit_reoptimize(c) > 0 && orthogonal && BRM._brm_svi_dense_unit(q, 1)
        reoptimize = copies ? BlackBoxKernel(:reoptimize; native) : nothing
        build(; sites=false) = minibatch_svi_method(problem.kernels; global_term=BlackBoxKernel(:global_term; native),
            station_terms=BlackBoxKernel(:station_terms; native), centered, structured, coupled=_svi_coupled(q),
            orthogonal, reoptimize, neighbors=!isnothing(sweep), globals=length(q.μ), rank=size(q.Β,2),
            unit_dimension=length(first(q.M)), units=length(q.M), batch_size=c.batch_size, sites)
        method = build()
        program = method.program
        if partial
            locals = Tuple(unique(n for node in method.method.body.instructions for n in node.outputs))
            extra = !isnothing(sweep) && copies ? (:trials,) : ()
            program = resolve_method(method.method; valid=method.inputs,
                outputs=(method.outputs..., extra..., :unit_value, :unit_global), locals)
            if isnothing(shared)
                global_method = RKM._svi_global_method(sites ? build(; sites=true) : method)
                shared = load("shared", jax_source(global_method))
            end
        end
        step = load("step_$i", jax_source(program))
        helpers = load("helpers_$i", RKM._svi_auxiliary_source(problem.kernels; sites, streaming))
        coupling_step = _svi_coupled(q) ? load("coupling_$i", jax_source(_svi_coupling_step(q, problem))) : nothing
        newton = copies ? load("newton_$i", jax_source(_svi_newton_copies(q, problem, c; centered, sweep=!isnothing(sweep)))) : nothing
        metadata = _svi_centering_metadata(problem, ids)
        block = runtime.bind(model, step, raw, owners, py.np.asarray(problem.point),
            py.np.asarray(problem.globals .- 1), py.np.asarray(permutedims(stack(problem.units[ids])) .- 1),
            _input(py.np, metadata), _input(py.np, _svi_coupling_metadata(q, problem, c)), helpers, structured,
            py.np.asarray(ids), partial; data, frozen, carried=_input(py.np, _svi_carried(prior, ids)),
            global_step, coupling_step, newton)
        partial || return block
        push!(methods, block)
    end
    layout = sites ? _input(py.np, _svi_site_layout(problem)) : nothing
    visit = sites ? load("sites", jax_source(_svi_site_visits(problem, run.q, c.batch_size))) : nothing
    field_data = limits = field_kernels = nothing
    if !isnothing(sweep)
        limits = _svi_sweep_limits(sweep, something(fields, problem.field_geometry), buckets, c.batch_size)
        field_data = _input(py.np, _svi_sweep_data(sweep, buckets, run.q, limits))
    elseif !isnothing(fields)
        limits = _svi_field_limits(fields, buckets, c.batch_size)
        field_data = _input(py.np, map(f -> _svi_field_layout(f, buckets), fields.fields))
    end
    if !isnothing(field_data)
        kernels = RKM._svi_field_kernels(problem.kernels; sweep=!isnothing(sweep))
        field_kernels = load("field_kernels", RKM.jax_kernels(kernels))
    end
    block = runtime.bind_buckets(shared, pytuple(methods), helpers; sites=layout, visit, fields=field_data,
        field_kernels, sweep=!isnothing(sweep), authored=!isnothing(fields))
    (; block, buckets, limits)
end

# Preserve the caller's checkpoint until a successful block is synchronized.
# Recovery and older checkpoints can both supply unextended moments.
function _svi_moments(q, a, whiten)
    n = 2length(q.μ) + length(q.Β)
    r = whiten ? size(q.Β, 2) : 0
    length(a.m) == length(a.v) == n + r && return a.m, a.v
    length(a.m) == length(a.v) == n || throw(DimensionMismatch("invalid global Adam moment lengths"))
    vcat(a.m, zeros(r)), vcat(a.v, zeros(r))
end

# The device state never shares memory with an array that the host keeps. A
# GPU copies on transfer; CPU JAX may keep the buffer it is given, and the
# host writes into its own arrays when it synchronizes a block.
#
# `_svi_put_own` uploads a copy. It is for an array of the host's state and
# for one that may be it: the globals, the Adam moments, the per-unit entropy
# and counters. They are the small arrays. `_svi_put` uploads an array that
# was made for this upload and that nothing else holds (a `stack` over the
# units, a comprehension), as it is. Those are the large ones, the factors of
# every unit among them, and a second copy of them on the host bought nothing.
_svi_put(py, x) = py.jax.device_put(py.np.asarray(x))
_svi_put_own(py, x) = py.jax.device_put(py.np.array(x))

function _svi_upload(py, run, whiten)
    q, a = run.q, run.adam
    moment, variance = _svi_moments(q, a, whiten)
    put(x) = _svi_put(py, x)
    own(x) = _svi_put_own(py, x)
    structured = _svi_structured(q)
    factors = structured ? (stack(x.factor.ρ for x in q.Λ), stack(x.factor.Β for x in q.Λ)) :
        (stack(q.U), stack(q.Λ))
    state = (map(own, (q.μ, q.ρ, q.Β, moment, variance, a.t, a.clipped))..., put(stack(q.M)), map(put, factors)...,
        own(run.unit_entropy), own(run.entropy_sum))
    unit_opt = structured ? map(put, (stack(o.m for o in q.unit_opt), stack(o.v for o in q.unit_opt),
        [o.t for o in q.unit_opt], [o.clipped for o in q.unit_opt])) : ()
    center = if hasproperty(q, :centering)
        h = q.centering
        map(put, (stack(h.x), stack([o.m for o in h.opt]), stack([o.v for o in h.opt]),
            [o.t for o in h.opt], [o.lr for o in h.opt]))
    else
        ()
    end
    coupled = if _svi_coupled(q)
        h = q.coupling
        scaled = hasproperty(h, :noise)
        noise = scaled ? stack(h.noise) : zeros(size(first(h.V),1), length(h.V))
        (put(stack(h.V)), put(noise), scaled ? own(h.updates) : put(zeros(Int,length(h.V))))
    else
        ()
    end
    averages = if run.average === nothing
        ()
    else
        a = run.average
        factors = structured ? (put(stack(x.factor.ρ for x in a.Λ)), put(stack(x.factor.Β for x in a.Λ))) :
            (put(stack(a.Λ)),)
        (pytuple(map(own, (a.μ,a.ρ,a.Β))), put(stack(a.M)), pytuple(factors), own(run.averaged_through),
            _svi_coupled(q) ? put(stack(a.coupling.V)) : put(Float64[]))
    end
    pytuple(map(pytuple, (state, center, coupled, averages, unit_opt)))
end

function _svi_download!(py, run, device)
    arrays = py.jax.device_get(device)
    state, center, coupled, averages, unit_opt = arrays
    host(x) = pyconvert(Array, py.np.asarray(x))
    q, a = run.q, run.adam
    resize!(a.m, pylen(state[3]))
    resize!(a.v, pylen(state[4]))
    for (dest, src) in zip((q.μ,q.ρ,q.Β,a.m,a.v), state)
        copyto!(dest, host(src))
    end
    a.t = pyconvert(Int, state[5].item())
    a.clipped = pyconvert(Int, state[6].item())
    structured = _svi_structured(q)
    factors = structured ? ([x.factor.ρ for x in q.Λ], [x.factor.Β for x in q.Λ]) : (q.U, q.Λ)
    for (collection, src) in zip((q.M, factors...), (state[7],state[8],state[9]))
        for (dest, slice) in zip(collection, eachslice(host(src); dims=pyconvert(Int,src.ndim)))
            copyto!(dest, slice)
        end
    end
    if structured
        foreach(copyto!, [o.m for o in q.unit_opt], eachcol(host(unit_opt[0])))
        foreach(copyto!, [o.v for o in q.unit_opt], eachcol(host(unit_opt[1])))
        for (o, count, clipped) in zip(q.unit_opt, host(unit_opt[2]), host(unit_opt[3]))
            o.t, o.clipped = count, clipped
        end
    end
    copyto!(run.unit_entropy, host(state[10]))
    run.entropy_sum = pyconvert(Float64, state[11].item())
    if hasproperty(q, :centering)
        h = q.centering
        for (dests, arr) in zip((h.x, [o.m for o in h.opt], [o.v for o in h.opt]), center)
            foreach(copyto!, dests, eachcol(host(arr)))
        end
        for (o, t) in zip(h.opt, host(center[3]))
            o.t = t
        end
    end
    if _svi_coupled(q)
        h = q.coupling
        foreach(copyto!, h.V, eachslice(host(coupled[0]); dims=3))
        if hasproperty(h, :noise)
            foreach(copyto!, h.noise, eachcol(host(coupled[1])))
            copyto!(h.updates, host(coupled[2]))
        end
    end
    if run.average !== nothing
        a = run.average
        for (dest, x) in zip((a.μ,a.ρ,a.Β), averages[0])
            copyto!(dest, host(x))
        end
        foreach(copyto!, a.M, eachcol(host(averages[1])))
        if structured
            foreach(copyto!, [x.factor.ρ for x in a.Λ], eachcol(host(averages[2][0])))
            foreach(copyto!, [x.factor.Β for x in a.Λ], eachslice(host(averages[2][1]); dims=3))
        else
            foreach(copyto!, a.Λ, eachslice(host(averages[2][0]); dims=3))
        end
        copyto!(run.averaged_through, host(averages[3]))
        _svi_coupled(q) && foreach(copyto!, a.coupling.V, eachslice(host(averages[4]); dims=3))
    end
end

function _svi_inputs(py, draw, opts, run, problem, c, bucket=nothing)
    rows = map(eachindex(draw), draw, opts) do k, row, opt
        has_fields = !isnothing(get(problem, :fields, nothing)) || !isnothing(get(problem, :field_sweep, nothing))
        !isnothing(row.field) == has_fields ||
            throw(ArgumentError("field draw and BRM field layout disagree"))
        opt.reoptimize == 0 || opt.reoptimize_newton ||
            throw(ArgumentError("legacy in-place unit re-optimization requires device=:cpu"))
        selected = _svi_bucket_draw(row, run.q, bucket, c.batch_size, opt.curvature === :orthogonal, opt.reoptimize)
        (; selected.batch, selected.mask, selected.weights, row.epsilon, row.eta, selected.normals, opt.lr, opt.β, opt.rank_step, opt.structured_step, opt.structured_rank,
           coupling_rate=hasproperty(run.q, :coupling) ? opt.coupling_scale * run.q.coupling.step : 0.,
           selected.extra..., count=run.iteration+k-run.polish_start)
    end
    xs = pytuple([py.np.asarray(stack(getproperty.(rows, field); dims=1)) for field in keys(first(rows))])
    opt = first(opts)
    sd_bound = opt.sd_bound === nothing ? fill(Inf, length(run.q.μ)) : opt.sd_bound .* problem.sd_prior
    settings = pytuple(map(py.np.asarray, (opt.whiten, opt.positive_part, sd_bound, run.adam.β1,
        run.adam.β2, problem.global_clip, problem.unit_trust, problem.unit_mean_trust)))
    xs, settings
end

function _svi_records!(run, draws, trace, records, trials=nothing)
    for (k, row) in enumerate(draws)
        indices = row.batch.indices
        for (i, n) in zip(indices, row.batch.multiplicities)
            run.sampling.visits[i] += 1
            run.sampling.draws[i] += n
        end
        run.unit_gradient_calls += row.unit_gradient_calls
        if !isnothing(trials)
            for (j,i) in enumerate(indices)
                others = count(v -> v.o > 0 && v.o != i, row.field.visits[j])
                calls = others * 2 * size(row.units[j],2) * (1 + trials[k,j])
                run.sampling.field_neighbor_calls[i] += calls
                run.unit_gradient_calls += calls
            end
        end
        if records !== nothing
            h = run.sampling.stationarity
            globals, units = records
            slot = BRM._brm_svi_iterate_slot!(h.globals)
            isnothing(slot) || copyto!(slot, view(globals,k,:))
            for (b, i) in enumerate(indices)
                slot = BRM._brm_svi_iterate_slot!(h.units[i])
                isnothing(slot) && continue
                copyto!(slot, view(units, k, 1:length(slot), b))
            end
        end
    end
    append!(run.trace, trace)
    run.iteration += length(draws)
end

# BRM's shared kernels hold the Cholesky form of a diagonal-plus-low-rank
# factor, which is valid while `narrow_geometry` is false. The block reports
# that test for the state each update read: the global factor and every
# structured unit the update stepped or read for a field. A narrow factor
# stops the fit before any of the block is recorded, so the host keeps
# its last synchronized state.
function _svi_require_geometry(py, narrow, run, draws, last, bucketed)
    pylen(narrow) == 0 && return nothing
    globals = pyconvert(Vector{Bool}, py.np.asarray(narrow[0]))
    units = bucketed ? [pyconvert(Matrix{Bool}, py.np.asarray(x)) for x in narrow[1]] :
        [pyconvert(Matrix{Bool}, py.np.asarray(narrow[1]))]
    readers = pylen(narrow) > 2 ? pyconvert(Vector{Int}, py.np.asarray(narrow[2])) : nothing
    for k in 1:last
        factor = if globals[k]
            "the global factor"
        elseif !isnothing(readers) && readers[k] != 0
            "the factor of unit $(readers[k])"
        else
            slots = [findfirst(view(flags, k, :)) for flags in units]
            hit = findfirst(!isnothing, slots)
            if hit === nothing
                nothing
            else
                indices = draws[k].batch.indices
                "the factor of unit $(indices[min(slots[hit], length(indices))])"
            end
        end
        factor === nothing && continue
        error("brm_svi_fit: device=:gpu cannot continue at iteration $(run.iteration + k - 1). A diagonal ",
            "scale of $factor is so small relative to its rank loadings that the fit needs the QR ",
            "geometry, which only device=:cpu provides. Continue from the last checkpoint with device=:cpu.")
    end
    nothing
end

function _svi_advance(advance, block, py, problem, run, c)
    buckets = block isa NamedTuple ? block.buckets : nothing
    if buckets !== nothing
        limits = block.limits
        block = block.block
    end
    executables = Dict{Tuple{Int,Bool,Bool,Bool},Py}()
    compile_seconds = 0.0
    compute_seconds = 0.0
    draw_seconds = 0.0
    upload_seconds = 0.0
    download_seconds = 0.0
    device = nothing
    function synchronize!(what)
        if what === :state && device !== nothing
            t = time_ns()
            if buckets === nothing
                _svi_download!(py, run, device)
            else
                for (bucket, values) in zip(buckets, device[0])
                    _svi_download!(py, _svi_bucket_run(run, bucket.ids), values)
                end
                run.entropy_sum = pyconvert(Float64, device[1].item())
                isnothing(run.sites) || _svi_download_sites!(py, run.sites, device[2])
            end
            download_seconds += (time_ns() - t) * 1e-9
            device = nothing
        end
        nothing
    end
    function step!(n, phase)
        for offset in 1:8:n
            count = min(8, n-offset+1)
            t = time_ns()
            rng = copy(run.rng)
            draws = problem.iteration_draws(run, c, phase, count; rng)
            opts = [problem.iteration_controls(run, c, phase, run.iteration+k) for k in 1:count]
            polish = phase === :polishing
            whiten = first(opts).whiten
            history = !polish && hasproperty(run.sampling, :stationarity)
            draw_seconds += (time_ns() - t) * 1e-9
            t = time_ns()
            if buckets === nothing
                xs, settings = _svi_inputs(py, draws, opts, run, problem, c)
                current = device === nothing ? _svi_upload(py, run, whiten) : device
            else
                inputs = [_svi_inputs(py, draws, opts, run, problem, c, bucket) for bucket in buckets]
                xs, settings = pytuple(first.(inputs)), last(first(inputs))
                if !isnothing(run.sites)
                    xs = pytuple((xs, _svi_site_inputs(py, draws, opts, c.batch_size)))
                end
                if !isnothing(limits)
                    packet = isnothing(problem.field_sweep) ?
                        _svi_field_inputs(py, problem.fields, buckets, run.q, draws, limits) :
                        _svi_sweep_inputs(py, problem.field_sweep, buckets, run.q, draws, limits)
                    xs = pytuple((xs, packet))
                end
                current = if device === nothing
                    states = [_svi_upload(py, _svi_bucket_run(run, b.ids), whiten) for b in buckets]
                    sites = isnothing(run.sites) ? () : (_svi_upload_sites(py, run.sites),)
                    pytuple((pytuple(states), _svi_put_own(py, run.entropy_sum), sites...))
                else
                    device
                end
            end
            xs, settings = py.jax.device_put(pytuple((xs, settings)))
            py.jax.block_until_ready(pytuple((current, xs, settings)))
            upload_seconds += (time_ns() - t) * 1e-9
            executable = get!(executables, (count, history, polish, whiten)) do
                t = time_ns()
                fn = block.lower(current, xs, settings; history, polish).compile()
                compile_seconds += (time_ns() - t) * 1e-9
                fn
            end
            t = time_ns()
            next, outputs = executable(current, xs, settings)
            py.jax.block_until_ready((next, outputs))
            compute_seconds += (time_ns() - t) * 1e-9
            t = time_ns()
            trace = pyconvert(Vector{Float64}, py.np.asarray(outputs[0]))
            invalid = findfirst(!, pyconvert(Vector{Bool}, py.np.asarray(outputs[2])))
            _svi_require_geometry(py, outputs[3], run, draws, something(invalid, count), buckets !== nothing)
            isnothing(invalid) || error("nonfinite device SVI update at iteration ", run.iteration + invalid,
                " for stations ", draws[invalid].batch.indices)
            records = history ? Tuple(pyconvert(Array, py.np.asarray(x)) for x in outputs[1]) : nothing
            trials = isnothing(get(problem, :field_sweep, nothing)) ? nothing :
                pyconvert(Matrix{Int}, py.np.asarray(outputs[4]))
            _svi_records!(run, draws, trace, records, trials)
            download_seconds += (time_ns() - t) * 1e-9
            run.rng = rng
            device = next
        end
    end
    advance(step!, synchronize!)
    (; compile_seconds, compute_seconds, draw_seconds, upload_seconds, download_seconds)
end

function _svi_fit(advance, problem, run, c)
    py = _jax_runtime()
    execution = _accelerator(py)
    mktempdir() do dir
        t = time_ns()
        block = _svi_compile(py, problem, run, c, dir)
        setup_seconds = (time_ns() - t) * 1e-9
        timings = _svi_advance(advance, block, py, problem, run, c)
        (; execution..., setup_seconds, timings...)
    end
end

include("brm_svi_buckets.jl")
include("brm_svi_fields.jl")
include("brm_svi_sweep.jl")

BRM.brm_svi_device_runner(::Val{:gpu}) = _svi_fit
