# Julia owns the exact optimizer RNG. Only its inputs, small iterate records
# and explicitly synchronized checkpoints cross the PythonCall boundary.
function _svi_centering_metadata(problem)
    plan = problem.centering
    plan === nothing && return nothing
    D, N = length(problem.globals), length(problem.units)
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
    all(==(length(first(plan.instances))), length.(plan.instances)) ||
        throw(ArgumentError("device SVI needs equal centering instance layouts in each dense bucket"))
    instances = map(eachindex(first(plan.instances))) do k
        blocks = getindex.(plan.instances, k)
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

_svi_device_only(args...) = error("the device SVI method binds its station and global terms in JAX")

function _svi_compile(py, problem, run, c, dir)
    q = run.q
    all(x -> x isa Matrix, q.Λ) && allequal(length.(q.M)) && !isempty(first(q.M)) ||
        throw(ArgumentError("device SVI needs a homogeneous bucket of nonempty dense units"))
    isnothing(run.sites) && isnothing(problem.field_sweep) && isnothing(problem.previous) ||
        throw(ArgumentError("device SVI cannot run this site's, field sweep's or streaming prior's update"))
    part = problem.partition
    ports = isnothing(problem.centering) ? () : problem.centering.ports
    density = ReactiveKernels.jax_source(part.built, part.bound, part.observations; values=ports,
        part.by, part.partitioned, problem.global_factors, problem.unit_factors, problem.expected_layout)
    centered = !isnothing(problem.centering)
    native = NativeBinding(_svi_device_only)
    method = minibatch_svi_method(problem.kernels; global_term=BlackBoxKernel(:global_term; native),
        station_terms=BlackBoxKernel(:station_terms; native), centered, coupled=_svi_coupled(q),
        orthogonal=BRM._brm_svi_unit_curvature_mode(c) === :orthogonal, globals=length(q.μ), rank=size(q.Β,2),
        unit_dimension=length(first(q.M)), units=length(q.M), batch_size=c.batch_size)
    function load(name, source)
        path = joinpath(dir, name * ".py")
        write(path, source)
        py.modules.load_module(path)
    end
    model = load("model", density.source)
    step = load("step", jax_source(method.program))
    helpers = load("helpers", RKM._svi_auxiliary_source(problem.kernels))
    metadata = _svi_centering_metadata(problem)
    raw = _inputs(py.np, problem.bound_data(density.source))
    owners = _py(density.partition_data)
    pyimport("rkm_svi").bind(model, step, raw, owners, py.np.asarray(problem.point),
        py.np.asarray(problem.globals .- 1), py.np.asarray(permutedims(stack(problem.units)) .- 1),
        _input(py.np, metadata), _input(py.np, _svi_coupling_metadata(q, problem, c)), helpers)
end

function _svi_upload(py, run)
    q, a = run.q, run.adam
    put(x) = py.jax.device_put(py.np.asarray(x))
    state = map(put, (q.μ, q.ρ, q.Β, a.m, a.v, a.t, a.clipped, stack(q.M), stack(q.U),
        stack(q.Λ), run.unit_entropy, run.entropy_sum))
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
        map(put, (stack(h.V), noise, scaled ? h.updates : zeros(Int,length(h.V))))
    else
        ()
    end
    averages = if run.average === nothing
        ()
    else
        a = run.average
        (pytuple(map(put, (a.μ,a.ρ,a.Β))), put(stack(a.M)), put(stack(a.Λ)), put(run.averaged_through),
            _svi_coupled(q) ? put(stack(a.coupling.V)) : put(Float64[]))
    end
    pytuple(map(pytuple, (state, center, coupled, averages)))
end

function _svi_download!(py, run, device)
    arrays = py.jax.device_get(device)
    state, center, coupled, averages = arrays
    host(x) = pyconvert(Array, py.np.asarray(x))
    q, a = run.q, run.adam
    for (dest, src) in zip((q.μ,q.ρ,q.Β,a.m,a.v), state)
        copyto!(dest, host(src))
    end
    a.t = pyconvert(Int, state[5].item())
    a.clipped = pyconvert(Int, state[6].item())
    for (collection, src) in zip((q.M,q.U,q.Λ), (state[7],state[8],state[9]))
        for (dest, slice) in zip(collection, eachslice(host(src); dims=pyconvert(Int,src.ndim)))
            copyto!(dest, slice)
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
        foreach(copyto!, a.Λ, eachslice(host(averages[2]); dims=3))
        copyto!(run.averaged_through, host(averages[3]))
        _svi_coupled(q) && foreach(copyto!, a.coupling.V, eachslice(host(averages[4]); dims=3))
    end
end

function _svi_inputs(py, draw, opts, run, problem, c)
    rows = map(eachindex(draw), draw, opts) do k, row, opt
        ids = row.batch.indices
        slots = min.(1:c.batch_size, length(ids))
        mask = collect(1:c.batch_size .<= length(ids))
        opt.reoptimize == 0 && isnothing(row.field) ||
            throw(ArgumentError("device SVI cannot execute the requested curvature, reoptimization or field draw"))
        (; batch=ids[slots], mask, weights=mask .* row.batch.weights[slots],
           row.epsilon, row.eta, normals=stack([reshape(u, length(first(run.q.M)), :) for u in row.units[slots]]), opt.lr, opt.β, opt.rank_step, coupling_rate=hasproperty(run.q, :coupling) ? opt.coupling_scale * run.q.coupling.step : 0.,
           count=run.iteration+k-run.polish_start)
    end
    xs = pytuple([py.np.asarray(stack(getproperty.(rows, field); dims=1)) for field in keys(first(rows))])
    opt = first(opts)
    sd_bound = opt.sd_bound === nothing ? fill(Inf, length(run.q.μ)) : opt.sd_bound .* problem.sd_prior
    settings = pytuple(map(py.np.asarray, (opt.whiten, opt.positive_part, sd_bound, run.adam.β1,
        run.adam.β2, problem.global_clip, problem.unit_trust, problem.unit_mean_trust)))
    xs, settings
end

function _svi_records!(run, draws, trace, records)
    for (k, row) in enumerate(draws)
        indices = row.batch.indices
        run.sampling.visits[indices] .+= 1
        run.sampling.draws[indices] .+= row.batch.multiplicities
        run.unit_gradient_calls += row.unit_gradient_calls
        if records !== nothing
            h = run.sampling.stationarity
            globals, units = records
            slot = BRM._brm_svi_iterate_slot!(h.globals)
            isnothing(slot) || copyto!(slot, view(globals,k,:))
            for (b, i) in enumerate(indices)
                slot = BRM._brm_svi_iterate_slot!(h.units[i])
                isnothing(slot) && continue
                length(slot) == size(units, 2) || throw(DimensionMismatch("SVI unit history width"))
                copyto!(slot, view(units,k,:,b))
            end
        end
    end
    append!(run.trace, trace)
    run.iteration += length(draws)
end

function _svi_advance(advance, block, py, problem, run, c)
    executables = Dict{Tuple{Int,Bool,Bool},Py}()
    compile_seconds = 0.0
    compute_seconds = 0.0
    device = nothing
    function synchronize!(what)
        if what === :state && device !== nothing
            _svi_download!(py, run, device)
            device = nothing
        end
        nothing
    end
    function step!(n, phase)
        for offset in 1:8:n
            count = min(8, n-offset+1)
            rng = copy(run.rng)
            draws = problem.iteration_draws(run, c, phase, count; rng)
            opts = [problem.iteration_controls(run, c, phase, run.iteration+k) for k in 1:count]
            polish = phase === :polishing
            history = !polish && hasproperty(run.sampling, :stationarity)
            xs, settings = _svi_inputs(py, draws, opts, run, problem, c)
            current = device === nothing ? _svi_upload(py, run) : device
            executable = get!(executables, (count, history, polish)) do
                t = time_ns()
                fn = block.lower(current, xs, settings; history, polish).compile()
                compile_seconds += (time_ns() - t) * 1e-9
                fn
            end
            t = time_ns()
            next, outputs = executable(current, xs, settings)
            py.jax.block_until_ready((next, outputs))
            compute_seconds += (time_ns() - t) * 1e-9
            trace = pyconvert(Vector{Float64}, py.np.asarray(outputs[0]))
            invalid = findfirst(!, pyconvert(Vector{Bool}, py.np.asarray(outputs[2])))
            isnothing(invalid) || error("nonfinite device SVI update at iteration ", run.iteration + invalid,
                " for stations ", draws[invalid].batch.indices)
            records = history ? Tuple(pyconvert(Array, py.np.asarray(x)) for x in outputs[1]) : nothing
            _svi_records!(run, draws, trace, records)
            run.rng = rng
            device = next
        end
    end
    advance(step!, synchronize!)
    (; compile_seconds, compute_seconds)
end

function _svi_fit(advance, problem, run, c)
    py = _jax_runtime()
    execution = _accelerator(py)
    mktempdir() do dir
        block = _svi_compile(py, problem, run, c, dir)
        timings = _svi_advance(advance, block, py, problem, run, c)
        (; execution..., timings...)
    end
end

BRM.brm_svi_device_runner(::Val{:gpu}) = _svi_fit
