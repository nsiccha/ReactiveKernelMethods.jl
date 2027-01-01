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
        cor = isnothing(known_cor) ? nothing : collect(cholesky(Symmetric(known_cor)).L)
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
    (; paths, families, instances, scale_floor=exp(plan.log_scale_floor), exact_scale=exp(plan.log_scale_exact))
end

# The functions below read a unit's part of BRM's state (`brm_svi_state`). In
# `_svi_bind` it holds the first unit of a bucket, whose sizes are the bucket's.
_svi_example(x::AbstractArray) = copy(selectdim(x, ndims(x), 1))
_svi_coupling_trust(problem, scaled) = scaled ? problem.coupling_trust : problem.unit_mean_trust

function _svi_coupling_metadata(unit, problem, c, ids)
    isnothing(unit.coupling) && return nothing
    (; rows, columns) = problem.coupling
    scaled = !isnothing(unit.coupling.noise)
    (; rows=permutedims(stack([Int.(r) .- 1 for r in rows[ids]])),
       columns=permutedims(stack([Int.(r) for r in columns[ids]])),
       baseline=get(c, :coupling_baseline, false), scaled, trust=_svi_coupling_trust(problem, scaled))
end

# The update of one station's coupling, from station `i` as the example of
# every value.
function _svi_coupling_step(unit, problem, i)
    (; loading, noise) = unit.coupling
    scaled = !isnothing(noise)
    V, f = _svi_example(loading), unit.factor
    factor = f.structured ? (; log_scale=_svi_example(f.log_scale), low_rank=_svi_example(f.loading)) :
        (; root=_svi_example(f.root), precision=_svi_example(f.precision))
    RKM.station_coupling_step(problem.kernels; loading=V, noise=scaled ? _svi_example(noise) : zeros(size(V, 1)),
        updates=scaled ? first(unit.coupling.updates) : 0, rows=Int.(problem.coupling.rows[i]),
        gradient=zeros(size(unit.mean, 1)), zeta=zeros(size(V, 2)), factor, rate=1.0,
        trust=_svi_coupling_trust(problem, scaled), scaled)
end

# The Newton copies of a batch of the bucket, with zeros as the example of every value.
function _svi_newton_copies(unit, problem, c; sweep)
    D, d, B = length(problem.globals), size(unit.mean, 1), c.batch_size
    slots(n...) = zeros(n..., B)
    neighbors = sweep ? (; neighbor_plus=slots(d), neighbor_minus=slots(d)) : (;)
    RKM.newton_copies(problem.kernels, _svi_device_only; scores=slots(D), g=zeros(D), batch=ones(Int, B),
        mask=fill(true, B), means=slots(d), roots=slots(d, d), values=slots(), gradients=slots(d),
        curvatures=slots(d, d), positive=true, normals=zeros(B, problem.unit_reoptimize, d, d),
        logits=slots(isnothing(unit.centering) ? 0 : size(unit.centering.logits, 1)), neighbors...)
end

_svi_device_only(args...) = error("the device SVI method binds its station and global terms in JAX")

# The generated modules of a fit return a failed runtime check as a value, and
# the block of python/rkm_svi.py raises it after the call. A check that calls the
# host makes the GPU wait for it at every check of every station. The model's own
# module still does: the export of a partitioned density takes no `runtime_checks`.
_svi_source(program) = jax_source(program; runtime_checks=:checkify)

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

# Whether a fit takes the generated station term (src/svi_station_terms.jl) in the
# place of the hand-written one of python/rkm_svi.py. It is off: the generated
# term is the slower one on a GPU, and its derivative is built with Enzyme, which
# the caller has to load. The tests run fits with both. A learned field sweep has
# the hand-written term either way.
const _SVI_GENERATED_TERMS = Ref(false)

function _svi_bind(py, model, raw, owners, problem, run, c, dir;
        generated_terms=_SVI_GENERATED_TERMS[] && isnothing(get(problem, :field_sweep, nothing)))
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
    global_step = load("global_term", _svi_source(term))
    buckets = _svi_buckets(problem, run.q)
    first_units = BRM.brm_svi_state(run; groups=[[first(bucket.ids)] for bucket in buckets])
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
        unit = first_units.units[i]
        (; structured) = unit.factor
        orthogonal = problem.unit_curvature === :orthogonal
        copies = problem.unit_reoptimize > 0 && orthogonal && _svi_dense(unit.factor)
        reoptimize = copies ? BlackBoxKernel(:reoptimize; native) : nothing
        build(; sites=false) = minibatch_svi_method(problem.kernels; global_term=BlackBoxKernel(:global_term; native),
            station_terms=BlackBoxKernel(:station_terms; native), centered, structured, coupled=!isnothing(unit.coupling),
            orthogonal, reoptimize, neighbors=!isnothing(sweep), globals=length(problem.globals),
            rank=size(first_units.globals.loading, 2), unit_dimension=size(unit.mean, 1), units=length(ids),
            batch_size=c.batch_size, sites)
        method = build()
        program = method.program
        if partial
            locals = Tuple(unique(n for node in method.method.body.instructions for n in node.outputs))
            extra = !isnothing(sweep) && copies ? (:trials,) : ()
            program = resolve_method(method.method; valid=method.inputs,
                outputs=(method.outputs..., extra..., :unit_value, :unit_global), locals)
            if isnothing(shared)
                global_method = RKM._svi_global_method(sites ? build(; sites=true) : method)
                shared = load("shared", _svi_source(global_method))
            end
        end
        step = load("step_$i", _svi_source(program))
        helpers = load("helpers_$i", RKM._svi_auxiliary_source(problem.kernels; sites, streaming, runtime_checks=:checkify))
        coupling_step = isnothing(unit.coupling) ? nothing :
            load("coupling_$i", _svi_source(_svi_coupling_step(unit, problem, first(ids))))
        newton = copies ? load("newton_$i", _svi_source(_svi_newton_copies(unit, problem, c; sweep=!isnothing(sweep)))) : nothing
        metadata = _svi_centering_metadata(problem, ids)
        station = generated_terms ? _svi_station_step(problem, ids) : nothing
        station_step = isnothing(station) ? nothing : load("station_$i", station.source)
        block = runtime.bind(model, step, raw, owners, py.np.asarray(problem.point),
            py.np.asarray(problem.globals .- 1), py.np.asarray(permutedims(stack(problem.units[ids])) .- 1),
            _input(py.np, metadata), _input(py.np, _svi_coupling_metadata(unit, problem, c, ids)), helpers, structured,
            py.np.asarray(ids), partial; data, frozen, carried=_input(py.np, _svi_carried(prior, ids)),
            global_step, coupling_step, newton, station_step,
            station_data=isnothing(station) ? nothing : _input(py.np, station.data))
        partial || return block
        push!(methods, block)
    end
    layout = sites ? _input(py.np, _svi_site_layout(problem)) : nothing
    visit = sites ? load("sites", _svi_source(_svi_site_visits(problem, c.batch_size))) : nothing
    field_data = limits = field_kernels = nothing
    if !isnothing(sweep)
        limits = _svi_sweep_limits(sweep, something(fields, problem.field_geometry), buckets, c.batch_size)
        field_data = _input(py.np, _svi_sweep_data(sweep, buckets, problem.centering.ncells, limits))
    elseif !isnothing(fields)
        limits = _svi_field_limits(fields, buckets, c.batch_size)
        field_data = _input(py.np, map(f -> _svi_field_layout(f, buckets), fields.fields))
    end
    if !isnothing(field_data)
        kernels = RKM._svi_field_kernels(problem.kernels; sweep=!isnothing(sweep))
        field_kernels = load("field_kernels", RKM.jax_kernels(kernels; runtime_checks=:checkify))
    end
    block = runtime.bind_buckets(shared, pytuple(methods), helpers; sites=layout, visit, fields=field_data,
        field_kernels, sweep=!isnothing(sweep), authored=!isnothing(fields))
    (; block, buckets, limits)
end

# The state crosses to the device and back as `brm_svi_state` gives it and
# `brm_svi_set_state!` takes it, so this file names no field of BRM's factors.
#
# The device state never shares memory with an array that the host keeps: a GPU
# copies on transfer, but CPU JAX may keep the buffer it is given, and the host
# writes into its own arrays when it synchronizes a block. `brm_svi_state` makes
# every array for this upload and nothing else holds it, so `_svi_put` passes it
# on as it is. A second copy on the host would be one more of the factors of
# every unit.
_svi_put(py, x) = py.jax.device_put(py.np.asarray(x))
_svi_put(py, x::Tuple) = pytuple(map(y -> _svi_put(py, y), x))
_svi_host(py, x) = pyconvert(Array, py.np.asarray(x))

# One block's state: the globals and the units of one group, in the order in
# which python/rkm_svi.py reads them. `centered` says whether the fit has
# centering controls at all. Then a group without controls has empty ones.
function _svi_upload(py, globals, units, entropy_sum, centered)
    a, f, n = globals.adam, units.factor, size(units.mean, 2)
    factors = f.structured ? (f.log_scale, f.loading) : (f.root, f.precision)
    state = (globals.mean, globals.log_scale, globals.loading, a.moment, a.variance, a.count, a.clipped,
        units.mean, factors..., units.entropy, entropy_sum)
    unit_opt = isnothing(units.adam) ? () :
        (units.adam.moment, units.adam.variance, units.adam.count, units.adam.clipped)
    center = if !isnothing(units.centering)
        (; logits, adam) = units.centering
        (logits, adam.moment, adam.variance, adam.count, adam.rate)
    elseif centered
        (zeros(0, n), zeros(0, n), zeros(0, n), zeros(Int, n), zeros(n))
    else
        ()
    end
    coupled = if isnothing(units.coupling)
        ()
    else
        (; loading, noise, updates) = units.coupling
        isnothing(noise) ? (loading, zeros(size(loading, 1), n), zeros(Int, n)) : (loading, noise, updates)
    end
    averages = if isnothing(units.average)
        ()
    else
        g, u = globals.average, units.average
        ((g.mean, g.log_scale, g.loading), u.mean,
            u.factor.structured ? (u.factor.log_scale, u.factor.loading) : (u.factor.covariance,),
            units.averaged_through, isnothing(u.coupling) ? Float64[] : u.coupling)
    end
    _svi_put(py, (state, center, coupled, averages, unit_opt))
end

# What a download needs of an uploaded group besides the device's values: which
# parts the group has, and the counters that only a polishing block holds.
_svi_outline(units) = (; units.factor.structured, centered=!isnothing(units.centering),
    coupled=!isnothing(units.coupling),
    scaled=!isnothing(units.coupling) && !isnothing(units.coupling.noise), units.averaged_through)

# The parts of `brm_svi_state` that one block holds, from its values on the host.
function _svi_download(py, block, outline)
    host(x) = _svi_host(py, x)
    number(T, x) = pyconvert(T, x.item())
    state, center, coupled, averages, unit_opt = block
    (; structured) = outline
    averaged = pylen(averages) > 0
    globals = (; mean=host(state[0]), log_scale=host(state[1]), loading=host(state[2]),
        adam=(; moment=host(state[3]), variance=host(state[4]), count=number(Int, state[5]), clipped=number(Int, state[6])),
        entropy_sum=number(Float64, state[11]),
        average=averaged ? (; mean=host(averages[0][0]), log_scale=host(averages[0][1]), loading=host(averages[0][2])) : nothing)
    factor = structured ? (; structured, log_scale=host(state[8]), loading=host(state[9])) :
        (; structured, root=host(state[8]), precision=host(state[9]))
    adam = structured ? (; moment=host(unit_opt[0]), variance=host(unit_opt[1]), count=host(unit_opt[2]),
        clipped=host(unit_opt[3])) : nothing
    centering = outline.centered ? (; logits=host(center[0]), adam=(; moment=host(center[1]),
        variance=host(center[2]), count=host(center[3]), rate=host(center[4]))) : nothing
    coupling = outline.coupled ? (; loading=host(coupled[0]), noise=outline.scaled ? host(coupled[1]) : nothing,
        updates=outline.scaled ? host(coupled[2]) : nothing) : nothing
    average = averaged ? (; mean=host(averages[1]),
        factor=structured ? (; structured, log_scale=host(averages[2][0]), loading=host(averages[2][1])) :
            (; structured, covariance=host(averages[2][0])),
        coupling=outline.coupled ? host(averages[4]) : nothing) : nothing
    units = (; mean=host(state[7]), factor, adam, centering, coupling, entropy=host(state[10]), average,
        averaged_through=averaged ? host(averages[3]) : outline.averaged_through)
    (; globals, units)
end

function _svi_inputs(py, draw, opts, run, problem, c, bucket=nothing)
    rows = map(eachindex(draw), draw, opts) do k, row, opt
        has_fields = !isnothing(problem.fields) || !isnothing(problem.field_sweep)
        !isnothing(row.field) == has_fields ||
            throw(ArgumentError("field draw and BRM field layout disagree"))
        opt.reoptimize == 0 || opt.reoptimize_newton ||
            throw(ArgumentError("legacy in-place unit re-optimization requires device=:cpu"))
        selected = _svi_bucket_draw(row, problem, run.q, bucket, c.batch_size, opt.curvature === :orthogonal, opt.reoptimize)
        (; selected.batch, selected.mask, selected.weights, row.epsilon, row.eta, selected.normals, opt.lr, opt.β, opt.rank_step, opt.structured_step, opt.structured_rank,
           coupling_rate=isnothing(problem.coupling) ? 0. : opt.coupling_scale * problem.coupling.step,
           selected.extra..., count=run.iteration+k-run.polish_start)
    end
    xs = pytuple([py.np.asarray(stack(getproperty.(rows, field); dims=1)) for field in keys(first(rows))])
    opt = first(opts)
    sd_bound = opt.sd_bound === nothing ? fill(Inf, length(problem.globals)) : opt.sd_bound .* problem.sd_prior
    settings = pytuple(map(py.np.asarray, (opt.whiten, opt.positive_part, sd_bound, problem.adam.beta1,
        problem.adam.beta2, problem.global_clip, problem.unit_trust, problem.unit_mean_trust)))
    xs, settings
end

# A unit's record: its mean and log standard deviations, its centering controls
# and its coupling loadings, whose last `rank` columns read the global rank.
function _svi_record_length(problem, i, rank)
    (; ncells, coupling) = problem
    2length(problem.units[i]) + (isnothing(ncells) ? 0 : ncells[i]) +
        (isnothing(coupling) ? 0 : length(coupling.rows[i]) * (length(coupling.columns[i]) + rank))
end

function _svi_records!(run, problem, draws, trace, records, trials=nothing)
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
            BRM.brm_svi_record_iterate!(h.globals, view(globals, k, :))
            for (b, i) in enumerate(indices)
                # A record of a unit that is shorter than the longest one is padded.
                n = _svi_record_length(problem, i, length(row.eta))
                BRM.brm_svi_record_iterate!(h.units[i], view(units, k, 1:n, b))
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

function _svi_advance(advance, block, py, source, run, c)
    # The kernel table and model are needed only to bind the program. Capturing
    # them in the callbacks makes Julia compile every step with that whole type.
    centered = !isnothing(source.centering)
    has_sites = !isnothing(source.sites)
    problem = (; source.iteration_draws, source.iteration_controls, source.globals, source.units,
        source.sd_prior, source.adam, source.global_clip, source.unit_trust, source.unit_mean_trust,
        source.coupling, ncells=centered ? source.centering.ncells : nothing,
        fields=get(source, :fields, nothing), field_sweep=get(source, :field_sweep, nothing))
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
    outlines = nothing
    groups = buckets === nothing ? [collect(eachindex(problem.units))] : [b.ids for b in buckets]
    function upload(whiten)
        state = BRM.brm_svi_state(run; groups, whiten)
        (; globals, sites) = state
        outlines = map(_svi_outline, state.units)
        buckets === nothing && return _svi_upload(py, globals, only(state.units), globals.entropy_sum, centered)
        blocks = map(u -> _svi_upload(py, globals, u, sum(u.entropy), centered), state.units)
        pytuple((pytuple(blocks), _svi_put(py, globals.entropy_sum),
            (isnothing(sites) ? () : (_svi_upload_sites(py, sites),))...))
    end
    function download(device)
        values = py.jax.device_get(device)
        if buckets === nothing
            (; globals, units) = _svi_download(py, values, only(outlines))
            return (; globals, units=[units], sites=nothing)
        end
        blocks = [_svi_download(py, block, outline) for (block, outline) in zip(values[0], outlines)]
        # Every block holds the same globals. The sum over all units is beside them.
        globals = merge(first(blocks).globals, (; entropy_sum=pyconvert(Float64, values[1].item())))
        (; globals, units=getproperty.(blocks, :units),
           sites=has_sites ? _svi_download_sites(py, values[2]) : nothing)
    end
    function synchronize!(what)
        if what === :state && device !== nothing
            t = time_ns()
            BRM.brm_svi_set_state!(run, download(device); groups)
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
            else
                inputs = [_svi_inputs(py, draws, opts, run, problem, c, bucket) for bucket in buckets]
                xs, settings = pytuple(first.(inputs)), last(first(inputs))
                if has_sites
                    xs = pytuple((xs, _svi_site_inputs(py, draws, opts, c.batch_size)))
                end
                if !isnothing(limits)
                    packet = isnothing(problem.field_sweep) ?
                        _svi_field_inputs(py, problem, buckets, run.q, draws, limits) :
                        _svi_sweep_inputs(py, problem, buckets, run.q, draws, limits)
                    xs = pytuple((xs, packet))
                end
            end
            current = device === nothing ? upload(whiten) : device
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
            trials = isnothing(problem.field_sweep) ? nothing :
                pyconvert(Matrix{Int}, py.np.asarray(outputs[4]))
            _svi_records!(run, problem, draws, trace, records, trials)
            download_seconds += (time_ns() - t) * 1e-9
            run.rng = rng
            device = next
        end
    end
    advance(step!, synchronize!)
    (; compile_seconds, compute_seconds, draw_seconds, upload_seconds, download_seconds)
end

function _svi_fit(advance, problem, run, c)
    RKM._need_back_end(:jax, :brm_svi_device_runner)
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
include("brm_svi_station_tables.jl")
include("brm_svi_fields.jl")
include("brm_svi_sweep.jl")

BRM.brm_svi_device_runner(::Val{:gpu}) = _svi_fit
