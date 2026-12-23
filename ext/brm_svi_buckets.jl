# Factor dimensions, row shapes and centering cell layouts are static within a
# bucket. Station labels in a model's density always refer to the original fit.
function _svi_buckets(problem, q)
    # Learned sweeps use a single input union per iteration. Only the
    # packed path needs the individual owners' padded plan shapes.
    packed = isnothing(get(problem, :field_sweep, nothing)) ? get(problem, :fields, nothing) : nothing
    groups = Vector{Vector{Int}}()
    lookup = Dict()
    for i in eachindex(q.M)
        factor = q.Λ[i]
        rank = factor isa BRM._BRMSVIUnitPrecision ? size(factor.factor.Β, 2) : nothing
        coupling = hasproperty(q, :coupling) ? size(q.coupling.V[i]) : ()
        cells = if problem.centering === nothing
            ()
        else
            Tuple(map(problem.centering.instances[i]) do b
                if hasproperty(b, :family)
                    r = problem.centering.families[b.family].record
                    (:block, length(b.positions), !isnothing(r.L) || !isnothing(get(r, :known_cor, nothing)))
                else
                    (:vector, length(b.positions), b.mean, b.scale)
                end
            end)
        end
        width = hasproperty(q, :centering) ? length(q.centering.x[i]) : 0
        key = (length(q.M[i]), rank, coupling, width, cells, _svi_carried_shape(problem.prior, i),
               _svi_field_shapes(packed, i))
        group = get!(lookup, key) do
            push!(groups, Int[])
            length(groups)
        end
        push!(groups[group], i)
    end
    map(groups) do ids
        local_ids = zeros(Int, length(q.M))
        local_ids[ids] .= eachindex(ids)
        (; ids, local_ids)
    end
end

function _svi_carried_shape(prior, i)
    (isnothing(prior) || !prior.carried[i]) && return nothing
    c, f = prior.coupling[i], prior.units.Λ[i]
    (isnothing(c) ? nothing : size(c.W), !isnothing(prior.controls[i]),
        f isa BRM._BRMSVIUnitPrecision ? size(f.factor.Β, 2) : nothing)
end

# The previous window stays frozen over the fit, including a checkpoint resume.
# BRM has permuted each returning unit into its current coordinate order.
function _svi_carried(prior, ids)
    isnothing(_svi_carried_shape(prior, first(ids))) && return nothing
    u = prior.units
    rows(fn) = stack(fn, ids; dims=1)
    factors = if u.Λ[first(ids)] isa BRM._BRMSVIUnitPrecision
        (; log_scale=rows(i -> u.Λ[i].factor.ρ), loading=rows(i -> u.Λ[i].factor.Β))
    else
        (; precision=rows(i -> u.Λ[i]), root=rows(i -> u.U[i]))
    end
    c = prior.coupling
    coupling = if !isnothing(c[first(ids)])
        (; rows=rows(i -> c[i].rows .- 1), columns=rows(i -> c[i].columns .- 1),
           weights=rows(i -> c[i].W), center=rows(i -> c[i].center))
    end
    controls = isnothing(prior.controls[first(ids)]) ? nothing : rows(i -> prior.controls[i])
    (; mean=rows(i -> u.M[i]), factors..., coupling, controls)
end

function _svi_bucket_q(q, ids)
    group = merge(q, (; M=view(q.M, ids), U=view(q.U, ids), Λ=view(q.Λ, ids), unit_opt=view(q.unit_opt, ids)))
    if hasproperty(q, :centering)
        h = q.centering
        group = merge(group, (; centering=merge(h, (; x=view(h.x, ids), opt=view(h.opt, ids)))))
    end
    if hasproperty(q, :coupling)
        h = q.coupling
        rows = (; V=view(h.V, ids), rows=view(h.rows, ids), columns=view(h.columns, ids))
        if hasproperty(h, :noise)
            rows = merge(rows, (; noise=view(h.noise, ids), updates=view(h.updates, ids)))
        end
        group = merge(group, (; coupling=merge(h, rows)))
    end
    group
end

mutable struct _SVIBucketState{Q,A,E,P,V}
    q::Q
    adam::A
    unit_entropy::E
    entropy_sum::Float64
    average::P
    averaged_through::V
end

function _svi_bucket_run(run, ids)
    entropy = view(run.unit_entropy, ids)
    average = isnothing(run.average) ? nothing : _svi_bucket_q(run.average, ids)
    _SVIBucketState(_svi_bucket_q(run.q, ids), run.adam, entropy, sum(entropy), average,
        view(run.averaged_through, ids))
end

# Reader sites belong to the original units, independent of the grouping by
# factor shape. A flat array with one interval per unit also covers empty
# readers without padding every unit to the largest reader's width.
function _svi_site_layout(problem)
    sites = problem.sites
    offsets = cumsum(vcat(0, length.(sites.entries)))
    coordinate = Int[sites.slot[problem.touched[i][e]]
        for (i, entries) in enumerate(sites.entries) for e in entries]
    (; offsets, coordinate, position=sites.globals, sites.slot)
end

# The visit of a batch of `B` slots to its reader sites, from RKM's source.
# Only the shapes and types of these examples matter.
function _svi_site_visits(problem, q, B)
    layout = _svi_site_layout(problem)
    T, D = eltype(q.μ), length(q.μ)
    entries, coordinates = length(layout.coordinate), length(layout.position)
    RKM.reader_site_visits(problem.kernels; precision=zeros(T, entries), pull=zeros(T, entries),
        seen=fill(false, length(layout.offsets) - 1), precision_sum=zeros(T, coordinates),
        pull_sum=zeros(T, coordinates), layout.offsets, layout.coordinate, layout.position, batch=zeros(Int, B),
        mean=q.μ, log_scale=q.ρ, draw=q.μ, epsilon=q.μ, gradient=zeros(T, D, B), step=zero(T), scale=zero(T))
end

function _svi_upload_sites(py, sites)
    put(x) = _svi_put(py, x)
    own(x) = _svi_put_own(py, x)
    pytuple((put(reduce(vcat, sites.precision)), put(reduce(vcat, sites.pull)),
        put(collect(sites.seen)), own(sites.precision_sum), own(sites.pull_sum)))
end

function _svi_download_sites!(py, sites, state)
    precision, pull, seen, precision_sum, pull_sum = py.jax.device_get(state)
    host(x) = pyconvert(Array, py.np.asarray(x))
    for (rows, src) in ((sites.precision, precision), (sites.pull, pull))
        flat = host(src)
        start = 1
        for row in rows
            copyto!(row, 1, flat, start, length(row))
            start += length(row)
        end
    end
    # Keep the incremental sums, including their rounding across checkpoints.
    copyto!(sites.seen, host(seen))
    copyto!(sites.precision_sum, host(precision_sum))
    copyto!(sites.pull_sum, host(pull_sum))
end

function _svi_site_inputs(py, draws, opts, B)
    # Zero means padding. Work sampling already combined raw duplicates.
    batch = zeros(Int, length(draws), B)
    for (k, row) in enumerate(draws)
        batch[k, eachindex(row.batch.indices)] = row.batch.indices
    end
    pytuple(map(py.np.asarray, (batch, getproperty.(opts, :site_step), getproperty.(opts, :site_scale))))
end

function _svi_bucket_draw(row, q, bucket, B, orthogonal, reoptimize=0)
    indices = row.batch.indices
    slots = min.(1:B, length(indices))
    mask = collect(1:B .<= length(indices))
    if bucket === nothing
        src = slots
        selected = indices[slots]
        draws = row.units[slots]
    else
        ids = bucket.local_ids[indices[slots]]
        mask .&= ids .> 0
        first_valid = findfirst(mask)
        if isnothing(first_valid)
            # No random values are consumed for padding. The bucket has no
            # visits this iteration and retains its complete device state.
            i = first(bucket.ids)
            d = length(q.M[i])
            f = q.Λ[i]
            zero_draw = f isa BRM._BRMSVIUnitPrecision ? zeros(d + size(f.factor.Β, 2)) :
                orthogonal && d > 0 ? zeros(d, d) : zeros(d)
            draws = fill(zero_draw, B)
            selected = ones(Int, B)
        else
            src = ifelse.(mask, slots, slots[first_valid])
            draws = row.units[src]
            selected = bucket.local_ids[indices[src]]
        end
    end
    i = bucket === nothing ? first(indices) : first(bucket.ids)
    normals = q.Λ[i] isa BRM._BRMSVIUnitPrecision ? stack(draws) :
        stack(u isa AbstractVector ? reshape(u, length(u), 1) : u for u in draws)
    extra = if reoptimize > 0 && orthogonal && BRM._brm_svi_dense_unit(q, i)
        # A skipped bucket draws nothing. Reuse an occupied slot for padding.
        d = length(q.M[i])
        extra_normals = any(mask) ? stack(k -> stack(row.reoptimization[k]; dims=1), src; dims=1) :
            zeros(B, reoptimize, d, d)
        (; extra_normals)
    else
        (;)
    end
    (; batch=selected, mask, weights=mask .* row.batch.weights[slots], normals, extra)
end
