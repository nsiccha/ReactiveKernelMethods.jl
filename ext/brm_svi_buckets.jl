# What the port asks of a unit's factor (`brm_svi_unit_factor`): the rank of a
# structured one, whether it is dense with coordinates, and how many normals one
# draw of the unit takes.
_svi_rank(factor) = factor.structured ? size(factor.loading, 2) : nothing
_svi_dense(factor) = !factor.structured && !isempty(factor.root)
_svi_noise_length(problem, q, i) =
    length(problem.units[i]) + something(_svi_rank(BRM.brm_svi_unit_factor(q, i)), 0)

# Factor dimensions, row shapes and centering cell layouts are static within a
# bucket. Station labels in a model's density always refer to the original fit.
function _svi_buckets(problem, q)
    # Learned sweeps use a single input union per iteration. Only the
    # packed path needs the individual owners' padded plan shapes.
    packed = isnothing(get(problem, :field_sweep, nothing)) ? get(problem, :fields, nothing) : nothing
    groups = Vector{Vector{Int}}()
    lookup = Dict()
    for i in eachindex(problem.units)
        h = problem.coupling
        coupling = isnothing(h) ? () : (length(h.rows[i]), length(h.columns[i]))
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
        width = isnothing(problem.centering) ? 0 : problem.centering.ncells[i]
        key = (length(problem.units[i]), _svi_rank(BRM.brm_svi_unit_factor(q, i)), coupling, width, cells,
               _svi_carried_shape(problem.prior, i),
               _svi_field_shapes(packed, i))
        group = get!(lookup, key) do
            push!(groups, Int[])
            length(groups)
        end
        push!(groups[group], i)
    end
    map(groups) do ids
        local_ids = zeros(Int, length(problem.units))
        local_ids[ids] .= eachindex(ids)
        (; ids, local_ids)
    end
end

function _svi_carried_shape(prior, i)
    (isnothing(prior) || !prior.carried[i]) && return nothing
    c = prior.coupling[i]
    (isnothing(c) ? nothing : size(c.W), !isnothing(prior.controls[i]),
        _svi_rank(BRM.brm_svi_unit_factor(prior.units, i)))
end

# The previous window stays frozen over the fit, including a checkpoint resume.
# BRM has permuted each returning unit into its current coordinate order.
function _svi_carried(prior, ids)
    isnothing(_svi_carried_shape(prior, first(ids))) && return nothing
    u = prior.units
    rows(fn) = stack(fn, ids; dims=1)
    factor(i) = BRM.brm_svi_unit_factor(u, i)
    factors = if factor(first(ids)).structured
        (; log_scale=rows(i -> factor(i).log_scale), loading=rows(i -> factor(i).loading))
    else
        (; precision=rows(i -> factor(i).precision), root=rows(i -> factor(i).root))
    end
    c = prior.coupling
    coupling = if !isnothing(c[first(ids)])
        (; rows=rows(i -> c[i].rows .- 1), columns=rows(i -> c[i].columns .- 1),
           weights=rows(i -> c[i].W), center=rows(i -> c[i].center))
    end
    controls = isnothing(prior.controls[first(ids)]) ? nothing : rows(i -> prior.controls[i])
    (; mean=rows(i -> u.M[i]), factors..., coupling, controls)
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
function _svi_site_visits(problem, B)
    layout = _svi_site_layout(problem)
    D, entries, coordinates = length(problem.globals), length(layout.coordinate), length(layout.position)
    RKM.reader_site_visits(problem.kernels; precision=zeros(entries), pull=zeros(entries),
        seen=fill(false, length(layout.offsets) - 1), precision_sum=zeros(coordinates),
        pull_sum=zeros(coordinates), layout.offsets, layout.coordinate, layout.position, batch=zeros(Int, B),
        mean=zeros(D), log_scale=zeros(D), draw=zeros(D), epsilon=zeros(D), gradient=zeros(D, B), step=0.0, scale=0.0)
end

# The five buffers of `brm_svi_state`'s `sites`. The incremental sums cross as
# they are, with their rounding, so that a checkpoint keeps it.
_svi_upload_sites(py, sites) =
    _svi_put(py, (sites.precision, sites.pull, sites.seen, sites.precision_sum, sites.pull_sum))

function _svi_download_sites(py, state)
    precision, pull, seen, precision_sum, pull_sum = (_svi_host(py, x) for x in py.jax.device_get(state))
    (; precision, pull, seen, precision_sum, pull_sum)
end

function _svi_site_inputs(py, draws, opts, B)
    # Zero means padding. Work sampling already combined raw duplicates.
    batch = zeros(Int, length(draws), B)
    for (k, row) in enumerate(draws)
        batch[k, eachindex(row.batch.indices)] = row.batch.indices
    end
    pytuple(map(py.np.asarray, (batch, getproperty.(opts, :site_step), getproperty.(opts, :site_scale))))
end

function _svi_bucket_draw(row, problem, q, bucket, B, orthogonal, reoptimize=0)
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
            n = _svi_noise_length(problem, q, i)
            zero_draw = orthogonal && _svi_dense(BRM.brm_svi_unit_factor(q, i)) ? zeros(n, n) : zeros(n)
            draws = fill(zero_draw, B)
            selected = ones(Int, B)
        else
            src = ifelse.(mask, slots, slots[first_valid])
            draws = row.units[src]
            selected = bucket.local_ids[indices[src]]
        end
    end
    i = bucket === nothing ? first(indices) : first(bucket.ids)
    factor = BRM.brm_svi_unit_factor(q, i)
    normals = factor.structured ? stack(draws) :
        stack(u isa AbstractVector ? reshape(u, length(u), 1) : u for u in draws)
    extra = if reoptimize > 0 && orthogonal && _svi_dense(factor)
        # A skipped bucket draws nothing. Reuse an occupied slot for padding.
        d = length(problem.units[i])
        extra_normals = any(mask) ? stack(k -> stack(row.reoptimization[k]; dims=1), src; dims=1) :
            zeros(B, reoptimize, d, d)
        (; extra_normals)
    else
        (;)
    end
    (; batch=selected, mask, weights=mask .* row.batch.weights[slots], normals, extra)
end
