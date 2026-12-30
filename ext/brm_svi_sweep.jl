# Static pattern table for BRM's selected, channel-expanded conditionals.
function _svi_sweep_layout(field, m)
    reader = field.reader
    reps = Dict{Tuple{Int,Int},Int}()
    ids = Int[]
    pattern = map(eachindex(field.parents)) do j
        get!(reps, (field.layout.pattern[j], field.layout.channel[j])) do
            push!(ids, j)
            length(ids)-1
        end
    end
    rows = [reader.row(j; parents=max(1,m)) for j in ids]
    fixed = first(rows).values !== nothing
    info(h) = (; h.known, h.floor, place=h.place-1)
    (; pattern, hyper=field.places .- 1, spatial=info(reader.spatial), temporal=info(reader.temporal),
        known=reader.factor.known, places=reader.factor.places .- 1, reader.channels,
        c=getproperty.(rows,:c), count=getproperty.(rows,:count),
        values=fixed ? stack(getproperty.(rows,:values); dims=1) : nothing,
        geometry=fixed ? nothing : _svi_field_stack(getproperty.(rows,:geometry)))
end

function _svi_sweep_bucket(field, owners, focus, rows, parents)
    a = field.bucket(owners, focus; rows, parents)
    (; ids=a.ids .- 1, row=a.row .- 1, a.active, a.full, a.scale_only,
        parent=permutedims(a.parent .- 1), mask=permutedims(a.parent_mask))
end

# A visit uses the selected owner and at most two other terms. Count
# their reader union, including the shared prior on an authored window.
const _SVI_SWEEP_TERMS = 3

function _svi_sweep_limits(sweep, geometry, buckets, B)
    n = _SVI_SWEEP_TERMS * B
    readers = map(buckets) do bucket
        counts = [count(i -> i > 0 && bucket.local_ids[i] > 0, ids) for ids in sweep.readers]
        _svi_field_limit(counts, length(bucket.ids), n)
    end
    fields = map(sweep.fields, geometry.fields) do field, f
        m = max(1, f.f.max_items)
        rows = max(1, _svi_field_limit(length.(field.inputs), length(field.parents), n))
        (; m, rows, parents=(m+1)*length(field.reader.channels)-1)
    end
    (; readers, fields, B)
end

function _svi_sweep_data(sweep, buckets, ncells, limits)
    # Index the concatenation of the buckets' logit matrices in unit order.
    offsets = zeros(Int, length(ncells))
    start = 0
    for b in buckets, i in b.ids
        offsets[i] = start
        start += ncells[i]
    end
    map(sweep.fields, limits.fields) do field, shape
        layout = _svi_sweep_layout(field, shape.m)
        control = [i > 0 ? offsets[field.owner[k]] + i - 1 : -1 for (k,i) in enumerate(field.cell)]
        fixed = ones(length(control))
        retained = if !isempty(field.retained)
            width = maximum((length(r.slope.columns) for r in values(field.retained)
                             if r.slope !== nothing); init=0)
            count = length(field.retained)
            columns, weights, center = zeros(Int,count,width), zeros(count,width), zeros(count,width)
            index = fill(-1, length(control))
            for (j,(k,r)) in enumerate(sort!(collect(field.retained); by=first))
                index[k] = j-1
                fixed[k] = r.c
                r.slope === nothing && continue
                cols = eachindex(r.slope.columns)
                columns[j,cols] .= r.slope.columns .- 1
                weights[j,cols] .= r.slope.weights
                center[j,cols] .= sweep.absent.sources[r.source].saved.coupling.center
            end
            (; index, columns, weights, center)
        end
        (; layout..., field.owner, slot=field.slot .- 1, position=field.positions .- 1,
            control, cell=field.cell .- 1, fixed, retained)
    end
end

function _svi_sweep_inputs(py, problem, buckets, q, draws, limits)
    sweep = problem.field_sweep
    readers = _svi_reader_inputs(problem, buckets, q, draws, limits)
    visits = _svi_field_stack(map(draws) do d
        _svi_field_stack([sweep.visits(d.field, min(j, length(d.batch.indices)); terms=_SVI_SWEEP_TERMS)
            for j in 1:limits.B])
    end)
    # Saved draws already include their mean. The device adds the conditional
    # shift once at this iteration's g. Never redraw a missing unit.
    saved = map(draws) do d
        values = Dict{Int,Float64}()
        for (i,z) in zip(d.field.readers,d.field.noise)
            i < 0 || continue
            for (position,slot) in sweep.absent.sources[-i].entries
                values[position] = z[slot]
            end
        end
        values
    end
    plans = map(sweep.fields, limits.fields) do field, shape
        _svi_field_stack(map(draws,saved) do d, values
            focus = sweep.authored ? [0; d.batch.indices] : d.batch.indices
            a = _svi_sweep_bucket(field, d.field.owners, focus, shape.rows, shape.parents)
            isempty(field.retained) && return a
            raw = [a.active[r] && haskey(field.retained,i+1) ? values[field.positions[i+1]] : 0.
                   for (r,i) in enumerate(a.ids)]
            (; a..., raw)
        end)
    end
    _input(py.np, (; readers, visits, plans))
end
