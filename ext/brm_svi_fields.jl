# RK emits positional field reads for records inside an object array.
# Preserve the support vector's rank even when records have equal lengths.
function _input(np, values::AbstractVector{<:BRM._BRMGMRFFootprintSupport})
    out = np.empty(length(values); dtype="object")
    for (i, support) in enumerate(values)
        out[i-1] = _input(np, support)
    end
    out
end

function _input(np, x::Union{BRM._BRMGMRFFootprintSupport,BRM._BRMGMRFFootprint})
    pytuple([_input(np, getfield(x, i)) for i in 1:nfields(x)])
end

# Compact owner plans. All coordinates and pattern numbers here are zero-based
# except the owner labels (owner zero is the shared part).
_svi_field_width(n) = n == 0 ? 0 : nextpow(2, n)
function _svi_field_shape(plan)
    (_svi_field_width(length(plan.own) + length(plan.other)),
        _svi_field_width(length(plan.states)), _svi_field_width(length(plan.patterns)))
end

_svi_field_shapes(fields, i) = fields === nothing ? () :
    map(field -> _svi_field_shape(field.plans[i+1]), fields.fields)

function _svi_field_stack(rows)
    names = keys(first(rows))
    NamedTuple{names}(map(k -> stack(getproperty.(rows, k); dims=1), names))
end

function _svi_owner_plan(field, i)
    terms, states, count = _svi_field_shape(field.plans[i+1])
    terms == 0 && return nothing
    a = field.bucket(i; terms, states, parents=field.f.max_items)
    used = Int.(field.plans[i+1].patterns)
    patterns = used[min.(1:count, length(used))]
    pattern = [a.active[j] ? searchsortedfirst(used, a.pattern[j])-1 : 0 for j in eachindex(a.active)]
    (; a.state_mask, a.owner, slot=a.slot .- 1, a.active, a.owned, state=a.state .- 1,
        parent=a.parent .- 1, a.parent_mask, pattern, patterns=patterns .- 1)
end

function _svi_field_layout(field, buckets)
    owners = map(buckets) do bucket
        plans = map(i -> _svi_owner_plan(field, i), bucket.ids)
        first(plans) === nothing ? nothing : _svi_field_stack(plans)
    end
    shared = _svi_owner_plan(field, 0)
    geometry = _svi_field_stack([field.geometry(p; parents=field.f.max_items)
        for p in 1:(length(field.f.pattern_ptr)-1)])
    length_info(h) = (; h.known, h.floor, place=h.place-1)
    (; owners, shared, geometry, spatial=length_info(field.spatial), temporal=length_info(field.temporal),
       known=field.factor.known, places=field.factor.places .- 1, channels=collect(1:field.f.nchannels))
end

# The union always contains the readers/patterns of owner zero. Even with
# repeats, no more than B distinct nonzero owners can contribute to it.
function _svi_field_limit(counts, n, B)
    shared, rest = first(counts), sort!(counts[2:end]; rev=true)
    min(n, shared + sum(first(rest, B)))
end

function _svi_field_limits(fields, buckets, B)
    readers = map(buckets) do bucket
        counts = [count(i -> bucket.local_ids[i] > 0, owners) for owners in fields.blanket]
        _svi_field_limit(counts, length(bucket.ids), B)
    end
    patterns = map(fields.fields) do field
        _svi_field_limit([length(plan.patterns) for plan in field.plans], length(field.f.pattern_ptr)-1, B)
    end
    (; readers, patterns)
end

function _svi_reader_inputs(buckets, q, draws, limits)
    # BRM has already drawn the union of readers in checkpoint RNG order.
    # Split by factor shape without drawing again, including padding.
    map(buckets, limits.readers) do bucket, width
        i = first(bucket.ids)
        root = q.Λ[i]
        n = length(q.M[i]) + (root isa BRM._BRMSVIUnitPrecision ? size(root.factor.Β, 2) : 0)
        index = fill(-1, length(draws), width)
        noise = zeros(length(draws), width, n)
        for (t, draw) in enumerate(draws)
            col = 0
            for (id, x) in zip(draw.field.readers, draw.field.noise)
                id < 0 && continue
                local_id = bucket.local_ids[id]
                iszero(local_id) && continue
                col += 1
                index[t,col] = local_id-1
                noise[t,col,:] .= x
            end
        end
        (; index, noise)
    end
end

function _svi_field_inputs(py, fields, buckets, q, draws, limits)
    readers = _svi_reader_inputs(buckets, q, draws, limits)
    patterns = map(fields.fields, limits.patterns) do field, width
        out = fill(length(field.f.pattern_ptr)-1, length(draws), width)
        for (t, draw) in enumerate(draws)
            plans = field.plans
            used = reduce(vcat, (plans[i+1].patterns for i in draw.batch.indices);
                          init=copy(first(plans).patterns))
            sort!(unique!(used))
            out[t,1:length(used)] .= used .- 1
        end
        out
    end
    _input(py.np, (; readers, patterns))
end
