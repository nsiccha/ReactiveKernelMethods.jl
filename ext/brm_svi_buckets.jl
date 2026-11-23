# Factor dimensions, row shapes and centering cell layouts are static within a
# bucket. Station labels in a model's density always refer to the original fit.
function _svi_buckets(problem, q)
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
        key = (length(q.M[i]), rank, coupling, width, cells)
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

function _svi_bucket_draw(row, q, bucket, B, orthogonal)
    indices = row.batch.indices
    slots = min.(1:B, length(indices))
    mask = collect(1:B .<= length(indices))
    if bucket === nothing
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
    (; batch=selected, mask, weights=mask .* row.batch.weights[slots], normals)
end
