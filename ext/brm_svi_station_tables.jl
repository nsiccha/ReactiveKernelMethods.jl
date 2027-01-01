# The tables of one bucket that the generated station terms read
# (src/svi_station_terms.jl). In all of them the station is on the last axis and
# indices start at 1. `ids` are the units of the bucket, in its order.
#
#     _svi_station_model(problem, ids)      where the joint point holds the globals and each station
#     _svi_centering_plan(problem, ids)     the cells that learned centering moves, or `nothing`
#     _svi_centering_names(problem, ids)    what the build decides by, for the same cells
#     _svi_station_prior(problem, ids)      the carried prior of a streaming window, or `nothing`
#
# The first, second and last are data of a run. The names are given to the
# build alone, under `constants`.

_svi_station_model(problem, ids) = (; base=problem.point, global_entries=collect(Int, problem.globals),
    station_entries=stack(collect(Int, problem.units[i]) for i in ids), owners=collect(Int, ids))

# ---- Centering --------------------------------------------------------------
#
# The head of src/svi_centering.jl says what each field is. The plan and the
# names have the same lists in the same order, from the functions that the two
# share. `_svi_centering_metadata` (ext/brm_gpu_svi.jl) gives the same facts to
# the Python, with the station on the first axis and indices from 0.
function _svi_centering_plan(problem, ids)
    (; centering) = problem
    isnothing(centering) && return nothing
    families = map(Tuple(centering.families)) do f
        r = f.record
        known = get(r, :known_scales, nothing)
        known_cor = get(r, :known_cor, nothing)
        (; f.stratum,
            margins=isnothing(r.scales) ? nothing : Tuple((; place=k) for (k, name) in enumerate(r.scales) if !isnothing(name)),
            # BRM writes `nothing` for a margin whose scale is a value of the model.
            known_scales=isnothing(known) ? ones(f.K) : Float64[something(x, 1.0) for x in known],
            known_correlation=isnothing(known_cor) ? nothing : Matrix{Float64}(cholesky(Symmetric(known_cor)).L))
    end
    (blocks, laws) = _svi_centering_parts(centering, ids)
    tables(part) = (; positions=stack(x.positions for x in part), cells=stack(collect(Int, x.cells) for x in part))
    (; families,
        blocks=map(blocks) do part
            choices = _svi_block_families(part)
            location, constant = _svi_population_location(centering, part, length(problem.globals))
            (; tables(part)..., choice=Int[findfirst(==(x.family), choices) for x in part], location, constant)
        end,
        # An element is 0 where the mean and the scale are one number each, and then nothing reads it.
        laws=map(part -> (; tables(part)..., elements=stack(max.(1, x.elements) for x in part)), laws),
        scale_floor=exp(centering.log_scale_floor), exact_scale=exp(centering.log_scale_exact))
end

function _svi_centering_names(problem, ids)
    (; centering) = problem
    isnothing(centering) && return nothing
    correlated(f) = !isnothing(f.record.L) || !isnothing(get(f.record, :known_cor, nothing))
    (blocks, laws) = _svi_centering_parts(centering, ids)
    (; families=map(Tuple(centering.families)) do f
            r = f.record
            (; f.spectral, scale=isnothing(r.scales) ? r.scale : nothing, correlation=r.L,
                margins=isnothing(r.scales) ? nothing : Tuple((; scale=name) for name in r.scales if !isnothing(name)))
        end,
        blocks=map(blocks) do part
            choices = _svi_block_families(part)
            kinds = unique(correlated(centering.families[f]) for f in choices)
            length(kinds) == 1 || throw(ArgumentError("device SVI needs one kind of correlation for the families of a centering block"))
            (; places=Tuple(findfirst(==(f), choices) for f in eachindex(centering.families)), correlated=only(kinds))
        end,
        laws=map(part -> (; mean=centering.ports[first(part).mean], scale=centering.ports[first(part).scale]), laws))
end

# The blocks of random effects and the authored vectors of the units `ids`, in
# BRM's order: one entry for each, with what every unit has there.
function _svi_centering_parts(centering, ids)
    groups = view(centering.instances, ids)
    all(==(length(first(groups))), length.(groups)) ||
        throw(ArgumentError("device SVI needs equal centering instance layouts in each dense bucket"))
    parts = [getindex.(groups, k) for k in eachindex(first(groups))]
    for part in parts
        b = first(part)
        all(x -> typeof(x) == typeof(b) && length(x.positions) == length(b.positions), part) ||
            throw(ArgumentError("device SVI needs aligned centering blocks in the station bucket"))
        hasproperty(b, :family) || all(x -> (x.mean, x.scale) == (b.mean, b.scale), part) ||
            throw(ArgumentError("device SVI needs matching vector-law ports in the station bucket"))
    end
    blocks = Tuple(part for part in parts if hasproperty(first(part), :family))
    laws = Tuple(part for part in parts if !hasproperty(first(part), :family))
    blocks, laws
end
_svi_block_families(part) = unique(getproperty.(part, :family))

# The population location of each margin of a block: its weights on the globals
# and the part that no global moves.
function _svi_population_location(centering, part, D)
    K, N = length(first(part).positions), length(part)
    location, constant = zeros(K, D, N), zeros(K, N)
    for (i, block) in enumerate(part), (j, terms) in enumerate(block.location), (coordinate, weight) in terms
        if coordinate > 0
            location[j, coordinate, i] += weight
        else
            constant[j, i] += weight * centering.base[-coordinate]
        end
    end
    location, constant
end

# ---- The carried prior -------------------------------------------------------

# The prior that the stations of a bucket carry from the previous window, which
# stays frozen over the fit. BRM has permuted each returning unit into its
# current coordinate order. `_svi_carried` (ext/brm_svi_buckets.jl) gives the
# same to the Python.
function _svi_station_prior(problem, ids)
    (; prior, centering) = problem
    isnothing(_svi_carried_shape(prior, first(ids))) && return nothing
    factors = map(i -> BRM.brm_svi_unit_factor(prior.units, i), ids)
    each(read, xs) = stack(read, xs)
    dense = !first(factors).structured
    coupling = prior.coupling[ids]
    (; mean=each(i -> prior.units.M[i], ids),
        precision=dense ? each(f -> Matrix{Float64}(f.precision), factors) : nothing,
        root=dense ? each(f -> Matrix{Float64}(f.root), factors) : nothing,
        log_scale=dense ? nothing : each(f -> f.log_scale, factors),
        loading=dense ? nothing : each(f -> f.loading, factors),
        coupling=isnothing(first(coupling)) ? nothing : (; rows=each(c -> collect(Int, c.rows), coupling),
            columns=each(c -> collect(Int, c.columns), coupling), weights=each(c -> c.W, coupling), center=each(c -> c.center, coupling)),
        logits=isnothing(centering) || isnothing(prior.controls[first(ids)]) ? nothing :
            each(i -> _svi_logits_by_cell(centering.instances[i], centering.ncells[i], prior.controls[i]), ids))
end

# BRM saves one control logit for each coordinate of a unit, and NaN for a
# coordinate that was packed then. The text reads them by cell. There the logit
# of the packed centering stands for NaN: -Inf for a margin, whose packed
# centering is 0, and +Inf for an element of an authored vector, where it is 1.
function _svi_logits_by_cell(instances, ncells, saved)
    logits = fill(NaN, ncells)
    for b in instances, (position, cell) in zip(b.positions, b.cells)
        x = saved[position]
        logits[cell] = isnan(x) ? (hasproperty(b, :family) ? -Inf : Inf) : x
    end
    logits
end

# ---- The generated term of a bucket's stations ---------------------------------

# The JAX module of one station's term, and the data that it reads: its tables
# and the arrays in which its comprehensions collect their cells.
function _svi_station_step(problem, ids)
    native = NativeBinding(_svi_device_only)
    called(names...) = NamedTuple{names}(map(name -> BlackBoxKernel(name; native), names))
    tables = (; model=_svi_station_model(problem, ids), plan=_svi_centering_plan(problem, ids), prior=_svi_station_prior(problem, ids))
    centered = !isnothing(tables.plan)
    globals, point = problem.point[problem.globals], problem.point[problem.units[first(ids)]]
    logits = zeros(centered ? problem.centering.ncells[first(ids)] : 0)
    term = RKM._svi_station_method(problem.kernels,
        centered ? called(:station_logdensity_slope, :model_values, :model_values_slope) : called(:station_logdensity_slope);
        tables, names=_svi_centering_names(problem, ids), values=_svi_model_values(problem.centering, problem.point),
        globals, point, logits)
    # The module takes the tables and those arrays as inputs, which a block holds on the device.
    (; source=_svi_source(term), data=Base.structdiff(term.inputs, (; globals, point, station=1, logits)))
end

# The values of the model that centering reads, by name, at a joint point.
_svi_model_values(::Nothing, point) = nothing
_svi_model_values(centering, point) = isempty(centering.ports) ? (;) :
    NamedTuple{Tuple(centering.ports)}(Tuple(centering.read(point)))
