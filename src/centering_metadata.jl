# Normalize the public BRM rows on the host. Numerical transformations stay
# in the RK kernels; no BRM implementation types or private functions enter.
# The one function of BRM that the kernels call is public: the scale of an
# HSGP cell, `adaptive_centering_log_scale` (`_centering_hsgp_scales` below).
_centering_empty_scale() = (; constant=0.0, linear=[], unit=[], simplex=[], bounded=[])
_centering_empty_location() = (; coefficient=0, terms=[], containers=Int[], walks=[])

# Every family fills the same row; a field a family does not use keeps the
# neutral value its kernel branch never reads. `hsgp` is an HSGP cell's scale
# record as BayesianRegressionModels gives it, and `nothing` for another family.
function _centering_base(c, b)
    (; effect=c.effect, target=hasproperty(c, :target) ? c.target : b.target,
       log_scale=_centering_empty_scale(), location=_centering_empty_location(),
       conditioning=Int[], correlation=(; free=Int[], cpc=Float64[]), mixing=0,
       hsgp=nothing, hyperparameters=[], field=0, share=false, phi=0,
       log_inv_scale=0.0, cdiag=1.0, step=1, log_scale_shift=0.0)
end

_centering_row(c, b) = _centering_row(c, b, Val(c.family))

_centering_row(c, b, ::Val{:pop}) =
    merge(_centering_base(c, b), (; log_scale=c.scale, offset=c.location.constant))

function _centering_row(c, b, ::Val{:ranef})
    c.term >= 1 && length(c.conditioning) == c.term - 1 ||
        throw(ArgumentError("invalid conditioning row for cell $(c.cell)"))
    merge(_centering_base(c, b), (; log_scale=b.log_scales[c.term], location=c.location,
        conditioning=c.conditioning, correlation=b.correlation,
        mixing=isempty(b.mixing) ? 0 : b.mixing[c.level_index]))
end

# A zero-start `rw` walk's innovation cell has a random-effect cell's fields:
# one term, the walk's SD as its log scale, target 0 and an empty location.
_centering_row(c, b, ::Val{:rw}) = _centering_row(c, b, Val(:ranef))

# An HSGP cell's scale record is kept whole: BayesianRegressionModels' own
# function turns it into the cell's log scale (`_centering_hsgp_scales`), and
# that package refuses a spectrum or a hyperparameter kind it has no formula for.
_centering_row(c, b, ::Val{:hsgp}) =
    _centering_hsgp_row(c, b, merge(_centering_base(c, b), (; hsgp=c.scale)), Val(b.kind))

_centering_hsgp_row(c, b, row, ::Val{:basis}) = row
function _centering_hsgp_row(c, b, row, ::Val{:levels})
    length(c.conditioning) == c.level_index - 1 ||
        throw(ArgumentError("invalid HSGP level conditioning for cell $(c.cell)"))
    merge(row, (; conditioning=c.conditioning, correlation=b.correlation))
end
_centering_hsgp_row(c, b, row, ::Val{K}) where K =
    throw(ArgumentError("unsupported HSGP block kind $K (block $(c.block))"))

function _centering_row(c, b, ::Val{:car})
    base = _centering_base(c, b)
    merge(base, (; field=1, hyperparameters=Any[c.scale.sigma, c.scale.rho],
        share=c.scale.share, log_scale_shift=c.scale.log_scale_shift,
        phi=c.location.phi, log_inv_scale=c.location.log_inv_scale,
        location=merge(base.location, (; coefficient=c.location.intercept))))
end

function _centering_row(c, b, ::Val{:cdar})
    merge(_centering_base(c, b), (; field=2, hyperparameters=Any[c.scale.sigma, c.scale.rho],
        cdiag=c.scale.cdiag, step=c.scale.step))
end

_centering_row(c, b, ::Val{F}) where F =
    throw(ArgumentError("unsupported centering cell family $F (block $(c.block))"))

# The scale of an HSGP cell is BayesianRegressionModels' function of the cell's
# scale record, `adaptive_centering_log_scale`, so that this package holds no
# second copy of the spectra. The package extension for BayesianRegressionModels
# holds the one method: from the records of a frame's HSGP cells, in cell order,
# to `(; table, add)`, where `table` is that package's table of the records
# (`adaptive_centering_scale_table`) and `add(value, x, m, p)` adds cell `p`'s
# floored log scale. The metadata `m` holds the table's arrays under their own
# names beside `m.hsgp`, a cell's record in the table or 0.
function _centering_hsgp_scales end

# The table's arrays and the cells' own are fields of one record, which the
# kernels and every emitted program read as before.
function _centering_hsgp_metadata(data, rows, ::Type{T}) where T
    cells = findall(r -> !isnothing(r.hsgp), rows)
    records = Any[rows[p].hsgp for p in cells]
    applicable(_centering_hsgp_scales, records, T) || throw(ArgumentError(
        "an HSGP centering cell takes its scale from BayesianRegressionModels' " *
        "`adaptive_centering_log_scale`: load that package (`using BayesianRegressionModels`)"))
    scales = _centering_hsgp_scales(records, T)
    shared = intersect(keys(scales.table), (keys(data)..., :hsgp))
    isempty(shared) || throw(ArgumentError(
        "BayesianRegressionModels' scale table and the centering cells both have a field " *
        join(shared, ", ")))
    record = zeros(Int, length(rows))
    record[cells] .= eachindex(cells)
    (; data=merge(data, (; hsgp=record), scales.table), add=scales.add)
end

# A field cell's hyperparameter: a constrained coordinate, or a known value.
_centering_hyperparameter(h) = _centering_hyperparameter(h, Val(get(h, :kind, :bounded)))
_centering_hyperparameter(h, ::Val{:bounded}) = (; coordinate=h.coordinate, lower=h.lower, upper=h.upper)
_centering_hyperparameter(h, ::Val{K}) where K =
    throw(ArgumentError("unsupported centering hyperparameter kind $K"))

# Padding is a known value of one, so a branch a cell does not take still
# evaluates to finite numbers with zero derivative in an emitted program.
function _centering_field_arrays(rows, ::Type{T}) where T
    n = length(rows)
    width = max(2, maximum(length(r.hyperparameters) for r in rows))
    hi = zeros(Int, n, width)
    hlo, hhi = ones(T, n, width), ones(T, n, width)
    for (p, row) in enumerate(rows), (j, h) in enumerate(row.hyperparameters)
        v = _centering_hyperparameter(h)
        hi[p, j], hlo[p, j], hhi[p, j] = v.coordinate, v.lower, v.upper
    end
    (; hi, hlo, hhi, field=Int[r.field for r in rows],
       share=Int[r.share for r in rows], phi=Int[r.phi for r in rows],
       log_inv_scale=T[r.log_inv_scale for r in rows],
       cdiag=T[r.cdiag for r in rows], step=Int[r.step for r in rows],
       log_scale_shift=T[r.log_scale_shift for r in rows])
end
