# Normalize the public BRM rows on the host. Numerical transformations stay
# in the RK kernels; no BRM implementation types or private functions enter.
_centering_empty_scale() = (; constant=0.0, linear=[], unit=[], simplex=[], bounded=[])
_centering_empty_location() = (; coefficient=0, terms=[], containers=Int[], walks=[])
_centering_known(value) = (; coordinate=0, lower=value, upper=value)

# Every family fills the same row; a field a family does not use keeps the
# neutral value its kernel branch never reads.
function _centering_base(c, b)
    (; effect=c.effect, target=hasproperty(c, :target) ? c.target : b.target,
       log_scale=_centering_empty_scale(), location=_centering_empty_location(),
       conditioning=Int[], correlation=(; free=Int[], cpc=Float64[]), mixing=0,
       spectrum=0, hyperparameters=[], omega2=Float64[], harmonic=0.0,
       rho_floor=0.0, field=0, share=false, phi=0, log_inv_scale=0.0,
       cdiag=1.0, step=1, log_scale_shift=0.0)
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

_centering_spectrum(::Val{:exp_quad}) = 1
_centering_spectrum(::Val{:periodic}) = 2
_centering_spectrum(::Val{S}) where S = throw(ArgumentError("unsupported HSGP spectrum $S"))

function _centering_row(c, b, ::Val{:hsgp})
    sc = c.scale
    row = merge(_centering_base(c, b), (; spectrum=_centering_spectrum(Val(sc.spectrum)),
        hyperparameters=Any[sc.sigma, sc.length_scales...], omega2=sc.omega2,
        harmonic=get(sc, :harmonic, 0.0), rho_floor=get(sc, :rho_floor, 0.0)))
    _centering_hsgp_row(c, b, row, Val(b.kind))
end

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

function _centering_hyperparameter(h)
    _centering_hyperparameter(h, Val(get(h, :kind, :bounded)))
end
_centering_hyperparameter(h, ::Val{:bounded}) =
    (; coordinate=h.coordinate, lower=h.lower, upper=h.upper, predicted=false,
       intercept=0, z=0, sd=_centering_known(0.0))
_centering_hyperparameter(h, ::Val{:log_predictor}) =
    (; coordinate=0, lower=1.0, upper=1.0, predicted=true,
       intercept=h.intercept, z=h.sd.coordinate == 0 ? 0 : h.z, sd=h.sd)
_centering_hyperparameter(h, ::Val{K}) where K =
    throw(ArgumentError("unsupported centering hyperparameter kind $K"))

# Padding is a known value of one, so a branch a cell does not take still
# evaluates to finite numbers with zero derivative in an emitted program.
function _centering_spectral_arrays(rows, ::Type{T}) where T
    n = length(rows)
    width = max(2, maximum(length(r.hyperparameters) for r in rows))
    hi, hpred, hintercept, hz, hsdi = (zeros(Int, n, width) for _ in 1:5)
    hlo, hhi = ones(T, n, width), ones(T, n, width)
    hsdlo, hsdhi = zeros(T, n, width), zeros(T, n, width)
    omega2 = zeros(T, n, max(1, maximum(length(r.omega2) for r in rows)))
    for (p, row) in enumerate(rows)
        for (j, h) in enumerate(row.hyperparameters)
            v = _centering_hyperparameter(h)
            hi[p, j], hlo[p, j], hhi[p, j] = v.coordinate, v.lower, v.upper
            hpred[p, j], hintercept[p, j], hz[p, j] = v.predicted, v.intercept, v.z
            hsdi[p, j], hsdlo[p, j], hsdhi[p, j] = v.sd.coordinate, v.sd.lower, v.sd.upper
        end
        omega2[p, 1:length(row.omega2)] .= row.omega2
    end
    (; hi, hlo, hhi, hpred, hintercept, hz, hsdi, hsdlo, hsdhi, omega2,
       spectrum=Int[r.spectrum for r in rows], harmonic=T[r.harmonic for r in rows],
       n_axes=Int[length(r.omega2) for r in rows],
       n_rho=Int[max(0, length(r.hyperparameters) - 1) for r in rows],
       rho_floor=T[r.rho_floor for r in rows], field=Int[r.field for r in rows],
       share=Int[r.share for r in rows], phi=Int[r.phi for r in rows],
       log_inv_scale=T[r.log_inv_scale for r in rows],
       cdiag=T[r.cdiag for r in rows], step=Int[r.step for r in rows],
       log_scale_shift=T[r.log_scale_shift for r in rows])
end
