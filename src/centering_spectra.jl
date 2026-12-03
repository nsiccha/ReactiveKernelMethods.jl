# Scales of BRM's HSGP (Hilbert-space Gaussian process) and field cells, from
# the hyperparameter arrays `_centering_spectral_arrays` prepares.
@traceable function _centering_constrain(x, coordinate, lower, upper)
    if coordinate == 0
        lower
    elseif isfinite(upper)
        lower + (upper - lower) / (1 + exp(-x[coordinate]))
    else
        lower + exp(x[coordinate])
    end
end

# `log(1 - constrain(x))`. An upper end at one is taken in closed form, so the
# log stays finite as the constrained value approaches it.
@traceable function _centering_log1m(x, coordinate, lower, upper)
    if coordinate == 0
        log1p(-lower)
    elseif upper == 1
        log(upper - lower) - LogExpFunctions.log1pexp(x[coordinate])
    else
        log1p(-_centering_constrain(x, coordinate, lower, upper))
    end
end

@traceable function _centering_hyper_log(x, m, p, j)
    value = zero(eltype(x))
    if m.hpred[p, j] == 0
        value = log(_centering_constrain(x, m.hi[p, j], m.hlo[p, j], m.hhi[p, j]))
    else
        if m.hintercept[p, j] > 0
            value += x[m.hintercept[p, j]]
        end
        if m.hz[p, j] > 0
            sd = _centering_constrain(x, m.hsdi[p, j], m.hsdlo[p, j], m.hsdhi[p, j])
            value += sd * x[m.hz[p, j]]
        end
    end
    value
end

@traceable function _centering_spectral_logscale(x, m, p)
    value = _centering_hyper_log(x, m, p, 1)
    if m.spectrum[p] == 1
        for a in axes(m.omega2, 2)
            if a <= m.n_axes[p]
                j = m.n_rho[p] == 1 ? 2 : a + 1
                rho = exp(_centering_hyper_log(x, m, p, j))
                if m.hpred[p, j] != 0
                    rho = max(rho, m.rho_floor[p])
                end
                value += log(rho * sqrt(convert(eltype(x), 2pi))) / 2 -
                         rho^2 * m.omega2[p, a] / 4
            end
        end
    else
        rho = exp(_centering_hyper_log(x, m, p, 2))
        value += (log(convert(eltype(x), 2)) + log(besselix(m.harmonic[p], 1 / rho^2))) / 2
    end
    # BRM's smooth floor: the scale stays a normal number at every control.
    value > -110 ? value : -150 + LogExpFunctions.log1pexp(value + 150)
end

@traceable function _centering_field_logscale(x, m, p)
    value = _centering_hyper_log(x, m, p, 1)
    if m.field[p] == 1
        if m.share[p] != 0
            value += _centering_log1m(x, m.hi[p, 2], m.hlo[p, 2], m.hhi[p, 2]) / 2
        end
        # A variance-scaled ICAR field's `phi` cell is scaled by 1 / sqrt(s_c).
        value += m.log_scale_shift[p]
    else
        rho = _centering_constrain(x, m.hi[p, 2], m.hlo[p, 2], m.hhi[p, 2])
        step = m.step[p]
        gap = 1 - rho^2
        spread = gap <= 1e-12 ? convert(eltype(x), step) : (1 - rho^(2step)) / gap
        value += (log(m.cdiag[p]) + log(spread)) / 2
    end
    value
end

@traceable function _centering_field_location(x, m, p)
    location = zero(eltype(x))
    if m.phi[p] > 0
        sigma = exp(_centering_hyper_log(x, m, p, 1))
        rho = _centering_constrain(x, m.hi[p, 2], m.hlo[p, 2], m.hhi[p, 2])
        location = sigma * sqrt(rho * exp(m.log_inv_scale[p])) * x[m.phi[p]]
    end
    location
end

# ReactiveKernelsPPL's stick-breaking simplex, from its free coordinates.
@traceable function _centering_log_stick(x, indices, p, a, n, entry)
    value = zero(eltype(x))
    for j in axes(indices, 3)
        if j <= n && j <= entry
            z = x[indices[p, a, j]] + log(convert(eltype(x), n + 1 - j))
            value -= j == entry ? LogExpFunctions.log1pexp(-z) : LogExpFunctions.log1pexp(z)
        end
    end
    value
end
