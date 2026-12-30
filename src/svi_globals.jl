# The global term shared by all station buckets. The model gives a gradient
# in the full joint point. In a later window BRM's frozen Gaussian replaces it.
@kernel _svi_globals() = begin
    at_globals(base, entries, globals) = begin
        joint = copy(base)
        joint[entries] = globals
        return joint
    end

    global_density(base, entries, globals) = begin
        value, direction = global_logdensity_slope(at_globals(base, entries, globals))
        slope = direction[entries]
        return value, slope
    end

    frozen_density(globals, mean, scale, V, lower, logdet_cov) = begin
        deviation = globals .- mean
        pull = factor_precision(scale, V, lower, deviation)
        value, slope = streaming_global(deviation, pull, logdet_cov)
        return value, slope
    end
end

function _svi_model_term(global_logdensity_slope; base, entries, globals)
    hints = (; global_logdensity_slope=(zero(eltype(globals)), base))
    compile_state_transition(_svi_globals, :global_density, (; base, entries, globals);
        bindings=(; global_logdensity_slope), hints, outputs=(:value, :slope))
end

function _svi_frozen_term(kernels; globals, mean, scale, V, lower, logdet_cov)
    inputs = (; globals, mean, scale, V, lower, logdet_cov)
    bindings = _svi_equations(kernels, (:factor_precision, :streaming_global))
    hints = (; factor_precision=globals, streaming_global=(zero(eltype(globals)), globals))
    compile_state_transition(_svi_globals, :frozen_density, inputs; bindings, hints, outputs=(:value, :slope))
end
