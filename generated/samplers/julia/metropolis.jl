((ws, out, oracle, args)->begin
        local y_position_buffer = ws.banks.y_position_buffer
        local position_buffer = out[1]
        position = args[1]
        noise = args[2]
        uniform = args[3]
        scale = args[4]
        control = args[5]
        logdensity = args[6]
        start = _julia_store!(nothing, _from_usable_start(logdensity, logdensity))
        y_position = (_julia_apart(y_position_buffer) .= position .+ scale .* noise)
        log_hastings = zero(scale)
        accepted = false
        log_acceptance = oftype(scale, -Inf)
        y_logdensity = _julia_store!(nothing, ws.kernels.logdensity(y_position, control))
        log_ratio = (y_logdensity - start) + log_hastings
        log_acceptance = ifelse(isnan(log_ratio) | (y_logdensity == oftype(y_logdensity, Inf)), oftype(log_ratio, -Inf), min(zero(log_ratio), log_ratio))
        accepted = log(uniform) < log_acceptance
        if accepted
            (position, logdensity) = (_julia_store!(position_buffer, y_position), y_logdensity)
        end
        return _julia_outputs!(ws.outputs, out, (position, logdensity, accepted, log_acceptance))
    end)
