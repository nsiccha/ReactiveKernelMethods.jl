((ws, out, oracle, args)->begin
        ws.validate(ws, out, args)
        local candidate_buffer = ws.banks.candidate_buffer
        local position_buffer = ws.banks.position_buffer
        position = args[1]
        noise = args[2]
        uniform = args[3]
        scale = args[4]
        control = args[5]
        logdensity = args[6]
        log_acceptance = oftype(scale, -Inf)
        candidate = (candidate_buffer .= position .+ scale .* noise)
        proposed_logdensity = _julia_store!(nothing, ws.kernels.logdensity(candidate, control))
        log_hastings = zero(scale)
        log_ratio = (proposed_logdensity - logdensity) + log_hastings
        log_acceptance = ifelse(isnan(log_ratio), oftype(log_ratio, -Inf), min(zero(log_ratio), log_ratio))
        accepted = log(uniform) < log_acceptance
        if accepted
            (position, logdensity) = (_julia_store!(position_buffer, candidate), proposed_logdensity)
        end
        return _julia_outputs!(ws.outputs, out, (position, logdensity, accepted, log_acceptance))
    end)
