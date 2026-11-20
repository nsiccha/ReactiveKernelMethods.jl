((ws, out, oracle, args)->begin
        ws.validate(ws, out, args)
        local position_buffer = ws.banks.position_buffer
        local noise_buffer = ws.banks.noise_buffer
        local candidate_buffer = ws.banks.candidate_buffer
        position = _julia_argument!(position_buffer, args[1])
        noise = _julia_argument!(noise_buffer, args[2])
        uniform = args[3]
        scale = args[4]
        control = args[5]
        logdensity = args[6]
        accepted = false
        log_acceptance = oftype(scale, -Inf)
        supported = true
        if supported
            candidate = (candidate_buffer .= position .+ scale .* noise)
            proposed_logdensity = _julia_store!(nothing, ws.kernels.logdensity(candidate, control))
            log_hastings = zero(scale)
            log_ratio = (proposed_logdensity - logdensity) + log_hastings
            log_acceptance = ifelse(isnan(log_ratio), oftype(log_ratio, -Inf), min(zero(log_ratio), log_ratio))
            accepted = log(uniform) < log_acceptance
            if accepted
                (position, logdensity) = (_julia_store!(position_buffer, candidate), proposed_logdensity)
            end
        end
        return _julia_outputs!(ws.outputs, out, (position, logdensity, accepted, log_acceptance))
    end)
