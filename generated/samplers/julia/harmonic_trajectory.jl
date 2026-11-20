((ws, out, oracle, args)->begin
        ws.validate(ws, out, args)
        local p_buffer = ws.banks.p_buffer
        local q_buffer = ws.banks.q_buffer
        q = _julia_argument!(q_buffer, args[1])
        p = _julia_argument!(p_buffer, args[2])
        dt = args[3]
        steps = args[4]
        for iteration = 1:_repeat_count(steps)
            p = (p_buffer .= p .- (dt ./ 2) .* q)
            q = (q_buffer .= q .+ dt .* p)
            p = (p_buffer .= p .- (dt ./ 2) .* q)
        end
        energy = (dot(q, q) + dot(p, p)) / 2
        return _julia_outputs!(ws.outputs, out, (q, p, energy))
    end)
