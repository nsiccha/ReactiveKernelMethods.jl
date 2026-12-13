((ws, out, oracle, args)->begin
        local p_buffer = out[2]
        local q_buffer = out[1]
        q = args[1]
        p = args[2]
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
