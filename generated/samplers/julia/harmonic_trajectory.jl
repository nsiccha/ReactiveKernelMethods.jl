((ws, out, oracle, args)->begin
        local p_buffer = out[2]
        local q_buffer = out[1]
        q = args[1]
        p = args[2]
        dt = args[3]
        steps = args[4]
        for iteration = 1:_repeat_count(steps)
            p = (_julia_apart(p_buffer) .= p .- (dt ./ 2) .* q)
            q = (_julia_apart(q_buffer) .= q .+ dt .* p)
            p = (_julia_apart(p_buffer) .= p .- (dt ./ 2) .* q)
        end
        energy = (dot(q, q) + dot(p, p)) / 2
        return _julia_outputs!(ws.outputs, out, (q, p, energy))
    end)
