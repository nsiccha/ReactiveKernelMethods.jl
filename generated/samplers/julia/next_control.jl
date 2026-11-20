((ws, out, oracle, args)->begin
        ws.validate(ws, out, args)
        local selected_buffer = ws.banks.selected_buffer
        local control_buffer = ws.banks.control_buffer
        local next_buffer = ws.banks.next_buffer
        selected = _julia_argument!(selected_buffer, args[1])
        control = _julia_argument!(control_buffer, args[2])
        phase = args[3]
        adaptive = args[4]
        next = _julia_store!(next_buffer, ws.kernels.compute_next(selected, control, phase, adaptive))
        return _julia_outputs!(ws.outputs, out, (next,))
    end)
