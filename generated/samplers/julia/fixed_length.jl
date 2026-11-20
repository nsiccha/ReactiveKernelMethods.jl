((ws, out, oracle, args)->begin
        ws.validate(ws, out, args)
        phase = args[1]
        warmup_index = args[2]
        window_length = args[3]
        draw_index = args[4]
        n_draws = args[5]
        segment_length = args[6]
        count = min(segment_length, max(0, if phase == 1
                        window_length - warmup_index
                    else
                        n_draws - draw_index
                    end))
        return _julia_outputs!(ws.outputs, out, (count,))
    end)
