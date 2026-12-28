# Two emitters write a pure kernel's mathematics into the method they emit and
# otherwise pass the kernel on whole. The Julia driver calls RK's prepared
# kernel, or RK's writer into the result's slot (`_julia_writer!`), where
# `_julia_math` declines, and for a call with several results, which it does
# not offer to `_julia_math`. The JAX module calls RK's own
# `jax_source` function where `_jax_inline` declines, and for a kernel with
# prepared data. Both decline by returning `nothing`. A test records which
# kernels took that path. Nothing is recorded, and no emitted text differs,
# outside `_recording_emitter_fallbacks`.
const _EMITTER_FALLBACKS = Ref{Union{Nothing,Vector{Tuple{Symbol,Symbol}}}}(nothing)

# Only names cross this call: the builders that reach it take their kernels
# unspecialized.
@noinline function _emitter_fallback!(emitter::Symbol, output::Symbol)
    log = _EMITTER_FALLBACKS[]
    isnothing(log) || push!(log, (emitter, output))
    nothing
end

"""
    _recording_emitter_fallbacks(f) -> (f(), fallbacks)

Run `f` and return its value with one `(emitter, output)` pair for every pure
kernel call an emitter passed on whole while `f` ran: `:julia_math` or
`:jax_inline`, with the first quantity the call writes (`:effect` if it writes
none). Test use only, from one task at a time.
"""
function _recording_emitter_fallbacks(f)
    previous = _EMITTER_FALLBACKS[]
    log = Tuple{Symbol,Symbol}[]
    _EMITTER_FALLBACKS[] = log
    value = try
        f()
    finally
        _EMITTER_FALLBACKS[] = previous
    end
    value, log
end
