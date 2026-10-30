# --- source-marker recognition: @node / deepcopy / partial -------------------
#
# The authoring markers the compiler recognizes in captured source. `deepcopy` /
# `partial` are captured in the frozen source; their callee identity is resolved
# through the IDENTITY-CONFIRMED classifier + `kernel_registration`. `!!` is
# recognized off the name. Recognition only — no effect closure/lowering.

# The base callee name of a `:call` head (`deepcopy` / `Base.deepcopy` → :deepcopy).
_kernel_callee_name(c) =
    c isa Symbol ? c :
    (c isa Expr && c.head === :(.) && length(c.args) >= 2 && c.args[2] isa QuoteNode) ?
        c.args[2].value : nothing

# (`_kernel_resolve_binding` — the identity-resolving binding lookup — lives in
# authoring.jl alongside the `@node` lift, which also needs it at load time.)

"""
    _kernel_marker_candidate(ex) -> Symbol | nothing

SYNTACTIC, NON-AUTHORITATIVE candidate classification of a call/macrocall AST:
`:node` / `:deepcopy` / `:partial` / `nothing`, matched by NAME only. A foreign
`Evil.deepcopy` or `Evil.@node` matches too — callers MUST confirm identity via
`_kernel_marker_kind(mod, ex)` before treating a candidate as authoritative.
"""
function _kernel_marker_candidate(ex)
    ex isa Expr || return nothing
    if ex.head === :macrocall && !isempty(ex.args) && _kernel_is_node_macro(ex.args[1])
        return :node
    elseif ex.head === :call && !isempty(ex.args)
        name = _kernel_callee_name(ex.args[1])
        name === :deepcopy && return :deepcopy
        name === :partial && return :partial
    end
    nothing
end

"""
    _kernel_marker_kind(mod::Module, ex) -> Symbol | nothing

AUTHORITATIVE marker classification: the syntactic candidate CONFIRMED by resolving
the callee's actual binding in `mod` to the genuine primitive — ReactiveKernels'
`@node` macro, `Base.deepcopy`, or this package's `partial`. A spoof (`Evil.deepcopy`, `Evil.@node`, or a
rebound name) resolves to `nothing`.
"""
function _kernel_marker_kind(mod::Module, ex)
    cand = _kernel_marker_candidate(ex)
    cand === nothing && return nothing
    bound = _kernel_resolve_binding(mod, ex.args[1])
    if cand === :node
        bound === var"@node" ? :node : nothing
    elseif cand === :deepcopy
        bound === Base.deepcopy ? :deepcopy : nothing
    elseif cand === :partial
        bound === partial ? :partial : nothing
    else
        nothing
    end
end
