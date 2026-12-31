# The NUTS tree as a part of an author's own sampler. The texts are those of
# the builders (nuts.jl), as one state: the loop over doublings, the rule and the
# draw of a momentum. `nuts_tree` gives them with their kernels, their draws and
# what they take as fixed, so an author's text holds the tree in one line
# (kernel_configured.jl).

# Where the text of the tree has each value that a transition returns.
_nuts_read(name::Symbol) =
    name in (:position, :logdensity, :gradient, :energy) ? (:z, name) :
    startswith(String(name), "left_") ? (:left, Symbol(chopprefix(String(name), "left_"))) :
    startswith(String(name), "right_") ? (:right, Symbol(chopprefix(String(name), "right_"))) : (name,)

# The values whose layout no equation of the tree gives, since a function that
# draws returns them.
const _NUTS_TREE_LAYOUTS = Any[
    :momentum0 => ((:z, :position), only),
    :tree_key => ((:key,), args -> _nuts_keys(only(args)).tree_key),
    :subtree_key => ((:key,), args -> _nuts_keys(only(args)).subtree_key),
    :choice_key => ((:key,), args -> _nuts_keys(only(args)).choice_key),
    :forward => ((:z, :position), Returns(false)),
    :take => ((:z, :position), Returns(false))]

"""
    nuts_tree(; value_and_gradient, rule=:dynamichmc, metric=:diagonal, float_type=Float64,
              randomness=nuts_randomness())
    nuts_tree(; logdensity, ad_backend, ...)

The NUTS tree for a sampler of your own. Give it in `bindings` of
[`compile_state_transition`](@ref), and hold it in the equations of your state
under the name that it has there:

    @kernel counted_nuts(z, visited; step_size, max_depth, key) = begin
        tree = nuts(z; step_size, max_depth, key, observe_leaf! = see!)
        see!(; energy_error) = begin
            visited += 1
        end
        step!() = begin
            step!(tree)
            leaves = tree.n_states
        end
    end
    nuts = nuts_tree(; value_and_gradient, rule=:stan, metric=:diagonal)
    method = compile_state_transition(counted_nuts, :step!, inputs;
        bindings=(; nuts), outputs=(:z, :visited, :leaves))

`step!(tree)` makes one transition. With the same `key` it gives the draw of
[`reactive_nuts_method`](@ref), whose keywords of the same names mean the same here.

- **`z`** is a named tuple with the fields `position` and `inverse_mass`. It may have `control`, which the target
  takes as its second argument and which is `nothing` where it is left out. With the fields `logdensity` and
  `gradient`, those at `position`, a transition does not evaluate the target at its first state. The method returns
  `z` with the fields that it was given.
- **The inputs** besides `z` are `step_size`, `max_depth`, `key` and `divergence_threshold`, which is 1000 where it is
  left out. Give a fresh `key` for each transition. Two calls of `step!(tree)` in one update use the same draws unless
  the update gives `key` a new value between them.
- **`observe_initial!` and `observe_leaf!`** take an update of the state that holds the tree. It is called where an
  observer is, and takes by keyword those of the point's values that it names (manual: "Adding code to a sampler").
  It writes values of its own state, and nothing that the transition computes with.
- **`tree.name`** reads a value that the last transition returned, for each name of [`nuts_outputs`](@ref) of a method
  that records no leaves. No other value of the tree can be read.

The metric is a field of `z`. Assign `z.inverse_mass` after `step!(tree)` to change it for the next transition.

A state can hold several trees. Each has its own settings. Trees that move one `z` are made from the same target, metric
and float type.
"""
function nuts_tree(; value_and_gradient=nothing, logdensity=nothing, ad_backend=nothing, rule=:dynamichmc,
        metric=:diagonal, float_type::Type{T}=Float64, randomness=nuts_randomness()) where {T<:AbstractFloat}
    target = _method_target("nuts_tree", value_and_gradient, logdensity, ad_backend, T, nothing)
    _nuts_tree(T, target, (value_and_gradient, logdensity, ad_backend, T, metric), rule, metric, randomness)
end
# The target stands before a `;` and is taken as `@nospecialize`, as in `_nuts_method`.
Base.@nospecializeinfer function _nuts_tree(::Type{T}, @nospecialize(target), @nospecialize(same::Tuple), rule, metric,
        @nospecialize(randomness)) where {T<:AbstractFloat}
    named = _nuts_rule_name(rule)
    isnothing(named) && throw(ArgumentError("`nuts_tree` takes the rules `:dynamichmc`, `:stan` and `:blackjax`, and " *
        "`$(repr(rule))` is a rule type of another package. Give its observers' work to an update of your own state, " *
        "as in `observe_leaf! = see!` where the state holds the tree"))
    metric === :lowrank && throw(ArgumentError("`nuts_tree` does not take `metric=:lowrank` yet. It takes `:diagonal` " *
        "and `:dense`. `nuts_advance_method` and `nuts_segment_method` build a tree with a low-rank metric"))
    metric in (:diagonal, :dense) ||
        throw(ArgumentError("unknown metric $metric; `nuts_tree` takes `:diagonal` and `:dense`"))
    _draws_from_stream(randomness) && throw(ArgumentError("`nuts_tree` takes a key for each transition, and " *
        "`nuts_randomness(:stream)` makes the keys of a chain itself. Leave `randomness` out, or build the chain with " *
        "`reactive_nuts_method`"))
    vectors = (:momentum, :gradient, :velocity)
    phase = (; input=:z, spec=_nuts_phase(metric), point=:point => keys(_POINT),
        needed=(:position, :inverse_mass), optional=(:control, :logdensity, :gradient, :momentum),
        absent=(; control=nothing), cached=(:logdensity, :gradient), metric=:inverse_mass, vectors,
        numbers=(:logdensity,), kinds=(; position=(T, 1), inverse_mass=(T, metric === :dense ? 2 : 1)),
        said="`nuts_tree` has the keywords `metric`, here `$(repr(metric))`, and `float_type`, here `$T`")
    _ConfiguredState(_joined_state(_nuts_states(named)...), "nuts_tree(...)", (; step! = :step!),
        _nuts_bindings(T, named, metric, target, _nuts_draws(randomness, T, metric)),
        _nuts_constants(named, metric; record=false, observe=false), _NUTS_POINTS, :observe, phase, same,
        NamedTuple{_NUTS_RETURNS}(map(_nuts_read, _NUTS_RETURNS)), _NUTS_TREE_LAYOUTS, (; max_depth=_NUTS_DEPTHS))
end
