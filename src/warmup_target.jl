# The target of a warm-up's chain, for `warmuphmc_method` and `fixed_dense_method`: a function that every form calls
# from outside, a kernel of the position and the centring controls, or a model's log density, which ReactiveKernels
# differentiates. A prototype with `data` gives a kernel or a log density the model's data as its last input.
# `_check_target_given` asks that a builder got one of them, and `_chain_target` gives the target as a chain calls it.

# A kernel with one result returns the pair as one tuple: under the name `__return__` that ReactiveKernels gives an
# expression, as in `return -dot(q, q) / 2, -q`, or under its own, as in `return pair`. A method counts the results of a
# kernel by their names, so the two parts get one each, by their place.
@kernel _returned_parts(returned) = begin
    logdensity = returned[1]
    gradient = returned[2]
end
# The same where only a run gives the value, as that of a function. An array of numbers has a first and a second entry
# too, and a chain would go on with them.
@traceable _two_results(returned) = returned
@traceable _two_results(returned::Union{Number,AbstractArray{<:Number}}) = throw(ArgumentError(
    "a warm-up's target returned one value in place of the log density and its gradient"))
@kernel _checked_parts(returned) = begin
    logdensity = _two_results(returned)[1]
    gradient = _two_results(returned)[2]
end
Base.@nospecializeinfer function _name_returned(@nospecialize(kernel::PureKernel), known::Bool)
    spec, result = getfield(kernel, :spec), getfield(kernel, :want)
    ports = getfield(spec, :ports)
    free(name) = haskey(ports, name) ? free(Symbol(:_, name)) : name
    whole, want = result, (free(:_returned_logdensity), free(:_returned_gradient))
    joined = ReactiveKernels.KernelSpec[spec]
    # `compose` joins ports of one type, and a text may declare that of its tuple.
    S = _port_type(ports[result])
    if S !== Any
        whole = free(:_returned)
        push!(joined, ReactiveKernels.rename(_jax_port_bridge(S, Any), :raw => result, :value => whole))
    end
    push!(joined, ReactiveKernels.rename(known ? _returned_parts : _checked_parts, :returned => whole,
        :logdensity => want[1], :gradient => want[2]))
    PureKernel(ReactiveKernels.compose(joined...); have=getfield(kernel, :have), want, types=getfield(kernel, :types))
end
# What the build knows of the one result of a kernel: `:pair`, `:unknown` for a value that only a run gives, or for one
# number and one array the words that refuse them. It knows this by the type that the text declares, or by the layout
# of the value for `examples` of the inputs, which are read and not computed with.
Base.@nospecializeinfer function _known_result(@nospecialize(kernel::PureKernel), examples::Vector{Any})
    spec, result = getfield(kernel, :spec), getfield(kernel, :want)
    number, array = "one number: the gradient is missing", "one array: the log density is missing"
    S = _port_type(getfield(spec, :ports)[result])
    S === Any || return S <: Number ? number : S <: AbstractArray{<:Number} ? array :
        S <: Union{Tuple,NamedTuple} ? :pair : :unknown
    plan = ReactiveKernels.plan(spec; have=getfield(kernel, :have), want=(result,))
    length(plan.have) == length(examples) || return :unknown
    value = try
        _CutLayout(getfield(spec, :graph), getfield(spec, :ports), plan, [result], true)(examples)
    catch err
        # The text does not fit the examples. The method's own layout pass reads it for the same shapes and says so.
        err isa Union{ArgumentError,DimensionMismatch,BoundsError} || rethrow()
        return :unknown
    end
    value isa Union{Tuple,NamedTuple} && return :pair
    value isa Number && return number
    # An array of any length, as the gradient of a chain of one coordinate is one of one entry.
    value isa AbstractArray{<:Number} ? array : :unknown
end

# The target of a warm-up, which the chain's text calls as `logdensity, gradient = target(position, control)`, or
# with the prototype's `data` behind the controls where a method takes them.
# A function stays a call that each form of the method is given, and is passed on as it came. A kernel is part of
# the method, so it is checked here: its inputs take a chain's position, its centring controls and the data, and it
# has two results. Two or more of the chain's own names in another order are refused, because position and controls are
# both vectors and nothing later would tell.
# A kernel without a `PureKernel` around it has the inputs and the results of its text, as in every method.
# A kernel that names its results gives them in the order it names them, as every method takes them. One with one result
# gives the pair as a tuple. One number or one array is refused: the target forgot the other part.
# A kernel that declares no types is given the chain's, because `jax_source` asks for them. The copy keeps the
# slot of the original (`_CalleeSlot`): what the slot holds does not depend on the types.
Base.@nospecializeinfer function _warmup_target(@nospecialize(target), @nospecialize(prototype::NamedTuple);
        data::Bool=false)
    target isa ReactiveKernels.KernelSpec && (target = _sampler_binding(:value_and_gradient, target))
    target isa PureKernel || return target
    chain = data ? (:position, :control, :data) : (:position, :control)
    have, given = getfield(target, :have), getfield(target, :want)
    names, swapped = _symbol_names(have), (:gradient, :logdensity)
    takes = !isnothing(names) && length(names) == length(chain) && !_chain_order_moved(names, chain)
    returns = string(given)
    if takes && given isa Symbol && getfield(target, :spec) isa ReactiveKernels.KernelSpec
        known = _known_result(target, Any[getfield(prototype, name) for name in chain])
        if known isa Symbol
            target = _name_returned(target, known === :pair)
        else
            returns = (given === :__return__ ? "" : "`$given`, which is ") * known *
                ". End its text in `return logdensity, gradient`, or name both in the kernel's `want`. A model's " *
                "log density without a gradient is given as `logdensity`"
        end
    end
    results = given isa NamedTuple ? keys(given) : given
    _names_results(target) && (target = _by_position(target))
    want = getfield(target, :want)
    takes && want isa Tuple && length(want) == 2 && want != swapped && results != swapped || throw(ArgumentError(
        "a kernel given as `value_and_gradient` takes " * (data ?
            "the position, the centring controls and the prototype's `data`" :
            "the position and the centring controls") * " and returns the log " *
        "density and its gradient, each in this order; this one takes $have and returns $returns"))
    V = Vector{eltype(prototype.position)}
    types = NamedTuple{(names...,)}(data ? (V, V, typeof(prototype.data)) : (V, V))
    declared, spec = _port_types(getfield(target, :types)), getfield(target, :spec)
    declared == types && return target
    _check_chain_types("value_and_gradient", spec, declared, types)
    PureKernel(spec, getfield(target, :prepared), have, want, types, getfield(target, :callee))
end
# Whether a kernel has its inputs in another order than the chain. Its names are its own, so one name of the chain's at
# another place says nothing (`have=(:control, :q)` calls the position `control`). Two of them do.
function _chain_order_moved(names, chain)
    known = [i for i in eachindex(chain) if names[i] in chain]
    length(known) > 1 && any(i -> names[i] !== chain[i], known)
end

@kernel _density_framed(density, log_jacobian, position) = begin
    logdensity = oftype(position[1], density + log_jacobian)
end

# The target as a chain of `prototype` calls it, from either keyword. `to_model` is the map of a centring frame.
Base.@nospecializeinfer function _chain_target(@nospecialize(value_and_gradient), @nospecialize(logdensity),
        @nospecialize(to_model), @nospecialize(ad_backend), @nospecialize(prototype::NamedTuple))
    data = haskey(prototype, :data)
    target = isnothing(logdensity) ? value_and_gradient : _density_target(logdensity, to_model, ad_backend,
        eltype(prototype.position), (; data=data ? typeof(prototype.data) : nothing))
    _warmup_target(target, prototype; data)
end
