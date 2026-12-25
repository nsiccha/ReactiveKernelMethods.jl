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

# What a kernel declares for its inputs holds what a chain gives it, `types` by the kernel's names.
Base.@nospecializeinfer function _check_chain_types(keyword, @nospecialize(spec), @nospecialize(declared),
        @nospecialize(types::NamedTuple))
    for name in keys(types)
        P = declared isa NamedTuple && haskey(declared, name) ? declared[name] :
            spec isa ReactiveKernels.KernelSpec && haskey(getfield(spec, :ports), name) ?
            _port_type(getfield(spec, :ports)[name]) : Any
        types[name] <: P || throw(ArgumentError("a kernel given as `$keyword` declares its input `$name` as $P, " *
            "and a chain of this prototype gives it a $(types[name])"))
    end
end

# A caller of the warm-up `builder` gives its target by one of two keywords, and with a log density the backend that
# differentiates it. `_BACKEND_LOADED` is the text of `src/warmuphmc.jl` that every such message of the warm-ups has.
Base.@nospecializeinfer function _check_target_given(builder, @nospecialize(value_and_gradient),
        @nospecialize(logdensity), @nospecialize(ad_backend))
    isnothing(value_and_gradient) == isnothing(logdensity) && throw(ArgumentError(
        "give `$builder` its target as `value_and_gradient` or as `logdensity`, " *
        (isnothing(logdensity) ? "and this call has neither" : "and not as both")))
    isnothing(logdensity) || !isnothing(ad_backend) || throw(ArgumentError(
        "name the backend that differentiates `logdensity`, $_BACKEND_LOADED (a DifferentiationInterface backend)"))
    # ReactiveKernels takes the backend where it builds a derivative, and its method takes no other value. Asked
    # here, a name or a module is refused by what it is, whichever target reads the backend.
    isnothing(ad_backend) || ad_backend isa DifferentiationInterface.AbstractADType || throw(ArgumentError(
        "`ad_backend` is a DifferentiationInterface backend, $_BACKEND_LOADED; this call gives " *
        "`$(repr(ad_backend))`, a `$(typeof(ad_backend))`"))
end
# The target as a chain of `prototype` calls it, from either keyword. `to_model` is the map of a centring frame.
Base.@nospecializeinfer function _chain_target(@nospecialize(value_and_gradient), @nospecialize(logdensity),
        @nospecialize(to_model), @nospecialize(ad_backend), @nospecialize(prototype::NamedTuple))
    data = haskey(prototype, :data)
    target = isnothing(logdensity) ? value_and_gradient : _density_target(logdensity, to_model, ad_backend,
        eltype(prototype.position), data ? typeof(prototype.data) : nothing)
    _warmup_target(target, prototype; data)
end

# ---- A model's log density as the target --------------------------------------
#
# The model has its log density in its own coordinates. A chain moves in the
# sampler's: with a centring frame the chain's density is the model's at the
# mapped position, plus the log Jacobian of the map. `_chain_density` composes
# the two into one kernel of the position, the controls and the data, with one
# result, and ReactiveKernels differentiates that kernel in the position:
# `backend` natively, `jax.value_and_grad` in emitted JAX. No derivative is
# written here.
#
# It is one graph and not a kernel that calls two others, because an emitted
# module computes once what the data alone determine (`prepare_data`), and
# ReactiveKernels finds that part in the equations of the kernel it
# differentiates, not behind a call in it.

# The chain's density in the chain's precision. Data in double precision give a
# chain in single precision a double.
@kernel _density_plain(density, position, control) = begin
    logdensity = oftype(position[1], density)
end
@kernel _density_framed(density, log_jacobian, position) = begin
    logdensity = oftype(position[1], density + log_jacobian)
end

function _density_target(@nospecialize(model), to_model, backend, ::Type{T}, @nospecialize(D)) where {T}
    density = _chain_density(model, to_model, T, D)
    differentiated = ReactiveKernels.ad_value_and_gradient_kernel(density, backend; active=:position, want=:logdensity)
    results, V = (:logdensity, :gradient), Vector{T}
    if isnothing(D)
        plain = @kernel density_target(position, control) = begin
            joint = differentiated(position, control)
            logdensity = joint[1]
            gradient = joint[2]
        end
        return _typed_kernel(plain, results; position=V, control=V)
    end
    reading = @kernel density_target(position, control, data) = begin
        joint = differentiated(position, control, data)
        logdensity = joint[1]
        gradient = joint[2]
    end
    _typed_kernel(reading, results; position=V, control=V, data=D)
end

function _chain_density(@nospecialize(model), to_model, ::Type{T}, @nospecialize(D)) where {T}
    spec, have, want = _model_boundary(model, T, D)
    parts, types = ReactiveKernels.KernelSpec[], Dict{Symbol,Any}()
    given = isnothing(D) ? () : (:data,)
    place = :position
    if !isnothing(to_model)
        frame = _names_results(to_model) ? _by_position(to_model) : to_model
        place = :_joined_model_position
        _join_part!(parts, types, frame.spec, frame.have => (:position, :control),
            frame.want => (place, :_joined_log_jacobian))
    end
    _join_part!(parts, types, spec, have => (place, given...), (want,) => (:_joined_density,))
    if isnothing(to_model)
        _join_part!(parts, types, _density_plain, (:density, :position, :control) =>
            (:_joined_density, :position, :control), (:logdensity,) => (:logdensity,))
    else
        _join_part!(parts, types, _density_framed, (:density, :log_jacobian, :position) =>
            (:_joined_density, :_joined_log_jacobian, :position), (:logdensity,) => (:logdensity,))
    end
    ReactiveKernels.extract(ReactiveKernels.compose(parts...); have=(:position, :control, given...), want=:logdensity)
end

# A model's kernel, its inputs and its one result, checked against what the
# chain has for it. Its names are its own, so only their number and their types
# can be wrong.
function _model_boundary(@nospecialize(model), ::Type{T}, @nospecialize(D)) where {T}
    pure = model isa PureKernel
    spec = pure ? getfield(model, :spec) : model
    have = pure ? getfield(model, :have) : Tuple(getfield(spec, :have_names))
    given = pure ? getfield(model, :want) : Tuple(getfield(spec, :want_names))
    names, results = _symbol_names(have), _symbol_names(_name_tuple(given))
    chain = isnothing(D) ? (Vector{T},) : (Vector{T}, D)
    spec isa ReactiveKernels.KernelSpec && !isnothing(names) && !isnothing(results) &&
        length(names) == length(chain) && length(results) == 1 || throw(ArgumentError(
        "a kernel given as `logdensity` takes " * (isnothing(D) ?
            "the position alone, because the prototype has no `data`" :
            "the position and the prototype's `data`, in this order") *
        ", and returns the log density alone; this one takes $have and returns $given"))
    _check_chain_types("logdensity", spec, pure ? _port_types(getfield(model, :types)) : nothing,
        NamedTuple{(names...,)}(chain))
    spec, names, only(results)
end

# Adds a kernel to `parts`, which `compose` joins by name. Its inputs and its
# results are pairs of its own names and those that they have in the whole, and
# every other value gets a name that no other part has. `compose` joins ports of
# one type, and `types` has the type of each name of the whole: an input of
# another type reads the value through a kernel that passes it on.
function _join_part!(parts, types, @nospecialize(spec), inputs::Pair, results::Pair)
    rename, k = ReactiveKernels.rename, length(parts) + 1
    ports = getfield(spec, :ports)
    names = Dict{Symbol,Symbol}(port => Symbol(:_joined, k, :_, port) for port in getfield(spec, :port_order))
    joined = (first(inputs)..., first(results)...)
    allunique(joined) || throw(ArgumentError(
        "a kernel of the chain's density has one value as two of its inputs and results, which are $joined"))
    for (port, name) in zip(inputs...)
        S = _port_type(ports[port])
        if get!(types, name, S) == S
            names[port] = name
        else
            push!(parts, rename(_jax_port_bridge(types[name], S), :raw => name, :value => names[port]))
        end
    end
    for (port, name) in zip(results...)
        types[name] = _port_type(ports[port])
        names[port] = name
    end
    push!(parts, rename(spec, names...))
end
