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
# In a single graph ReactiveKernels can see which equations depend only
# on data. An emitted warm-up computes those once in `prepare_data`.

# The chain's density in the chain's precision. Data in double precision give a
# chain in single precision a double.
@kernel _density_plain(density, position, control) = begin
    logdensity = oftype(position[1], density)
end

const _BACKEND_LOADED = "as in `ad_backend=AutoEnzyme()` after `using DifferentiationInterface, Enzyme`"

# Both ways of giving a target use the same test for declared input types.
Base.@nospecializeinfer function _density_input_type(@nospecialize(spec), @nospecialize(declared), name)
    declared isa NamedTuple && haskey(declared, name) && return declared[name]
    spec isa ReactiveKernels.KernelSpec || return Any
    ports = getfield(spec, :ports)
    haskey(ports, name) ? _port_type(ports[name]) : Any
end
Base.@nospecializeinfer function _check_chain_types(keyword, @nospecialize(spec), @nospecialize(declared),
        @nospecialize(types::NamedTuple), source=:prototype)
    for (i, name) in enumerate(keys(types))
        P = _density_input_type(spec, declared, name)
        S = types[name]
        S <: P && continue
        given = source === :prototype ? "a chain of this prototype gives it a $S" :
            source === :float_type ? "`float_type=$(eltype(S))` gives it a $S" :
            "the `$(i == 1 ? :position : :control)` of this call is a $S"
        throw(ArgumentError("a kernel given as `$keyword` declares its input `$name` as $P, and $given"))
    end
end

# Only a warm-up with a centring frame can use a backend beside a supplied gradient.
Base.@nospecializeinfer function _check_target_given(builder, @nospecialize(value_and_gradient),
        @nospecialize(logdensity), @nospecialize(ad_backend), frame::Bool=false)
    if isnothing(value_and_gradient) == isnothing(logdensity)
        first = builder == "hamiltonian_monte_carlo" ? "`value_and_gradient` before the `;`" : "`value_and_gradient`"
        throw(ArgumentError("give `$builder` its target as $first or as `logdensity`, " *
            (isnothing(logdensity) ? "and this call has neither" : "and not as both")))
    end
    if isnothing(logdensity)
        frame || isnothing(ad_backend) || throw(ArgumentError("`ad_backend` differentiates a `logdensity`, " *
            "and this call gives `value_and_gradient`, which brings its own gradient"))
    elseif !(logdensity isa Union{ReactiveKernels.KernelSpec,PureKernel})
        what = logdensity isa Function ? "a function" : "a `$(typeof(logdensity))`"
        throw(ArgumentError("a model given as `logdensity` is a kernel, as `@kernel` defines one, and this call " *
            "gives $what. A target that returns both the log density and its gradient is given as `value_and_gradient`"))
    end
    isnothing(logdensity) || !isnothing(ad_backend) || throw(ArgumentError(
        "name the backend that differentiates `logdensity`, $_BACKEND_LOADED (a DifferentiationInterface backend)"))
    # ReactiveKernels takes the backend where it builds a derivative, and its method takes no other value. Asked
    # here, a name or a module is refused by what it is, whichever target reads the backend.
    isnothing(ad_backend) || ad_backend isa DifferentiationInterface.AbstractADType || throw(ArgumentError(
        "`ad_backend` is a DifferentiationInterface backend, $_BACKEND_LOADED; this call gives " *
        "`$(repr(ad_backend))`, a `$(typeof(ad_backend))`"))
end

# Builders without a frame give the model the method's control. A NUTS method
# first sees its value at the entry, so the model alone can declare its type.
Base.@nospecializeinfer function _method_target(builder, @nospecialize(value_and_gradient), @nospecialize(logdensity),
        @nospecialize(ad_backend), ::Type{T}, @nospecialize(control)) where {T}
    _check_target_given(builder, value_and_gradient, logdensity, ad_backend)
    isnothing(logdensity) && return value_and_gradient
    _density_target(logdensity, nothing, ad_backend, T, (; control))
end

function _density_target(@nospecialize(model), to_model, backend, ::Type{T}, @nospecialize(supplied)) where {T}
    spec, have, want, given, types = _model_boundary(model, T, supplied)
    density = _chain_density(spec, have, want, given, to_model, keys(types))
    differentiated = ReactiveKernels.ad_value_and_gradient_kernel(density, backend; active=:position, want=:logdensity)
    results = (:logdensity, :gradient)
    if !haskey(types, :data)
        plain = @kernel density_target(position, control) = begin
            joint = differentiated(position, control)
            logdensity = joint[1]
            gradient = joint[2]
        end
        return _typed_kernel(plain, results, types)
    end
    reading = @kernel density_target(position, control, data) = begin
        joint = differentiated(position, control, data)
        logdensity = joint[1]
        gradient = joint[2]
    end
    _typed_kernel(reading, results, types)
end

function _chain_density(@nospecialize(spec), have, want, given, to_model, inputs)
    parts, types = ReactiveKernels.KernelSpec[], Dict{Symbol,Any}()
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
    ReactiveKernels.extract(ReactiveKernels.compose(parts...); have=inputs, want=:logdensity)
end

# The names of the model's ports are its own. A prototype fixes the number
# of inputs. Otherwise the model decides whether it reads the control.
# Return the model's boundary, the name of its second input in the method
# (if any), and the input types of the differentiated kernel.
function _model_boundary(@nospecialize(model), ::Type{T}, @nospecialize(supplied)) where {T}
    pure = model isa PureKernel
    spec = pure ? getfield(model, :spec) : model
    have = pure ? getfield(model, :have) : Tuple(getfield(spec, :have_names))
    given = pure ? getfield(model, :want) : Tuple(getfield(spec, :want_names))
    names, results = _symbol_names(have), _symbol_names(_name_tuple(given))
    warmup = haskey(supplied, :data)
    counts = warmup ? (isnothing(supplied.data) ? (1,) : (2,)) : (1, 2)
    if !(spec isa ReactiveKernels.KernelSpec && !isnothing(names) && length(names) in counts &&
            !isnothing(results) && length(results) == 1)
        takes = !warmup ? "the position, or the position and the method's `control`, in this order" :
            isnothing(supplied.data) ? "the position alone, because the prototype has no `data`" :
            "the position and the prototype's `data`, in this order"
        throw(ArgumentError("a kernel given as `logdensity` takes $takes, and returns the log density alone; " *
            "this one takes $have and returns $given"))
    end
    declared = pure ? _port_types(getfield(model, :types)) : nothing
    V = Vector{T}
    if warmup
        D = supplied.data
        types = isnothing(D) ? (; position=V, control=V) : (; position=V, control=V, data=D)
        source = :prototype
    else
        C = supplied.control
        source = isnothing(C) ? :float_type : :call
        if length(names) == 1
            isnothing(C) || C === Tuple{} || throw(ArgumentError("a kernel given as `logdensity` that takes " *
                "the position alone reads no `control`, and this call gives one"))
            C = Tuple{}
        elseif isnothing(C)
            C = _density_input_type(spec, declared, names[2])
        end
        types = (; position=V, control=C)
    end
    extra = length(names) == 1 ? () : warmup ? (:data,) : (:control,)
    chain = NamedTuple{(names...,)}(isempty(extra) ? (V,) : (V, types[only(extra)]))
    _check_chain_types("logdensity", spec, declared, chain, source)
    spec, names, only(results), extra, types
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
