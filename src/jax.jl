# Only method control and cache invalidation are emitted here. RK owns all
# emission of PureKernel bodies; foreign implementations are imported as-is.

_python_source(io) = rstrip(join(rstrip.(split(String(take!(io)), '\n')), '\n')) * "\n"

_python_literal(value::Bool) = value ? "True" : "False"
_python_literal(value::Int) = repr(value)
_python_literal(value::Float64) = isfinite(value) ? repr(value) :
    "float(" * repr(isnan(value) ? "nan" : value > 0 ? "inf" : "-inf") * ")"


# The dynamic method backend keeps invalidation flags between calls. Name
# the reads and writes after their fields and inline instruction sequences
# into run(), introducing nested functions only for JAX control flow.
struct _StatefulJAXEmitter
    graph::MethodGraph
    fields::Dict{Symbol,String}
    kernels::Vector{Any}
    kernel_names::Vector{String}
    used_kernels::Set{String}
    used_blocks::Set{String}
end
function _StatefulJAXEmitter(graph; has_between=false)
    used = Set(["state", "states", "value", "values", "valid", "iteration", "carry",
        "counted_step", "test_condition", "computed_outputs", "ready", "bindings"])
    has_between && union!(used, ("requested", "checkify", "_scalar_like"))
    any(c -> c isa _EntryRoom, graph.conditions) && push!(used, "checkify")
    fields = Dict(q.name => ReactiveKernels.Emission.python_identifier(used, q.name) for q in graph.quantities)
    _StatefulJAXEmitter(graph, fields, Any[], String[], Set{String}(), copy(used))
end

# A name for a function of one block, unused so far in the module.
_block_name(e,stem) = ReactiveKernels.Emission.python_identifier(e.used_blocks, stem)

function _state_kernel!(e,kernel,hint)
    i = findfirst(k -> k === kernel, e.kernels)
    isnothing(i) || return e.kernel_names[i]
    name = kernel isa BlackBoxKernel ? kernel.name : hint
    id = ReactiveKernels.Emission.python_identifier(e.used_kernels, name)
    push!(e.kernels, kernel)
    push!(e.kernel_names, id)
    id
end

function _state_read(e, out, indent, field; variable=e.fields[field])
    println(out,indent,"state, $variable = _read_$(e.fields[field])(state)")
end
function _state_write(e, out, indent, field, rhs)
    println(out,indent,"state = _write_$(e.fields[field])(state, $rhs)")
end

function _state_body!(e, out, indent, x::Materialize)
    _state_read(e,out,indent,x.quantity; variable="_")
end
function _state_body!(e, out, indent, x::Assign)
    _state_read(e,out,indent,x.source)
    _state_write(e,out,indent,x.destination,e.fields[x.source])
end
function _state_body!(e, out, indent, x::Transition)
    for n in x.inputs
        _state_read(e,out,indent,n)
    end
    name = _state_kernel!(e,x.kernel,first(x.outputs))
    args = join((e.fields[n] for n in x.inputs),", ")
    multiple = length(x.outputs)>1
    result = multiple ? "computed_outputs" : e.fields[only(x.outputs)]
    println(out,indent,"$result = _kernel_$name($args)")
    # RK returns a named tuple as a dictionary, in the order of its fields.
    multiple && x.kernel isa PureKernel && _procedure_results(x.kernel) == 1 &&
        println(out,indent,"$result = tuple($result.values()) if isinstance($result, dict) else $result")
    for (i,n) in enumerate(x.outputs)
        _state_write(e,out,indent,n,multiple ? "$result[$(i-1)]" : result)
    end
    _state_mark_valid(e,out,indent,x.outputs)
end
function _state_mark_valid(e,out,indent,outputs)
    # The final write of a multi-output publication may invalidate an
    # earlier one. A single write already set its own valid flag.
    length(outputs) == 1 && return
    indices = [e.graph.index[n]-1 for n in outputs]
    println(out,indent,"state = (state[0], state[1].at[jnp.array(",_python_list(indices),")].set(True))")
end
# `repr` writes an empty list as `Int64[]`.
_python_list(indices) = "[" * join(indices, ", ") * "]"
function _state_body!(e,out,indent,x::Sequence)
    foreach(child -> _state_body!(e,out,indent,child),x.instructions)
end
function _state_block!(e,out,indent,stem,body)
    name = _block_name(e,stem)
    println(out,indent,"def $name(state):")
    _state_body!(e,out,indent * "    ",body)
    println(out,indent,"    return state")
    name
end
function _state_body!(e,out,indent,x::Repeat)
    count = e.fields[x.count]
    body = _block_name(e,"advance_" * count)
    _state_read(e,out,indent,x.count)
    println(out,indent,"if not jnp.issubdtype(jnp.asarray($count).dtype, jnp.integer):")
    println(out,indent,"    raise ValueError('repeat count must be a nonnegative integer')")
    # A mapped cond evaluates both arms. Like the resolved _repeat_count,
    # put a checked step's test inside the lane, where cond selects its error.
    # The default callback sees the flag from before any writes in the step.
    # Mask only its argument so a common loop bound stays common.
    checks = get(out, :between_checks, nothing)
    if checks in (:checkify, :debug_check) || get(out, :runtime_checks, :raise) === :debug_check
        println(out,indent,"checkify.debug_check($count >= 0, 'repeat count must be a nonnegative integer')")
    else
        argument = checks === :raise ? "jnp.where(requested, $count, 0)" : count
        println(out,indent,"jax.debug.callback(_check_count, $argument)")
    end
    println(out,indent,"def $body(iteration, state):")
    child = indent * "    "
    isnothing(x.index) || _state_write(e,out,child,x.index,"iteration + 1")
    _state_body!(e,out,child,x.body)
    println(out,child,"return state")
    println(out,indent,"state = jax.lax.fori_loop(0, $count, $body, state)")
end
# A copy takes the values of the fields with their flags: a derived field that
# is stale in the source is stale in the copy, and is computed when it is read.
function _state_body!(e,out,indent,x::CopyFields)
    index, quantities = e.graph.index, e.graph.quantities
    for (d,n) in zip(x.destinations,x.sources)
        isnothing(quantities[index[d]].kernel) && _state_read(e,out,indent,n; variable="_")
    end
    positions(names) = _python_list(index[n]-1 for n in names)
    stale = _python_list(i-1 for i in _dependent_indices(e.graph, Int[index[d] for d in x.destinations]))
    println(out,indent,"state = _copy_fields(state, ",positions(x.destinations),", ",positions(x.sources),", ",stale,")")
end
function _state_body!(e,out,indent,x::Supply)
    second = e.fields[x.second]
    supply = _block_name(e,"supply_" * e.fields[x.quantity])
    println(out,indent,"def $supply(state):")
    _state_read(e,out,indent * "    ",x.second)
    _state_write(e,out,indent * "    ",x.quantity,second)
    println(out,indent,"    return state")
    own, joint = e.graph.index[x.quantity]-1, e.graph.index[x.joint]-1
    println(out,indent,"state = jax.lax.cond(state[1][$own] | state[1][$joint], lambda s: s, $supply, state)")
end
# `x.test` runs before the condition is read, at the start and after each pass.
function _state_body!(e,out,indent,x::While)
    cond = e.fields[x.condition]
    test = isnothing(x.test) ? nothing : _state_block!(e,out,indent,"test_" * cond,x.test)
    body = _block_name(e,"while_" * cond)
    println(out,indent,"def $body(carry):")
    println(out,indent,"    state, _ = carry")
    _state_body!(e,out,indent * "    ",x.body)
    tested(state) = isnothing(test) ? state : "$test($state)"
    println(out,indent,"    return _read_$cond(",tested("state"),")")
    println(out,indent,"state, _ = jax.lax.while_loop(lambda carry: carry[1], $body, _read_$cond(",tested("state"),"))")
end
function _state_body!(e,out,indent,x::Publish)
    for n in x.sources
        _state_read(e,out,indent,n)
    end
    for (dst,src) in zip(x.destinations,x.sources)
        _state_write(e,out,indent,dst,e.fields[src])
    end
    _state_mark_valid(e,out,indent,x.destinations)
end
function _state_body!(e,out,indent,x::SetValue)
    literal = _python_literal(x.value)
    # Both arms of the step must return the same scalar widths. The storage
    # supplies the dtype even for an invalid cache, without invoking its reader.
    rhs = isnothing(get(out, :between_checks, nothing)) ? "jnp.asarray($literal)" :
        "_scalar_like($literal, state[0][$(e.graph.index[x.destination] - 1)])"
    _state_write(e,out,indent,x.destination,rhs)
end
# Whether statements of a method can call a kernel that no target sees into
# (see `_runs_always` for the scheduled program). The module of a method
# computes a quantity where it is read and not current, so a read of anything
# that such a kernel computes, or that depends on it, counts as a call
# (`_reads_opaque`). So does a write that makes such a value stale: the next
# read of it is the call.
function _stales_opaque(g, x::MethodInstruction)
    found = false
    _opaque_writes(x) do n
        found |= haskey(g.index, n) && any(m -> _reads_opaque(g, m), invalidated_by(g, n))
    end
    found
end
# A record copy writes its destinations and reads its sources, and a `Supply`
# reads its two producers.
_opaque_writes(f, x::MethodInstruction) = _each_write(f, x)
_opaque_writes(f, x::CopyFields) = foreach(f, x.destinations)
_opaque_reads(x::MethodInstruction) = _read_names(x)
_opaque_reads(x::CopyFields) = x.sources
_opaque_reads(x::Supply) = (x.joint, x.second)
_calls_opaque(g, x::MethodInstruction) = (x isa Transition && x.kernel isa BlackBoxKernel) ||
    any(n -> _reads_opaque(g, n), _opaque_reads(x)) || _stales_opaque(g, x)
_calls_opaque(g, x::Sequence) = any(i -> _calls_opaque(g, i), x.instructions)
_calls_opaque(g, x::Choose) = _reads_opaque(g, x.condition) || _calls_opaque(g, x.yes) || _calls_opaque(g, x.no)
_calls_opaque(g, x::Repeat) = _reads_opaque(g, x.count) || _calls_opaque(g, x.body)
_calls_opaque(g, x::While) = _reads_opaque(g, x.condition) || (!isnothing(x.test) && _calls_opaque(g, x.test)) ||
    _calls_opaque(g, x.body)
function _state_body!(e,out,indent,x::Choose)
    # `only_saves_work`: not tested in JAX, unless its statements call the model.
    _is_guard(x.condition) && !_calls_opaque(e.graph, x.yes) && return _state_body!(e,out,indent,x.yes)
    condition = e.fields[x.condition]
    _state_read(e,out,indent,x.condition)
    yes = _state_block!(e,out,indent,"when_" * condition,x.yes)
    no = _state_block!(e,out,indent,"unless_" * condition,x.no)
    println(out,indent,"state = jax.lax.cond($condition, $yes, $no, state)")
end

# `runtime_checks` of the JAX emitters: how a failed runtime check is reported.
# `:raise`, the default, raises through a host callback, as ReactiveKernels'
# modules do by default. `:checkify` makes it a `jax.experimental.checkify`
# check: ReactiveKernels emits the kernels so (`jax_source(...; runtime_checks)`),
# every function of a compiled program that the module exports collects its
# checks, and every map the module prints functionalizes them inside the map
# (`python/rkm_checks.py`). `:debug_check` makes it a `checkify.debug_check`,
# which lowers to nothing unless the caller collects it: the functions and the
# maps are those of `:raise`, without its calls of the host.
function _jax_checkify(runtime_checks)
    runtime_checks in (:raise, :checkify, :debug_check) || throw(ArgumentError(
        "`runtime_checks` is `:raise`, `:checkify` or `:debug_check`; got `$(repr(runtime_checks))`"))
    runtime_checks === :checkify
end
_jax_map(runtime_checks) = _jax_checkify(runtime_checks) ? "rkm_checks.lanes" : "jax.vmap"
# What a module says of its mode: nothing for the default.
_jax_mode_preamble(runtime_checks) = runtime_checks === :raise ? "" :
    (runtime_checks === :checkify ? "import rkm_checks\n\n" : "") * "RUNTIME_CHECKS = \"$runtime_checks\"\n"

function _emit_jax_import(out, binding::JAXBinding, name)
    if any(n -> n in _JAX_KEYWORDS, (split(binding.module_name, '.')..., binding.function_name))
        println(out, "from importlib import import_module")
        println(out, "$name = getattr(import_module(", _jax_name(binding.module_name),
            "), ", _jax_name(binding.function_name), ")")
    else
        println(out, "from $(binding.module_name) import $(binding.function_name) as $name")
    end
end

# What a quorum module says about its target, for a consumer who binds a model to it. `bind` refuses a name that
# the module does not ask for (`_emit_jax_bindings`); a consumer reads here what to bind before it does. The module
# says the name under which it takes its target, or `None` for a kernel, which it has inside, as a NUTS module does
# (`jax_nuts_source`). `value_and_gradient` is the name that every consumer binds, so a module that takes its target
# under it has the text it always had, also where the black box brings a JAX function of its own, which `bind`
# replaces. A method without a target says nothing.
function _jax_target(source, graph)
    target = _quorum_target(graph)
    isnothing(target) && return source
    target isa BlackBoxKernel || return source * "\nTARGET_BINDING = None\n"
    target.name === :value_and_gradient ? source : source * "\nTARGET_BINDING = $(_jax_name(target.name))\n"
end
# The kernel that gives a chain its log density and its gradient in one call, or `nothing`.
function _quorum_target(graph::MethodGraph)
    all(n -> haskey(graph.index, n), (:logdensity, :gradient)) || return nothing
    joint = dependencies(graph, :logdensity)
    length(joint) == 1 && joint == dependencies(graph, :gradient) || return nothing
    graph.quantities[graph.index[only(joint)]].kernel
end

function _emit_kernel(out, kernel::BlackBoxKernel, id; rk_options...)
    b = target_binding(kernel, Val(:jax))
    if isnothing(b)
        println(out, "def _default_kernel_$id(*args):")
        message = "supply the JAX callback " * repr(String(kernel.name)) * " to module.bind(...)"
        println(out, "    raise ValueError(", _jax_name(Symbol(message)), ")")
    else
        _emit_jax_import(out, b, "_default_kernel_$id")
    end
    println(out, "_kernel_$id = bindings.get(", _jax_name(kernel.name), ", _default_kernel_$id)\n")
end
function _emit_kernel(out, op::_IndexedStorage{D}, id; rk_options...) where D
    writing = op isa _ReplaceSlice
    args = writing ? "array, index, rhs" : "array, index"
    println(out, "def _kernel_$id($args):")
    println(out, "    from jax.experimental import checkify")
    println(out, "    index = jnp.asarray(index)")
    println(out, "    if index.shape or not jnp.issubdtype(index.dtype, jnp.integer):")
    println(out, "        raise TypeError('slice index must be a scalar integer')")
    # A weak Python shape constant is otherwise coerced to the index dtype.
    # For example, a 256-column array can be indexed by a UInt8 value.
    println(out, "    if jnp.iinfo(index.dtype).bits < 32:")
    println(out, "        index = index.astype(jnp.int32)")
    println(out, "    axis = ", D - 1)
    println(out, "    if axis < 0 or axis >= array.ndim:")
    println(out, "        raise ValueError('indexed dimension exceeds the array rank')")
    println(out, "    n = array.shape[axis]")
    println(out, "    valid = (index >= $(op.origin)) & (index < n + $(op.origin))")
    println(out, "    if isinstance(valid, jax.core.Tracer):")
    println(out, "        checkify.debug_check(valid, 'slice index out of bounds')")
    println(out, "    elif not bool(valid):")
    println(out, "        raise IndexError('slice index out of bounds')")
    println(out, "    shape = array.shape[:axis] + array.shape[axis + 1:]")
    println(out, "    selection = (slice(None),) * axis + (index - $(op.origin),)")
    if writing
        println(out, "    if jnp.shape(rhs) != shape:")
        println(out, "        raise ValueError('replacement slice shape')")
        update = op.add ? "add" : "set"
        println(out, "    return array.at[selection].$(update)(rhs) if n else array")
    else
        println(out, "    return array[selection] if n else jnp.zeros(shape, dtype=array.dtype)")
    end
end
# A Julia Cholesky owns a packed LAPACK array and an orientation flag. At
# the JAX boundary its value is the lower triangle L of A = L*L'. Choose
# these operations by the function and operand types in the selected RK cut.
@kernel _jax_dense_cholesky(matrix) = begin
    lower = oftype.(matrix, ReactiveKernels.rk_cholesky_lower(matrix))
end
@kernel _jax_factor_logdet(lower) = begin
    result = 2 * sum(log.(LinearAlgebra.diag(lower)))
end

# The emitter hands a kernel on as the builder does (the rule at the head of bindings.jl).
Base.@nospecializeinfer function _pure_jax_source(@nospecialize(kernel::PureKernel); rk_options...)
    types = _port_types(getfield(kernel, :types))
    op = _factor_operation(kernel, types)
    if op === :solve
        return nothing
    elseif op === :factor
        return ReactiveKernels.jax_source(_jax_dense_cholesky; have=(:matrix,), want=:lower,
            types=(matrix=Matrix{eltype(only(types))},), rk_options...)
    elseif op === :logdet
        return ReactiveKernels.jax_source(_jax_factor_logdet; have=(:lower,), want=:result,
            types=(lower=Matrix{eltype(only(types))},), rk_options...)
    end
    source = ReactiveKernels.jax_source(getfield(kernel, :spec); have=getfield(kernel, :have), want=getfield(kernel, :want),
        types, rk_options...)
    _refuse_global_inputs(source, length(_name_tuple(getfield(kernel, :have))), getfield(kernel, :spec).ports,
        get(rk_options, :data, ()))
    source
end

# Julia reads a global that is not `const` at each call. From ReactiveKernelsJAX 0.1.68 on such a global is an input of the
# kernel's module, behind the kernel's own or, with `data`, one of its `prepare_data`. The module of a method hands a kernel
# the quantities of the method alone, so its call would stop in Python for a missing argument.
Base.@nospecializeinfer function _refuse_global_inputs(source, have_count::Int, @nospecialize(ports), @nospecialize(data))
    found = if isempty(data)
        k = findfirst(f -> f.name == "kernel", source.functions)
        isnothing(k) ? String[] : first.(source.functions[k].inputs)[have_count+1:end]
    else
        String[String(name) for (_, name) in ReactiveKernels.jax_data_inputs(source) if name ∉ data && !haskey(ports, name)]
    end
    isempty(found) && return nothing
    one = length(found) == 1
    throw(ReactiveKernels.JAXEmissionError(string(one ? "the global " : "the globals ", join(("`$n`" for n in found), ", ", " and "),
        one ? " is" : " are", " not `const`. Julia reads ", one ? "it" : "them", " at each call, and the JAX module of a method has no input for ",
        one ? "it" : "them", ". Declare ", one ? "it" : "them", " `const`, or make ", one ? "it an input" : "them inputs", " of the method")))
end

# The kernel as a method calls it. One result is handed to the method as it is, whether `want` names it alone or in a
# tuple, as in Julia (`_procedure_results`). For a `want` that is a tuple ReactiveKernels writes a JAX function that
# returns a tuple, also with one entry, so the function of one result is written for its name alone.
Base.@nospecializeinfer function _method_jax_source(@nospecialize(kernel::PureKernel); rk_options...)
    want = getfield(kernel, :want)
    want isa Tuple{Symbol} && (kernel = PureKernel(getfield(kernel, :spec), getfield(kernel, :prepared),
        getfield(kernel, :have), only(want), getfield(kernel, :types)))
    _pure_jax_source(kernel; rk_options...)
end
function _emit_kernel(out, kernel::PureKernel, id; rk_options...)
    _emit_pure_jax_source(out, _method_jax_source(kernel; rk_options...), id)
end

function _emit_pure_jax_source(out, ::Nothing, id)
    println(out, "def _kernel_$id(lower, rhs):\n    import jax.scipy.linalg as linalg\n    return linalg.cho_solve((lower, True), rhs)\n")
end

# Write a Python module's lines as the body of a function. The enclosing
# module's own `__future__` import covers the nested scope, where Python
# refuses another.
function _embed_python(out, source)
    for line in split(source, '\n')
        startswith(line, "from __future__ import ") || println(out, "    ", line)
    end
end

# With `prepare`, the module was emitted with prepared data, and its
# `prepare_data` is kept beside the kernel as `_prepare_<id>`.
function _emit_pure_jax_source(out, source, id; prepare=false)
    println(out, "def _build_kernel_$id():")
    _embed_python(out, sprint(io -> write(io, source)))
    if prepare
        println(out, "    return kernel, prepare_data\n")
        println(out, "_kernel_$id, _prepare_$id = _build_kernel_$id()\n")
    else
        println(out, "    return kernel\n")
        println(out, "_kernel_$id = _build_kernel_$id()\n")
    end
end

function _kernel_precision(k::PureKernel)
    types = _port_types(k.types)
    types === nothing && return nothing
    for T in values(types)
        E = T <: AbstractArray ? eltype(T) : T
        E in (Float32, Float64) && return E
    end
    nothing
end

function _kernels_precision(ks)
    found = nothing
    for k in ks
        k isa PureKernel || continue
        T = _kernel_precision(k)
        T === Float64 && return Float64
        T === Float32 && (found = Float32)
    end
    something(found, Float64)
end

"""
    jax_kernels(kernels::NamedTuple; float_type, runtime_checks = :raise)

Load the printer first (`using ReactiveKernelsJAX`).

Emit a named collection of RK kernels as one standalone Python module. With
`runtime_checks = :checkify` a failed runtime check is a
`jax.experimental.checkify` check, which each kernel collects, and with
`:debug_check` one that counts only where the caller collects it
(see `jax_source(::ResolvedMethod)`).
"""
function jax_kernels(kernels::NamedTuple; float_type=_kernels_precision(values(kernels)), runtime_checks=:raise)
    _need_back_end(:jax, :jax_kernels)
    checkify = _jax_checkify(runtime_checks)
    all(k -> k isa PureKernel, kernels) || throw(ArgumentError("jax_kernels expects pure RK kernels"))
    names = Set(String.(keys(kernels)))
    for name in names
        occursin(r"^[A-Za-z_][A-Za-z_0-9]*$", name) &&
            name ∉ _JAX_KEYWORDS && name != "__debug__" ||
            throw(ArgumentError("invalid Python name $name"))
    end
    out = IOBuffer()
    println(out, "# Generated by ReactiveKernelMethods via ReactiveKernels. Do not edit.\nfrom __future__ import annotations\n")
    runtime_checks === :raise || println(out, _jax_mode_preamble(runtime_checks))
    i = 0
    for (name, kernel) in pairs(kernels)
        i += 1
        # Public aliases must not be overwritten by a later private helper.
        while "_kernel_$i" in names || "_build_kernel_$i" in names
            i += 1
        end
        # A caller in Python takes the results as `want` has them.
        _emit_pure_jax_source(out, _pure_jax_source(kernel; float_type, runtime_checks), i)
        println(out, "$name = ", checkify ? "rkm_checks.collected(_kernel_$i)" : "_kernel_$i", "\n")
    end
    _python_source(out)
end

"""
    jax_source(method; float_type, runtime_checks = :raise)

Load the printer first (`using ReactiveKernelsJAX`).

Emit a standalone Python module. Pure kernels are emitted by ReactiveKernels;
black-box kernels keep their target imports. `initialize(**values)` takes every
source value and optional shape/dtype prototypes for invalid caches. Missing
prototypes are evaluated once in dependency order. Derived prototypes are not
considered computed. `run(state)` is JIT-compatible
and preserves lazy invalidation through explicit value/validity carries.
`float_type` is `Float32` or `Float64`, by default the precision its kernels'
types declare (`Float64` if none does). `runtime_checks` is `:raise`,
`:checkify` or `:debug_check` (see `jax_source(::ResolvedMethod)`).
JAX leaves low-rank NUTS directions unchecked, so with `D = I` a single
column `U = [1,1]` and `S = [1/4]` can keep `q₁ + q₂` fixed forever.
"""
function jax_source(method::MethodSpec; float_type=nothing, runtime_checks=:raise)
    _need_back_end(:jax, :jax_source)
    _jax_module(method, nothing; float_type, runtime_checks)
end

function _quorum_precision(q::QuorumMethod)
    q.prototypes !== nothing && return _sampler_precision(q.prototypes)
    _kernels_precision((q.admission, (x.kernel for x in q.method.graph.quantities)...))
end

"""
    jax_source(method::QuorumMethod; float_type, runtime_checks = :raise)

Load the printer first (`using ReactiveKernelsJAX`).

Emit the per-chain module of `jax_source(method.method)` plus
`run_quorum(states, min_completed, thresholds)`. `states` is a batch of chain
states with a leading chain axis (`jax.vmap` of `initialize` or of a writer).
It runs `jax.vmap(run)` rounds inside one `jax.lax.while_loop` until
`min_completed` chains are admitted or none is active, then settles the
remaining verdicts. `thresholds` is the admission kernel's threshold vector.
`PHASES` and `STATUSES` name the phase and status codes. A module that does not
take its target as `value_and_gradient` says so in `TARGET_BINDING`: the name
that `bind` takes, or `None` for a kernel, which the module has inside.
`BINDINGS` holds every name that `bind` takes, as a sorted tuple of strings.

`run(state)` executes only one chain's round. The quorum operations then
read each chain's `between_when` on its updated state, apply `between` where
requested, synchronize the batch if ready and judge the result. If no chain
requests the step, the batch skips it. Otherwise `vmap` evaluates it across
the batch and selects the updated state only for chains that requested it.

`begin_quorum(states, min_completed, thresholds)` creates an explicit carry;
`advance_quorum(carry, max_rounds)` advances a bounded number of rounds. Its
`finished` field distinguishes completion from a budget boundary. The carry
owns the settings and last admission result, so resuming adds no judgment.
`round_quorum` and `judge_quorum` split one advance for external trace storage:
after a round, publish any summary inputs before judging its pending result.
Never run another round before that judgment. All operations are JIT-compatible.
`runtime_checks` is `:raise`, `:checkify` or `:debug_check`; see
`jax_source(::QuorumMethod, ::Tuple)` for what `:checkify` asks of the
operations that run rounds. A method with `data` is refused here: the module
of `jax_source(::QuorumMethod, ::Tuple)` takes them once.
"""
function jax_source(method::QuorumMethod; float_type=_quorum_precision(method), runtime_checks=:raise)
    _need_back_end(:jax, :jax_source)
    isempty(method.data) || throw(ArgumentError(
        "this module keeps every source quantity in a chain's state, and the method has data that stay the same for a " *
        "run ($(join(method.data, ", "))): use `jax_source(method, carried)`, whose module takes them once"))
    _jax_module(method.method, method; float_type, runtime_checks)
end

const _JAX_CHECK_COUNT = """def _check_count(count):
    if count < 0:
        raise ValueError('repeat count must be a nonnegative integer')
"""
const _JAX_SCALAR_LIKE = """def _scalar_like(value, previous):
    if jnp.isscalar(previous):
        dtype = jnp.result_type(previous)
        previous_kind = getattr(dtype, 'kind', None)  # extended dtypes include PRNG keys
        kind = jnp.result_type(value).kind
        if previous_kind == kind or previous_kind in ('i', 'u') and kind in ('i', 'u'):
            return jnp.asarray(value, dtype=dtype)
    return jnp.asarray(value)
"""
const _JAX_COPY_FIELDS = """def _copy_fields(state, destinations, sources, stale):
    values, valid = state
    copied = list(values)
    for destination, source in zip(destinations, sources):
        copied[destination] = values[source]
    if stale:
        cleared = valid.at[jnp.array(stale)].set(False)
    else:
        cleared = valid
    return tuple(copied), cleared.at[jnp.array(destinations)].set(valid[jnp.array(sources)])
"""
const _JAX_QUORUM_PREAMBLE = "QuorumCarry = namedtuple('QuorumCarry', 'states admitted active finished rounds min_completed thresholds pending')\n"
const _JAX_QUORUM_OPERATIONS = ("run_quorum", "begin_quorum", "advance_quorum", "round_quorum", "judge_quorum")

# The graph without the derived values that have no name in the text and that
# nothing reads. A selected record output of compile_state_transition can
# have an anonymous equation that only the caller's output list reads.
# This module has the method body alone and emits a kernel for every
# remaining equation. A named value stays: a caller may read it.
function _without_unread_values(method::MethodSpec, body=method.body; between=nothing)
    graph = method.graph
    read = Set{Symbol}(Iterators.flatten((keys(graph.implicit), keys(graph.seconds), values(graph.seconds))))
    _read_fields!(read, body)
    _each_copy((d, n) -> push!(read, d, n), body)
    # A step can publish a derived value that no instruction reads.
    isnothing(between) || _each_write(n -> push!(read, n), between)
    foreach(q -> union!(read, q.dependencies), graph.quantities)
    unread(q) = !isnothing(q.kernel) && first(String(q.name)) == '#' && q.name ∉ read
    any(unread, graph.quantities) || return graph
    MethodGraph(filter(!unread, graph.quantities); graph.implicit, graph.seconds, graph.layouts, graph.declared, graph.conditions,
        graph.entry_types, graph.entry_axes, graph.entry_held, graph.lengths, graph.unassigned)
end

function _jax_module(method::MethodSpec, quorum; float_type, runtime_checks=:raise)
    vmap = _jax_map(runtime_checks)
    between = isnothing(quorum) ? nothing : quorum.between
    # Discover reads and copies across both parts, but keep run(state) a round alone.
    instructions = isnothing(between) ? method.body :
        Sequence(method.body, Materialize(quorum.between_when), between)
    e = _StatefulJAXEmitter(_without_unread_values(method, instructions; between); has_between=!isnothing(between))
    run = IOBuffer()
    on_request = runtime_checks === :debug_check
    (on_request || any(c -> c isa _EntryRoom, e.graph.conditions)) &&
        println(run, "from jax.experimental import checkify\n")
    println(run, "def run(state):")
    # A branch that the build decided by a size or a type: what this trace
    # holds for the entries decides it the same way, as in the module of a
    # resolved program (resolved_jax.jl).
    for condition in e.graph.conditions
        _entry_python_check(run, "    ", condition, name -> "state[0][$(e.graph.index[name] - 1)]")
    end
    # Without a caller who asks, a count is not checked either (`Repeat`).
    _state_body!(e,IOContext(run, :runtime_checks => runtime_checks),"    ",method.body)
    println(run, "    return state\n")
    if !isnothing(between)
        # Register the step's kernels before writing bindings. Its nested
        # blocks inherit the same check mode and the flag at entry.
        block = IOBuffer()
        step = _state_block!(e, IOContext(block, :between_checks => runtime_checks), "    ", "between", between)
        code = String(take!(block))
        occursin("_scalar_like(", code) && println(run, _JAX_SCALAR_LIKE)
        occursin("checkify.debug_check(", code) && println(run, "from jax.experimental import checkify\n")
        println(run, "BETWEEN_WHEN = ", e.graph.index[quorum.between_when] - 1)
        println(run, "def _after_round(state):\n    requested = state[0][BETWEEN_WHEN]")
        write(run, code)
        println(run, "    return jax.lax.cond(requested, $step, lambda s: s, state)\n")
    end
    for q in e.graph.quantities
        q.kernel === nothing || _state_kernel!(e,q.kernel,q.name)
    end
    admission = quorum === nothing ? nothing : _state_kernel!(e,quorum.admission,:admission)
    sync_kernel = quorum === nothing || quorum.synchronize === nothing ? nothing :
        _state_kernel!(e,quorum.synchronize.kernel,:shared_tuning)
    float_type = something(float_type, _kernels_precision(e.kernels))
    out = IOBuffer()
    println(out, "# Generated by ReactiveKernelMethods. Do not edit.\nfrom __future__ import annotations\nimport jax\nimport jax.numpy as jnp\n")
    println(out, _JAX_CHECK_COUNT)
    _copies_records(instructions) && println(out, _JAX_COPY_FIELDS)
    write(out,take!(run))
    for (name,kernel) in zip(e.kernel_names,e.kernels)
        _emit_kernel(out,kernel,name; float_type, runtime_checks)
    end
    names = [String(q.name) for q in e.graph.quantities]
    println(out, "QUANTITIES = [", join(_jax_name.(names), ", "), "]")
    println(out, "\ndef initialize(**values):")
    sources = [String(q.name) for q in e.graph.quantities if q.kernel === nothing]
    println(out, "    if not set([", join(_jax_name.(sources), ", "), "]).issubset(values) or not set(values).issubset(QUANTITIES):\n        raise ValueError('initialize requires every source and accepts only known quantities')")
    println(out, "    values = {n: jax.tree.map(jnp.asarray, v) for n, v in values.items()}")
    for idx in e.graph.order
        q = e.graph.quantities[idx]
        q.kernel === nothing && continue
        args = join(["values[" * _jax_name(dep) * "]" for dep in q.dependencies], ", ")
        println(out, "    if ", _jax_name(q.name), " not in values:\n        values[", _jax_name(q.name), "] = _kernel_$(_state_kernel!(e,q.kernel,q.name))($args)")
    end
    flags = [q.kernel === nothing ? "True" : "False" for q in e.graph.quantities]
    println(out, "    return tuple(jax.tree.map(jnp.asarray, values[n]) for n in QUANTITIES), jnp.array([", join(flags, ", "), "], dtype=bool)\n")
    for (idx, q) in enumerate(e.graph.quantities)
        i = idx - 1
        field = e.fields[q.name]
        invalidated = [e.graph.index[n]-1 for n in invalidated_by(e.graph, q.name)]
        println(out, "def _write_$field(state, value):\n    values, valid = state")
        for condition in _rooms_of(e.graph, q.name)
            _written_python_check(out, "    ", condition, n -> n === q.name ? "value" : "values[$(e.graph.index[n] - 1)]")
        end
        if !isempty(invalidated)
            println(out, "    valid = valid.at[jnp.array(", repr(invalidated), ")].set(False)")
        end
        println(out, "    return values[:$i] + (value,) + values[$(i+1):], valid.at[$i].set(True)\n")
        println(out, "def _read_$field(state):")
        if q.kernel !== nothing
            println(out, "    def compute(state):")
            args = [e.fields[n] for n in q.dependencies]
            for (dep, arg) in zip(q.dependencies, args)
                println(out, "        state, $arg = _read_$(e.fields[dep])(state)")
            end
            k = _state_kernel!(e,q.kernel,q.name)
            println(out, "        value = _kernel_$k(", join(args, ", "), ")")
            # Reading a cache materializes it, without invalidating other caches.
            println(out, "        values, valid = state\n        return values[:$i] + (value,) + values[$(i+1):], valid.at[$i].set(True)")
            println(out, "    state = jax.lax.cond(state[1][$i], lambda s: s, compute, state)")
        end
        println(out, "    return state, state[0][$i]\n")
    end
    if quorum !== nothing
        summary = e.fields[quorum.summary]
        verdict = e.graph.index[quorum.verdict] - 1
        println(out, "PHASES = ", repr(quorum.phases), "\nSTATUSES = ", repr(quorum.statuses), "\n")
        common = !isempty(quorum.common)
        _emit_quorum_common(out, quorum.common, [e.graph.index[n] - 1 for n in quorum.common])
        reader = isnothing(between) ? nothing : "_read_$(e.fields[quorum.between_when])"
        _emit_quorum_batch(out, vmap, common; between=!isnothing(between), reader)
        if !isnothing(sync_kernel)
            sync = quorum.synchronize
            condition = e.fields[quorum.synchronize_when]
            println(out, "    states, ready = $vmap(_read_$condition)(states)\n    def synchronize(states):")
            for input in sync.inputs
                println(out, "        states, $(e.fields[input]) = $vmap(_read_$(e.fields[input]))(states)")
            end
            args = join([e.fields[n] for n in sync.inputs], ", ")
            println(out, "        result = _kernel_$sync_kernel($args)")
            for (i, output) in enumerate(sync.outputs)
                value = length(sync.outputs) == 1 ? "result" : "result[$(i-1)]"
                println(out, "        states = $vmap(_write_$(e.fields[output]))(states, $value)")
            end
            indices = [e.graph.index[n]-1 for n in sync.outputs]
            println(out, "        states = (states[0], states[1].at[:, jnp.array(", repr(indices), ")].set(True))")
            println(out, "        return states\n    states = jax.lax.cond(jnp.all(ready), synchronize, lambda s: s, states)")
        end
        println(out, "    return states\n")
        _emit_quorum_driver(out, """
    states, summaries = $vmap(_read_$summary)(carry.states)
    verdicts, admitted, active = _kernel_$admission(
        summaries, states[0][$verdict], jnp.asarray(settle), carry.thresholds)
    states = $vmap(_write_$(e.fields[quorum.verdict]))(states, verdicts)
"""; common)
    end
    println(out, "READERS = tuple([", join(["_read_$(e.fields[q.name])" for q in e.graph.quantities], ", "), "])\nWRITERS = tuple([", join(["_write_$(e.fields[q.name])" for q in e.graph.quantities], ", "), "])")
    body = String(take!(out))
    names = ["initialize", "run", "READERS", "WRITERS", "QUANTITIES"]
    quorum === nothing || append!(names, (_JAX_QUORUM_OPERATIONS..., "PHASES", "STATUSES"))
    preamble = quorum === nothing ? "" : _JAX_QUORUM_PREAMBLE
    source = _bound_jax_module(body, names; preamble, runtime_checks)
    quorum === nothing ? source : _jax_target(source, e.graph)
end

# The driver's text for the quantities a batch holds in common (`QuorumMethod`'s
# `common`), at `positions` in a chain's values: the batch's value of each, a
# chain with those values, and the refusal of a batch that differs in one. A
# method without a common quantity gets none of it, and its text is unchanged.
function _emit_quorum_common(out, names, positions)
    isempty(names) && return
    println(out, "_COMMON = (", join(positions, ", "), ",)")
    println(out, "_COMMON_NAMES = (", join(("'$name'" for name in names), ", "), ",)")
    println(out, """
def _common(states):
    return tuple(jax.tree.map(lambda x: x[0], states[0][i]) for i in _COMMON)

def _with_common(state, common):
    values = list(state[0])
    for i, value in zip(_COMMON, common):
        values[i] = value
    return tuple(values), state[1]

def _common_agrees(states):
    return tuple(jnp.all(jnp.asarray([jnp.all(x == x[:1]) for x in jax.tree.leaves(states[0][i])]))
                 for i in _COMMON)

def _check_common(*agrees):
    differing = [name for name, agree in zip(_COMMON_NAMES, agrees) if not agree]
    if differing:
        raise ValueError('the chains of a batch must hold the same ' + ', '.join(differing))
""")
end

# Both quorum modules map a round here. Keep common quantities outside the
# map so a loop over one of them has a single count for the whole batch.
function _emit_quorum_batch(out, vmap, common; between, reader=nothing, carried=false)
    println(out, "def _run_batch(states):")
    common && println(out, "    common = _common(states)")
    lane = common ? "_with_common(s, common)" : "s"
    if carried && !between
        # Preserve the exported text in which _after_round is the identity.
        println(out, "    states = $vmap(lambda s: _after_round(run($lane)))(states)\n")
        return
    end
    run = common ? "lambda s: run($lane)" : "run"
    println(out, "    states = $vmap($run)(states)")
    between || return
    # A mapped cond computes both arms. Skip the map when nobody needs it.
    # Only the stateful module can have a stale flag after the round.
    isnothing(reader) || println(out, "    states, _ = $vmap($reader)(states)")
    step = common ? "$vmap(lambda s: _after_round($lane))" : "$vmap(_after_round)"
    println(out, "    states = jax.lax.cond(jnp.any(states[0][BETWEEN_WHEN]), $step, lambda s: s, states)")
end

function _emit_quorum_driver(out, judgment; accessors="", common::Bool=false)
    refusal = common ? "    jax.debug.callback(_check_common, *_common_agrees(states))\n" : ""
    println(out, """def _check_quorum(min_completed, chains):
    if not 1 <= min_completed <= chains:
        raise ValueError(f'min_completed must lie in 1:{chains}')

def _judge_quorum(carry, settle):
$(judgment)    return carry._replace(states=states, admitted=admitted, active=active, pending=jnp.asarray(False))

def _settle_quorum(carry):
    done = jnp.logical_or(carry.admitted >= carry.min_completed, ~carry.active)
    return jax.lax.cond(jnp.logical_and(~carry.finished, done),
        lambda c: _judge_quorum(c, True)._replace(finished=jnp.asarray(True)), lambda c: c, carry)

def begin_quorum(states, min_completed, thresholds):
    \"\"\"Judge the initial batch once; settings remain part of the carry.\"\"\"
    chains = jax.tree.leaves(states)[0].shape[0]
    jax.debug.callback(_check_quorum, min_completed, chains)
$(refusal)    carry = QuorumCarry(states, jnp.asarray(0), jnp.asarray(True), jnp.asarray(False),
                        jnp.asarray(0), jnp.asarray(min_completed), jnp.asarray(thresholds), jnp.asarray(False))
    return _settle_quorum(_judge_quorum(carry, False))

def round_quorum(carry):
    \"\"\"Run one round; a pending judgment or finished carry is unchanged.\"\"\"
    return jax.lax.cond(jnp.logical_or(carry.finished, carry.pending), lambda c: c,
        lambda c: c._replace(states=_run_batch(c.states), rounds=c.rounds + 1,
                             pending=jnp.asarray(True)), carry)

def judge_quorum(carry):
    \"\"\"Judge a pending round exactly once, settling only on completion.\"\"\"
    return jax.lax.cond(carry.pending,
        lambda c: _settle_quorum(_judge_quorum(c, False)), lambda c: c, carry)

def advance_quorum(carry, max_rounds):
    \"\"\"Advance at most max_rounds; zero leaves even a pending carry unchanged.\"\"\"
    if not jnp.issubdtype(jnp.asarray(max_rounds).dtype, jnp.integer):
        raise ValueError('max_rounds must be a nonnegative integer')
    jax.debug.callback(_check_count, max_rounds)
    target = carry.rounds + max_rounds
    def unfinished(c):
        return jnp.logical_and(~c.finished, c.rounds < target)
    return jax.lax.while_loop(unfinished, lambda c: judge_quorum(round_quorum(c)), carry)

$(accessors)def run_quorum(states, min_completed, thresholds):
    \"\"\"Run lockstep rounds until completion, with the same carry as bounded execution.\"\"\"
    carry = begin_quorum(states, min_completed, thresholds)
    carry = jax.lax.while_loop(lambda c: ~c.finished,
        lambda c: judge_quorum(round_quorum(c)), carry)
    return carry.states
""")
end

# What a module exports besides the functions of a compiled program: its
# constants, and the two functions a caller runs on the host, whose integers
# stay static. Each kernel they call collects its own checks.
const _JAX_HOST_EXPORTS = ("initialize", "prepare_data", "QUANTITIES", "PHASES", "STATUSES", "INPUTS",
    "OUTPUTS", "DATA", "BETWEEN_WHEN", "SYNC_WHEN")
_jax_export(name, checkify) = !checkify || name in _JAX_HOST_EXPORTS ? name :
    name in ("READERS", "WRITERS") ? "tuple(map(rkm_checks.collected, $name))" : "rkm_checks.collected($name)"

# The names that `bind` of a module takes: those that the module's text asks its
# `bindings` for. Every emitter writes such a read as `bindings.get("name", ...)`:
# `_emit_kernel` and `_jax_callee!` for a black box, `_emit_quorum_data` for the
# data of a method. So the body says them itself, and a read that a later emitter
# adds in this form is among them without a list to keep. Each is the Python
# string as it stands in the body, and they are sorted as the names
# themselves, without the quotes around them.
const _JAX_BINDING_READ = r"\bbindings\.get\((\"(?:[^\"\\]|\\.)*\")"
_jax_binding_names(body) = sort!(unique!(String[m.captures[1] for m in eachmatch(_JAX_BINDING_READ, body)]);
    by=literal -> chop(literal; head=1, tail=1))

# `bind` refuses a name that the module does not take, before it builds
# anything. A name left out in silence was a model that a fit did not sample: a
# misspelt target left the module with its default, and a module that has its
# target inside went on with that one. The module says the names it takes in
# `BINDINGS`, a public name beside `TARGET_BINDING` and `DATA`, so that a caller
# who gives one set of functions to several modules can ask each for its own.
function _emit_jax_bindings(out, names)
    println(out, "BINDINGS = (", join(names, ", "), isempty(names) ? ")" : ",)")
    println(out, """

def _check_bindings(names):
    unknown = sorted(set(names).difference(BINDINGS))
    if unknown:
        takes = ", ".join(map(repr, BINDINGS)) if BINDINGS else "nothing: what it calls is inside it"
        raise TypeError("bind() got " + ", ".join(map(repr, unknown))
                        + ", which this module does not take. It takes " + takes)
""")
end

# With `runtime_checks = :checkify` every function of a compiled program that
# the module exports collects its checks (`rkm_checks.collected`). A module of
# another mode than the default says it in `RUNTIME_CHECKS`.
function _bound_jax_module(body, names; preamble="", runtime_checks=:raise)
    checkify = _jax_checkify(runtime_checks)
    module_out = IOBuffer()
    println(module_out, "# Generated by ReactiveKernelMethods. Do not edit.\nfrom __future__ import annotations\nfrom types import SimpleNamespace\nfrom collections import namedtuple\n")
    runtime_checks === :raise || println(module_out, _jax_mode_preamble(runtime_checks))
    isempty(preamble) || println(module_out, preamble)
    _emit_jax_bindings(module_out, _jax_binding_names(body))
    println(module_out, "def bind(**bindings):\n    _check_bindings(bindings)")
    _embed_python(module_out, body)
    exports = join(["$n=" * _jax_export(n, checkify) for n in names], ", ")
    runtime_checks === :raise || (exports *= ", RUNTIME_CHECKS=RUNTIME_CHECKS")
    println(module_out, "    return SimpleNamespace($exports)\n")
    println(module_out, "_default = bind()\n", join(["$n = _default.$n" for n in names], "\n"))
    _python_source(module_out)
end
