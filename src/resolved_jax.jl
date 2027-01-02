# A publication is an ordinary parallel Python assignment. Each control-flow
# function owns its carry variables. A write to an enclosing name gets a local
# spelling so reads from the enclosing scope keep Python's lexical semantics.
struct _JAXScope
    values::Dict{Symbol, String}
    owned::Set{Symbol}
    arrays::Dict{String, String}
    snapshots::Dict{Symbol, Symbol}
    protected::Set{String}
    # Reads emitted in this scope or any nested branch/loop. Metadata-only
    # snapshots do not count: a data port consumed by prepare_data need not
    # also become a raw JAX argument.
    reads::Set{String}
end
Base.copy(scope::_JAXScope) = _JAXScope(copy(scope.values), Set{Symbol}(), copy(scope.arrays),
    copy(scope.snapshots), copy(scope.protected), scope.reads)
function _jax_read(scope::_JAXScope, name)
    value = scope.values[name]
    push!(scope.reads, value)
    value
end
_jax_read(scope::_JAXScope, name, default) = haskey(scope.values, name) ? _jax_read(scope, name) : default
_jax_values(scope::_JAXScope, names) = map(name -> _jax_read(scope, name), names)
_jax_values(env, names) = map(name -> env[name], names)
_jax_args(env, names) = join(_jax_values(env, names), ", ")
_jax_tuple(env, names) = isempty(names) ? "()" : "(" * _jax_args(env, names) * ",)"

function _jax_name(name)
    chars = map(collect(String(name))) do c
        isprint(c) && c ∉ ('"', '\\') ? string(c) : "\\U" * string(UInt32(c); base=16, pad=8)
    end
    "\"" * join(chars) * "\""
end

const _JAX_KEYWORDS = Set(split("""
    False None True and as assert async await break class continue def del elif else
    except finally for from global if import in is lambda nonlocal not or pass raise
    return try while with yield"""))
const _JAX_RESERVED = union(_JAX_KEYWORDS, split("""
    __debug__ float jax jnp checkify bindings callbacks SimpleNamespace transition
    INPUTS OUTPUTS STATIC_INPUTS STATIC_FIELDS _static_size _outputs _returned _scalar_like _boolean _repeat_count _record_input _check_data _check_handed"""))

# `##joint#225` is `joint`: the number is the session's. So is `##joint#225#2`, the name that the same equation has where
# the method builds it a second time (`_kernel_scratch!`).
function _jax_stem(name)
    s = replace(String(name), r"^##([^#]+)(#\d+)+$" => s"\1")
    s = replace(s, r"[^A-Za-z0-9_]+" => "_")
    isempty(s) && return "value"
    occursin(r"^[A-Za-z_]", s) ? s : "value_" * s
end

function _jax_fresh!(used, name)
    base = _jax_stem(name)
    local_name = base
    i = 1
    while local_name in used
        i += 1
        local_name = "$(base)_$i"
    end
    push!(used, local_name)
    local_name
end

# An inline expression must be a single straight-line RK result. Keep its
# conversions and grouping. General RK programs, scopes and shape checks
# keep the complete Python function produced by RK.
struct _JAXInline
    inputs::Vector{String}
    arrays::Set{String}
    expression::String
    result::String
    returned::String
end

# `prepare` names the RK `prepare_data` of a kernel emitted with run-fixed data
# ports (`jax_source(...; data)`), or is empty. `results` are the types that RK
# gives the results of a kernel, and empty for a callee of another kind.
struct _JAXCallee
    name::String
    inline::Union{Nothing, _JAXInline}
    prepare::String
    results::Vector{Any}
end
_JAXCallee(name, inline, prepare="") = _JAXCallee(name, inline, prepare, Any[])
_with_results(f::_JAXCallee, source) = _JAXCallee(f.name, f.inline, f.prepare, _jax_results(source))
_jax_results(::Nothing) = Any[]
function _jax_results(source)
    k = findfirst(f -> f.name == "kernel", source.functions)
    isnothing(k) ? Any[] : Any[last(output) for output in source.functions[k].outputs]
end

# The prepared data of the calls of one kernel whose data ports read the same
# run-fixed inputs: the module's `prepare_data` computes it as `key`, by the
# kernel's `prepare` from those inputs (`ports`: RK's name for each port and
# the entry input it reads), and `transition` takes it by that name. RK casts
# a port's value to the types in its kind (`kinds`, `_data_kind`).
struct _JAXPrepared
    key::String
    prepare::String
    ports::Vector{Pair{String, Symbol}}
    kinds::Vector{String}
end

mutable struct _ResolvedJAX
    graph::MethodGraph
    names::Dict{Symbol, String}
    used::Set{String}
    callees::IdDict{Any, _JAXCallee}
    helpers::IOBuffer
    float_type::DataType
    # How the kernels report a failed runtime check (`_jax_checkify`).
    runtime_checks::Symbol
    enable_x64::Bool
    prototypes::NamedTuple
    # The integers JAX knows while it traces, each with its one producing call
    # (`_jax_static_integers`), and the fused kernels made for readers of them.
    statics::Dict{Symbol, Tuple{PureKernel, Tuple{Vararg{Symbol}}}}
    fused::IdDict{Any, Dict{Any, Any}}
    # Run-fixed data (`jax_source(...; data)`): the entry inputs declared data,
    # the quantities computed from them alone, each with its one producing call
    # (`_jax_run_fixed`), the quantities that copy a declared input (`x = s.k`)
    # and are no entry inputs themselves, with the input (`_jax_data_aliases`),
    # and the prepared data of the calls that read them.
    program::Union{Nothing, ResolvedMethod}
    data::Tuple{Vararg{Symbol}}
    fixed::Dict{Symbol, Tuple{PureKernel, Tuple{Vararg{Symbol}}}}
    aliases::Dict{Symbol, Symbol}
    prepared::Vector{_JAXPrepared}
    sites::Dict{Any, String}
    # Pure producers of individual value snapshots that depend partly on data.
    # Unlike `fixed`, these describe values at one point in one lexical scope.
    mixed::Dict{Symbol, Tuple{PureKernel, Tuple{Vararg{Symbol}}}}
    # Whether `mixed` also holds the calls that build a record, where no data
    # is declared (`_resolved_jax_body`).
    records::Bool
end

const _JAXProducers = Dict{Symbol, Tuple{PureKernel, Tuple{Vararg{Symbol}}}}

function _ResolvedJAX(graph, float_type, prototypes=(;); statics=_JAXProducers(), program=nothing, data=(),
        fixed=_JAXProducers(), aliases=Dict{Symbol, Symbol}(), runtime_checks=:raise, records=false)
    used = Set{String}(_JAX_RESERVED)
    push!(used, "jsp")
    # The names of inputs and state fields win over those of an update's locals.
    names = Dict(q.name => ReactiveKernels.Emission.python_parameter(used, _local_name(q.name))
        for q in sort(graph.quantities; by=q -> _local_name(q.name) !== q.name))
    _ResolvedJAX(graph, names, used, IdDict{Any, _JAXCallee}(),
        IOBuffer(), float_type, runtime_checks, false, prototypes, statics, IdDict{Any, Dict{Any, Any}}(),
        program, Tuple(data), fixed, aliases, _JAXPrepared[], Dict{Any, String}(), _JAXProducers(), records)
end
function _jax_value!(e, scope, q; local_input=false)
    old = get(scope.values, q, nothing)
    name = if local_input || isnothing(old)
        e.names[q]
    elseif q in scope.owned
        old
    else
        _jax_fresh!(e.used, e.names[q])
    end
    name in scope.protected && (name = _jax_fresh!(e.used, e.names[q]))
    push!(scope.owned, q)
    delete!(scope.arrays, name)
    delete!(scope.snapshots, q)
    scope.values[q] = name
end
_jax_label!(e, hint) = _jax_fresh!(e.used, hint)

# Only identifiers used as bare operands are substituted. Qualified
# operations and dtype keywords retain the spelling supplied by RK.
const _JAX_TOKEN = r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?:=(?!=))?"
function _jax_straight_line(expr, operands)
    occursin(r"^[A-Za-z_0-9.,+*/%<>=!&|~()@^:\[\] \-]+$", expr) || return false
    all(eachmatch(_JAX_TOKEN, expr)) do m
        t=m.match
        (t in operands || startswith(t,"jnp.") || startswith(t,"jax.nn.") || startswith(t,"jsp.") ||
            (startswith(t,"jax.lax.") && t ∉ ("jax.lax.cond","jax.lax.while_loop","jax.lax.fori_loop","jax.lax.scan","jax.lax.switch")) ||
            t in ("True","False","None","dtype="))
    end
end

# A decorator, another entry point, or additional module initialization
# can affect execution or autodiff even for a short numerical body.
const _RK_JAX_HEADER = Set([
    "\"\"\"Generated by ReactiveKernels.jax_source; do not edit.\"\"\"",
    "from __future__ import annotations", "from typing import Any", "import jax",
    "import jax.numpy as jnp", "import jax.scipy.linalg",
    "import jax.scipy.special as jsp", "from jax.typing import ArrayLike",
    "jax.config.update(\"jax_enable_x64\", True)",
])
function _jax_inline(source)
    isnothing(source) && return nothing
    length(source.functions) == 1 || return nothing
    lines = split(source.text, '\n')
    start = findfirst(line -> startswith(line, "def kernel("), lines)
    isnothing(start) && return nothing
    all(line -> isempty(line) || startswith(line, "#") || line in _RK_JAX_HEADER,
        @view lines[1:start-1]) || return nothing
    args = first.(only(source.functions).inputs)
    signature = match(r"^def kernel\(([^)]*)\) -> [^:]+:$", lines[start])
    isnothing(signature) && return nothing
    params = isempty(signature[1]) ? String[] : split(signature[1], ',')
    args == [strip(first(split(p, ':'))) for p in params] || return nothing
    arrays = Set{String}()
    index = start + 1
    index <= length(lines) && startswith(lines[index],"    \"\"\"") && (index += 1)
    while index <= length(lines)
        m = match(r"^    (\w+) = jnp\.asarray\(\1\)$", lines[index])
        (isnothing(m) || !(m[1] in args)) && break
        push!(arrays, m[1])
        index += 1
    end
    live_ops = copy(args)
    assigns = Pair{String,String}[]
    while index <= length(lines) && !startswith(lines[index], "    return ")
        assign = match(r"^    ([A-Za-z_][A-Za-z0-9_]*) = (.+)$", lines[index])
        isnothing(assign) && return nothing
        lhs, rhs = assign[1], assign[2]
        lhs ∉ live_ops && lhs ∉ _JAX_KEYWORDS && _jax_straight_line(rhs, live_ops) || return nothing
        push!(assigns, lhs => rhs)
        push!(live_ops, lhs)
        index += 1
    end
    1 <= length(assigns) <= 8 && index <= length(lines) || return nothing
    ret = match(r"^    return (.+)$", lines[index])
    isnothing(ret) && return nothing
    all(isempty, @view lines[index+1:end]) || return nothing
    result, expression = last(assigns)
    _jax_straight_line(ret[1], (result,)) || return nothing
    count(m -> m.match == result, eachmatch(_JAX_TOKEN, ret[1])) == 1 || return nothing
    packed = isempty(@view assigns[1:end-1]) ? expression :
        join([string(k, " = ", v) for (k, v) in @view assigns[1:end-1]], "\n") * "\n" * expression
    _JAXInline(args, arrays, packed, result, ret[1])
end

function _jax_inline_call(e, out, indent, scope, recipe, args)
    words = Dict(zip(recipe.inputs, args))
    for input in recipe.inputs
        input in recipe.arrays || continue
        value = words[input]::String
        words[input] = get!(scope.arrays, value) do
            name = _jax_label!(e, value * "_array")
            println(out, indent, name, " = jnp.asarray(", value, ")")
            name
        end
    end
    parts = split(recipe.expression, '\n')
    for step in @view parts[1:end-1]
        lhs, rhs = split(step, " = "; limit=2)
        sub_rhs = replace(rhs, _JAX_TOKEN => t -> get(words, t, t))
        tmp = _jax_label!(e, lhs)
        println(out, indent, tmp, " = ", sub_rhs)
        words[lhs] = tmp
    end
    final_expr = last(parts)
    expression = replace(final_expr, _JAX_TOKEN => t -> get(words, t, t))

    # Arithmetic on RK's normalized JAX arrays already returns an array.
    # Keep scalar, tuple and explicitly typed output conversions intact.
    if length(parts) == 1 && recipe.returned == "jnp.asarray($(recipe.result))" &&
        occursin(r"^[A-Za-z_0-9 ()+*/@%\-]+$", final_expr) &&
        any(m -> m.match in recipe.arrays, eachmatch(_JAX_TOKEN, final_expr))
        return expression
    end
    recipe.returned == recipe.result && return expression
    if occursin(Regex(raw"^jnp\.asarray\(" * recipe.result * raw"(?:, dtype=jnp\.\w+)?\)$"), recipe.returned)
        return replace(recipe.returned, _JAX_TOKEN => t -> t == recipe.result ? expression : t)
    end
    replace(recipe.returned, _JAX_TOKEN => t -> t == recipe.result ? "($expression)" : t)
end

# With `data`, the ports that read run-fixed inputs, RK emits the kernel's
# module with those ports as its prepared data (`jax_source(spec; data)`): its
# `prepare_data` computes what depends on them alone, once per run, and its
# integers that set sizes, loop bounds or branches are static to `jax.jit`.
Base.@nospecializeinfer function _jax_callee!(e, @nospecialize(k::PureKernel), @nospecialize(outputs), @nospecialize(data=()))
    if !isempty(data)
        _emitter_fallback!(:jax_inline, isempty(outputs) ? :effect : first(outputs))
        source = _method_jax_source(k; float_type=e.float_type, runtime_checks=e.runtime_checks, data)
        prepared = _jax_helper!(e, outputs; prepare=true) do io, id
            _emit_pure_jax_source(io, source, id; prepare=true)
        end
        return _with_results(prepared, source)
    end
    source = _method_jax_source(k; float_type=e.float_type, runtime_checks=e.runtime_checks)
    recipe = _jax_inline(source)
    if !isnothing(recipe)
        e.enable_x64 |= occursin("jax.config.update(\"jax_enable_x64\", True)", source.text)
        return _with_results(_JAXCallee("", recipe), source)
    end
    _emitter_fallback!(:jax_inline, isempty(outputs) ? :effect : first(outputs))
    helper = _jax_helper!(e, outputs) do io, id
        _emit_pure_jax_source(io, source, id)
    end
    _with_results(helper, source)
end

# Each result of a call is held to the example of its name. A transposed vector and a vector are both stored with one axis
# in JAX, so nothing in the module would tell them apart. Where Julia infers a type, the build has compared the two
# (`_check_arms`, `_check_rows`). RK reads the text of a called function with the values that it holds, so it has a type also
# where Julia infers none, as for a function whose branches return different number types. Compiled Julia asks at each run.
function _check_jax_axes(e, x::ResolvedCall, results::Vector{Any})
    isempty(results) && return nothing
    examples, types, told = Any[get(e.prototypes, q, nothing) for q in x.outputs], results, true
    # `r, q = f(w)` has one type for its results together.
    if length(results) == 1 && length(examples) > 1
        T = only(results)
        T isa Type && T <: Union{Tuple,NamedTuple} || return nothing
        types, told = _types_of_fields(T, examples)
    elseif length(examples) == 1 && only(examples) isa Union{Tuple,NamedTuple} && all(T -> T isa Type, results) &&
            !(length(results) == 1 && only(results) <: Union{Tuple,NamedTuple})
        # `r = (w', v)` has one name for the results of its kernel together.
        types = Any[Tuple{results...}]
    end
    length(types) == length(examples) || return nothing
    for (q, example, T) in zip(x.outputs, examples, types)
        found = _other_axes(example, T, _value_said(q))
        isnothing(found) || _refuse_jax_axes(_call_said(x), found[1], found[2], told ? found[3] : :fields)
    end
end
# A copy is held to the same. The parts of a named tuple are values of their own: in `r = (; a=w', b=v)`, `w'` has the example of
# a matrix, and the copy gives it to `r.a`, whose example an earlier line can have made a vector.
function _check_jax_axes(e, x::ResolvedPublish)
    for (to, from) in zip(x.destinations, x.sources)
        held, given = get(e.prototypes, to, nothing), get(e.prototypes, from, nothing)
        (isnothing(held) || isnothing(given)) && continue
        found = _other_axes(held, typeof(given), _value_said(to))
        isnothing(found) || _refuse_jax_axes("the line that gives it a value", found...)
    end
end
# The types that `T` gives `fields`, and whether it tells them. RK's type of a choice between two records whose fields
# differ in type has the names alone. An array can then be of any kind.
Base.@nospecializeinfer function _types_of_fields(@nospecialize(T::Type), fields::Vector{Any})
    T isa DataType && !Base.isvatuple(T) && return Any[fieldtypes(T)...], true
    Any[x isa AbstractArray ? AbstractArray : x isa NamedTuple ? NamedTuple : x isa Tuple ? Tuple : Any for x in fields], false
end
# The first array of the example `x`, which stands at `place`, that has another number of axes in the type `T`: its place,
# its axes and those of the type. These are `:axes` where `T` leaves the number open, as for a choice between a vector and
# a transposed one, and `:fields` where `T` tells no types for the fields of a record.
Base.@nospecializeinfer function _other_axes(@nospecialize(x), @nospecialize(T),
        place::String)::Union{Nothing,Tuple{String,Int,Union{Int,Symbol}}}
    T isa Type || return nothing
    if x isa AbstractArray
        T <: AbstractArray && !(T <: AbstractArray{<:Any,ndims(x)}) || return nothing
        return place, ndims(x), T <: AbstractVector ? 1 : T <: AbstractMatrix ? 2 : isconcretetype(T) ? ndims(T) : :axes
    end
    x isa Union{Tuple,NamedTuple} && T <: Union{Tuple,NamedTuple} || return nothing
    fields = Any[getfield(x, i) for i in 1:nfields(x)]
    types, told = _types_of_fields(T, fields)
    length(types) == length(fields) || return nothing
    for i in eachindex(fields)
        found = _other_axes(fields[i], types[i], place * (x isa NamedTuple ? ".$(fieldname(typeof(x), i))" : "[$i]"))
        isnothing(found) || return told ? found : (found[1], found[2], :fields)
    end
    nothing
end
_axes_said(n::Int) = n == 1 ? "a vector" : n == 2 ? "a matrix" : "an array with $n axes"
function _refuse_jax_axes(said::String, place::String, held::Int, given::Union{Int,Symbol})
    gives = given === :axes ? "can give arrays with different numbers of axes" :
        given === :fields ? "can give records whose fields differ in type" :
        "gives " * _axes_said(given) * (given == 2 ? " or a transposed vector" : "")
    first_way = held == 1 ? "Write `vec(...)` around what gives a transposed vector" :
        "Give the result the axes of that example"
    more = given === :axes ? "." : given === :fields ? ", and give the numbers of both records one type." :
        ", or give `$place` an example with the axes of the result, in `hints` or on an earlier line."
    throw(ArgumentError("`$place` has the example of $(_axes_said(held)), and $said $gives. JAX keeps a transposed " *
        "vector like a vector, so the module could give another value than Julia. $first_way$more"))
end
# The right side of the author's line, with the names of the call for the ports of its kernel.
function _call_said(x::ResolvedCall)
    line = _kernel_line(x.kernel)
    isnothing(line) && return "the line that computes it"
    said = Dict{Symbol,Any}(p => n for (p, n) in zip(_taken_ports(x.kernel), x.inputs) if _plain_name(n))
    text = _said_text(_said_replaced(line, said))
    length(text) <= 100 && !occursin('\n', text) ? "`$text`" : "the line that computes it"
end

function _jax_helper!(render, e, outputs; prepare=false)
    stem = "_kernel_" * (isempty(outputs) ? "effect" : _jax_stem(_local_name(first(outputs))))
    id(name) = name[length("_kernel_")+1:end]
    name = _jax_label!(e, stem)
    while "_build"*name in e.used || "_prepare_"*id(name) in e.used
        name = _jax_label!(e, stem)
    end
    push!(e.used, "_build"*name)
    prepare && push!(e.used, "_prepare_"*id(name))
    render(e.helpers, id(name))
    _JAXCallee(name, nothing, prepare ? "_prepare_"*id(name) : "")
end
function _jax_callee!(e, k::_IndexedStorage{D}, outputs) where D
    op = k isa _ReadSlice ? "load" : k.add ? "add" : "store"
    _jax_helper!(e, ("$(op)_axis_$(D)",)) do io, id
        _emit_kernel(io, k, id)
    end
end
function _jax_callee!(e, k::BlackBoxKernel, outputs)
    stem = ReactiveKernels.Emission.python_identifier(Set{String}(), k.name)
    private_name = _jax_label!(e,"callback_" * stem)
    name = "callbacks." * private_name[length("callback_")+1:end]
    binding = target_binding(k, Val(:jax))
    fallback = _jax_label!(e,"default_" * stem)
    if isnothing(binding)
        message = "supply the JAX callback " * repr(String(k.name)) * " to module.bind(...)"
        println(e.helpers, "def $fallback(*args):\n    raise ValueError(", _jax_name(message),")")
    else
        _emit_jax_import(e.helpers, binding, fallback)
    end
    println(e.helpers, "$name = bindings.get(", _jax_name(k.name),", $fallback)\n")
    _JAXCallee(name, nothing)
end

function _jax_pack(items, indent=""; open="(", close=")", single_comma=true)
    isempty(items) && return open*close
    suffix = length(items)==1 && single_comma ? "," : ""
    text = join(items,", ")*suffix
    length(indent)+length(text) <= 88 && return open*text*close
    lines = String[]
    line = ""
    for item in items
        if !isempty(line) && length(indent)+length(line)+length(item) > 84
            push!(lines, line)
            line = ""
        end
        line *= (isempty(line) ? "" : " ")*item*","
    end
    push!(lines, line)
    open*"\n"*join([indent*"    "*s for s in lines],"\n")*"\n"*indent*close
end

function _jax_assign!(e, out, indent, env, names, rhs; destructure=false, local_input=false)
    vars = map(n -> _jax_value!(e, env, n; local_input), names)
    if isempty(vars)
        println(out, indent, rhs)
    else
        lhs = !destructure && length(vars)==1 ? only(vars) : _jax_pack(vars, indent)
        println(out, indent, lhs, " = ", rhs)
    end
end
function _jax_unpack!(e, out, indent, env, names, value)
    isempty(names) || _jax_assign!(e, out, indent, env, names, value;destructure=true, local_input=true)
    env
end
_jax_return(env, names, indent) = _jax_pack(_jax_values(env, names), indent)

function _resolved_jax!(e, out, indent, env, x::ResolvedSequence)
    for child in x.instructions
        _resolved_jax!(e, out, indent, env, child)
    end
end
_resolved_jax!(e, out, indent, env, x::ResolvedCompute) =
    _resolved_jax!(e, out, indent, env, _resolved_call(e.graph, x))
# An integer the program computes from array sizes is known while JAX traces:
# a quantity keeps one layout (`_record_layout!`), so an array's size cannot
# change. RK traces a kernel's scalar argument as data, however, and refuses
# it, for example, as an allocation size. A call that reads such an integer
# therefore gets the integer's producer composed into its own kernel
# (`_jax_fused_call`), where RK computes the size from the array's shape.
#
# A quantity is such an integer when it is not an entry input, its layout is
# an `Integer`, and every write is one pure call whose recipes read arrays only
# through `size` or `length` and otherwise combine integer literals, other
# such integers, and calls of these alone, or every write is the same integer
# literal (`count = 1`, which resolves to a `ResolvedConst`). Writes of the
# same recipes from the same arguments count as one (`_jax_same_static`), such
# as `dim = size(R, 1)` written again in each update that reads it.
#
# An integer entry input declared data (`jax_source(...; data)`) is known too:
# it is computed from such inputs then, and a call that reads it takes them
# as prepared data, which RK makes static to `jax.jit`.
function _jax_static_integers(program::ResolvedMethod, graph, prototypes,
        writes=_jax_program_writes(program, graph), data=())
    statics = Dict{Symbol, Any}()
    for name in keys(writes)
        _jax_static!(statics, writes, prototypes, program.inputs, name, data)
    end
    _JAXProducers(n => s for (n, s) in statics if s isa Tuple)
end

# Every write of each quantity in the program (`_jax_written`).
function _jax_program_writes(program::ResolvedMethod, graph)
    writes = Dict{Symbol, Vector{Any}}()
    _each_instruction(program.body) do x
        # A loop, where `foreach` would depend on its methods for a value of unknown type.
        for (name, how) in _jax_written(graph, x)
            push!(get!(Vector{Any}, writes, name), how)
        end
    end
    writes
end

# A quantity is run-fixed when it is an entry input declared data, or it is not
# an entry input, depends on such an input, and every write is the same pure
# call whose arguments are each run-fixed or an integer literal. Its producer
# is composed into each call that reads it (`_jax_fused_call`), so that RK
# reads the declared inputs it is computed from as prepared data, computes it
# in `prepare_data` where it can, and knows its integers while JAX traces.
function _jax_run_fixed(program::ResolvedMethod, writes, data)
    isempty(data) && return _JAXProducers()
    found = Dict{Symbol, Any}()
    for name in keys(writes)
        _jax_fixed!(found, writes, program.inputs, data, name)
    end
    _JAXProducers(n => s for (n, s) in found if s isa Tuple)
end

# Each quantity whose every write copies a declared input, directly or through
# another such copy (`carried = s.control`), with that input: a call reads it
# as the input's prepared data.
#
# An entry input is none of them, whatever its writes are, and no copy of one
# is. Until the copy into it runs it holds what the caller gave, and that is
# what a call reads which stands before the copy, or after a branch whose arm
# with the copy was not taken. The table holds for the whole program and
# cannot tell such a read from one after the copy, so it has no entry input.
# `_jax_fixed!` leaves the entry inputs out in the same way.
function _jax_data_aliases(writes, inputs, data)
    aliases = Dict{Symbol, Symbol}()
    isempty(data) && return aliases
    function source(name, seen)
        name in data && return name
        (name in inputs || name in seen) && return nothing
        how = _jax_one_write(get(writes, name, Any[]))
        how isa _JAXAlias ? source(how.source, push!(seen, name)) : nothing
    end
    for name in keys(writes)
        s = source(name, Set{Symbol}())
        isnothing(s) || s === name || (aliases[name] = s)
    end
    aliases
end

# `:data` for a declared input, `:literal` for an integer literal, the one
# producing call of a quantity computed from them, or `nothing`.
function _jax_fixed!(found, writes, inputs, data, name)
    haskey(found, name) && return found[name]
    name in data && return (found[name] = :data)
    found[name] = nothing # a cycle is not run-fixed
    name in inputs && return nothing
    how = _jax_one_write(get(writes, name, Any[]))
    how isa _JAXIntLiteral && return (found[name] = :literal)
    how isa _JAXAlias && return (found[name] = _jax_fixed!(found, writes, inputs, data, how.source))
    how isa _JAXWritingCall || return nothing
    _jax_has_spec(how.kernel) || return nothing
    kinds = Any[_jax_fixed!(found, writes, inputs, data, a) for a in how.inputs]
    all(!isnothing, kinds) && any(!=(:literal), kinds) || return nothing
    found[name] = (how.kernel, Tuple(how.inputs))
end

# A pure call that writes a quantity. A tuple of the two would have a type of its
# own for each kernel, and so would every closure and pair that holds it.
struct _JAXWritingCall
    kernel::Any
    inputs::Vector{Symbol}
end
# Whether two writes of a quantity are the same one.
_jax_same_write(a, b) = isequal(a, b)
_jax_same_write(a::_JAXWritingCall, b::_JAXWritingCall) = a.kernel === b.kernel && a.inputs == b.inputs
Base.@nospecializeinfer _jax_has_spec(@nospecialize(k)) =
    k isa PureKernel && getfield(k, :spec) isa ReactiveKernels.KernelSpec

# The one write of a quantity, when all its writes are the same: equal, or
# for an integer known while JAX traces also the same recipes from the same
# arguments (`_jax_same_static`).
function _jax_one_write(hows; static=false)
    isempty(hows) && return nothing
    how = first(hows)
    isnothing(how) && return nothing
    all(h -> _jax_same_write(how, h) || static && _jax_same_static(how, h), hows) ? how : nothing
end
_jax_same_static(a, b) = false
_jax_same_static(a::_JAXWritingCall, b::_JAXWritingCall) = a.inputs == b.inputs &&
    a.kernel isa PureKernel && b.kernel isa PureKernel && _jax_same_static_kernel(a.kernel, b.kernel)

# Two kernels of a static integer's writes (`_jax_static_kernel`) compute the
# same integer from the same arguments when they take and give the same ports
# and run recipes of the same source, written in the same module, in the same
# order, from the corresponding values: such a recipe combines integer
# literals, its inputs and global functions of that module alone. RK keeps
# separately written recipes apart, so this compares their sources.
Base.@nospecializeinfer function _jax_same_static_kernel(@nospecialize(a::PureKernel), @nospecialize(b::PureKernel))
    _jax_has_spec(a) && _jax_has_spec(b) || return false
    have, want = _taken_ports(a), _name_tuple(getfield(a, :want))
    have == _taken_ports(b) && getfield(a, :want) == getfield(b, :want) || return false
    isequal(getfield(a, :types), getfield(b, :types)) || return false
    porta, portb = getfield(getfield(a, :spec), :ports), getfield(getfield(b, :spec), :ports)
    pa = ReactiveKernels.plan(getfield(a, :spec); have=getfield(a, :have), want)
    pb = ReactiveKernels.plan(getfield(b, :spec); have=getfield(b, :have), want)
    length(pa.recipes) == length(pb.recipes) || return false
    ida(v) = ReactiveKernels.canon_id(pa.graph, v.id)
    idb(v) = ReactiveKernels.canon_id(pb.graph, v.id)
    same = Dict{Any, Any}()
    for p in have
        i, j = ida(porta[p]), idb(portb[p])
        get!(same, i, j) == j || return false
    end
    for (r, s) in zip(pa.recipes, pb.recipes)
        (r.effectful || s.effectful) && return false
        length(r.inputs) == length(s.inputs) && length(r.outputs) == length(s.outputs) || return false
        r.source == s.source && _recipe_module(r) === _recipe_module(s) || return false
        _recipe_parameters(r) == _recipe_parameters(s) || return false
        all(((v, w),) -> get(same, ida(v), nothing) == idb(w), zip(r.inputs, s.inputs)) || return false
        for (v, w) in zip(r.outputs, s.outputs)
            get!(same, ida(v), idb(w)) == idb(w) || return false
        end
    end
    all(p -> get(same, ida(porta[p]), nothing) == idb(portb[p]), want)
end

# What an instruction itself writes, not its regions: each quantity with its
# pure call and arguments, its integer literal, the quantity it copies, or
# `nothing` for any other write.
struct _JAXIntLiteral
    value::Int
end
struct _JAXAlias
    source::Symbol
end
function _jax_written(graph, x::_ResolvedCalling)
    call = _resolved_call(graph, x)
    how = length(call.outputs) == 1 ? _JAXWritingCall(call.kernel, _julia_names(call.inputs)) : nothing
    Pair{Symbol, Any}[o => how for o in _julia_names(call.outputs)]
end
_jax_written(graph, x::ResolvedPublish) = map((d, s) -> d => _JAXAlias(s), x.destinations, x.sources)
_jax_written(graph, x::ResolvedConst) = (x.destination => (x.value isa Int ? _JAXIntLiteral(x.value) : nothing),)
_jax_written(graph, x::ResolvedPlaceholder) = (x.destination => nothing,)
_jax_written(graph, x::Union{ResolvedRepeat, ResolvedPeelRepeat}) = isnothing(x.index) ? () : (x.index => nothing,)
_jax_written(graph, x::Union{ResolvedIf, ResolvedWhile}) = ()

function _jax_static!(statics, writes, prototypes, inputs, name, data=())
    haskey(statics, name) && return statics[name]
    statics[name] = nothing # a cycle is not static
    get(prototypes, name, nothing) isa Integer || return nothing
    name in inputs && return (name in data ? (statics[name] = :data) : nothing)
    how = _jax_one_write(get(writes, name, Any[]); static=true)
    isnothing(how) && return nothing
    how isa _JAXIntLiteral && return (statics[name] = (_jax_literal_kernel(how.value), ()))
    how isa _JAXAlias && return (statics[name] = _jax_static!(statics, writes, prototypes, inputs, how.source, data))
    _jax_has_spec(how.kernel) || return nothing
    kinds = Symbol[get(prototypes, a, nothing) isa AbstractArray ? :array :
        isnothing(_jax_static!(statics, writes, prototypes, inputs, a, data)) ? :data : :static for a in how.inputs]
    _jax_static_kernel(how.kernel, kinds) || return nothing
    statics[name] = (how.kernel, Tuple(how.inputs))
end

# The producer of an integer literal, for `_jax_fused_kernel` to compose into
# a call that reads it: a kernel without inputs that captures the literal,
# which RK translates as a Python integer while it traces. It is never run, so
# it is not prepared.
#
# `compose` merges recipes of one `@kernel` definition that read the same
# inputs, whatever they capture, so the recipe is keyed by its value: two
# literals read by one call stay two values.
function _jax_literal_kernel(literal::Int)
    rk = ReactiveKernels
    template = ReactiveKernels.@kernel begin
        value = literal
    end
    recipe = only(template.graph.recipes)
    graph = rk.Graph()
    value = rk.value!(graph, :value, Int)
    rk.add!(graph; inputs=(), outputs=(value,), op=recipe.op, source=recipe.source,
        cse_key=(:jax_integer_literal, literal))
    spec = rk.KernelSpec(graph, Dict{Symbol, rk.Value}(:value => value), Symbol[:value], Symbol[], Symbol[:value])
    PureKernel(spec, nothing, (), :value, NamedTuple())
end

Base.@nospecializeinfer function _jax_static_kernel(@nospecialize(kernel::PureKernel), kinds)
    wants = _name_tuple(getfield(kernel, :want))
    spec = getfield(kernel, :spec)
    ports = getfield(spec, :ports)
    p = ReactiveKernels.plan(spec; have=getfield(kernel, :have), want=wants)
    id(v) = ReactiveKernels.canon_id(p.graph, v.id)
    # By port, not by `p.have`, which keeps one of the ports that alias a value.
    known = Dict{Any, Symbol}()
    for (h, k) in zip(_taken_ports(kernel), kinds)
        i = id(ports[h])
        # Ports that alias one value keep a kind only if all their inputs share it.
        known[i] = get(known, i, k) === k ? k : :data
    end
    for r in p.recipes
        r.effectful && return false
        names = _recipe_parameters(r)
        env = Dict{Symbol, Symbol}(n => get(known, id(v), :data) for (n, v) in zip(names, r.inputs))
        _jax_static_expr(r.source, env, _recipe_module(r)) || return false
        foreach(v -> known[id(v)] = :static, r.outputs)
    end
    true
end

function _jax_static_callee(f, author)
    if f isa GlobalRef
        author, f = f.mod, f.name
    elseif Meta.isexpr(f, :., 2) && last(f.args) isa QuoteNode
        owner = _jax_static_callee(first(f.args), author)
        owner isa Module || return nothing
        author, f = owner, last(f.args).value
    end
    f isa Symbol || return nothing
    scope = isdefined(author, f) ? author : isdefined(Base, f) ? Base : nothing
    isnothing(scope) ? nothing : getglobal(scope, f)
end

function _jax_static_expr(x, env, author)
    x isa Integer && return true
    x isa Symbol && return get(env, x, :data) === :static
    Meta.isexpr(x, :call) || return false
    f = _jax_static_callee(first(x.args), author)
    f isa Union{Function, Type} || return false
    args = x.args[2:end]
    any(a -> Meta.isexpr(a, (:parameters, :kw, :...)), args) && return false
    if ((f === Base.size && length(args) in (1, 2)) || (f === Base.length && length(args) == 1)) &&
            first(args) isa Symbol && get(env, first(args), :data) === :array
        return all(a -> _jax_static_expr(a, env, author), args[2:end])
    end
    all(a -> _jax_static_expr(a, env, author), args)
end

# The producer of a quantity the call's kernel composes in its place: a static
# integer's or a run-fixed quantity's, or `nothing`.
_jax_producer(e, q) = haskey(e.statics, q) ? e.statics[q] : get(e.fixed, q, nothing)

# The call with its static integer and run-fixed inputs replaced by what they
# are computed from, or the call itself when it reads none, when RK refuses to
# compose its kernel with their producers, or when one of those values is not
# in scope here.
function _jax_fused_call(e, env, x::ResolvedCall)
    x.kernel isa PureKernel && any(n -> !isnothing(_jax_producer(e, n)), x.inputs) || return x
    cache = get!(() -> Dict{Any, Any}(), e.fused, x.kernel)
    fused = get!(() -> _jax_fused_kernel(e, x), cache, (x.inputs, x.outputs))
    isnothing(fused) && return x
    kernel, inputs = fused
    all(n -> haskey(env.values, n), inputs) || return x
    ResolvedCall(x.outputs, kernel, inputs)
end

# Each kernel's ports are renamed to the quantities they carry in this call, so
# `compose` joins a static input to its producer's result. Other ports, and the
# call's own results, get names private to this composition.
#
# `compose` joins only ports of one type. A quantity's port has its producer's
# result type, or for an input of the call, the type of the first port that
# reads it. A port of another type, such as the `n_transitions::Int64` of a
# bound kernel reading an untyped `size(x, 1)`, reads the quantity through an
# identity recipe of its own type (`_jax_port_bridge`). So does a second port
# of one kernel that reads the same quantity, as in `zeros(d, d)`: two ports
# of a kernel cannot be renamed to one name.
function _jax_fused_kernel(e, x::ResolvedCall; producer=q -> _jax_producer(e, q))
    specs = ReactiveKernels.KernelSpec[]
    leaves = Symbol[]
    types = Dict{Symbol, Any}()
    typed = true
    added = Set{Symbol}()
    shared = Dict{Symbol, Any}()
    port(q) = Symbol(e.names[q])
    port_type(kernel, p) = _port_type(kernel.spec.ports[p])
    function produced_type(q)
        k = first(producer(q))
        port_type(k, k.want isa Symbol ? k.want : only(k.want))
    end
    function reader!(k, kernel, p, q, again)
        T = port_type(kernel, p)
        S = get!(() -> isnothing(producer(q)) ? T : produced_type(q), shared, port(q))
        S == T && !again && return port(q)
        name = Symbol("_fused", k, "_", p)
        push!(specs, ReactiveKernels.rename(_jax_port_bridge(S, T), :raw => port(q), :value => name))
        name
    end
    function include!(kernel, inputs, results)
        kernel.spec isa ReactiveKernels.KernelSpec && length(kernel.have) == length(inputs) || return false
        k = length(specs) + 1
        wants = _name_tuple(kernel.want)
        length(wants) == length(results) || return false
        names = Dict{Symbol, Symbol}()
        foreach((p, q) -> names[p] = reader!(k, kernel, p, q, port(q) in values(names)), kernel.have, inputs)
        foreach((p, r) -> names[p] = r, wants, results)
        foreach(p -> haskey(names, p) || (names[p] = Symbol("_fused", k, "_", p)), kernel.spec.port_order)
        push!(specs, ReactiveKernels.rename(kernel.spec, (p => n for (p, n) in names if p !== n)...))
        ports = _port_types(kernel.types)
        for (p, q) in zip(kernel.have, inputs)
            if !isnothing(producer(q))
                q in added && continue
                push!(added, q)
                source, args = producer(q)
                include!(source, args, (port(q),)) || return false
            elseif !(q in leaves)
                push!(leaves, q)
                ports isa NamedTuple && haskey(ports, p) ? (types[port(q)] = ports[p]) : (typed = false)
            end
        end
        true
    end
    results = ntuple(j -> Symbol("_fused_result_", j), length(_name_tuple(x.kernel.want)))
    spec = try
        include!(x.kernel, x.inputs, results) || return nothing
        ReactiveKernels.compose(specs...)
    catch err
        err isa ArgumentError || rethrow()
        return nothing
    end
    have = Tuple(port(q) for q in leaves)
    want = x.kernel.want isa Symbol ? only(results) : results
    kernel_types = typed ? NamedTuple{have}(Tuple(types[h] for h in have)) : nothing
    PureKernel(spec, nothing, have, want, kernel_types), Tuple(leaves)
end

# A kernel whose one recipe passes its input `raw` of type `S` on as `value`
# of type `T`. JAX translates `identity` as its argument, which keeps a size
# known while JAX traces.
function _jax_port_bridge(S, T)
    rk = ReactiveKernels
    graph = rk.Graph()
    raw, value = rk.value!(graph, :raw, S), rk.value!(graph, :value, T)
    rk.add!(graph; inputs=(raw,), outputs=(value,), op=identity)
    rk.KernelSpec(graph, Dict{Symbol, rk.Value}(:raw => raw, :value => value), Symbol[:raw, :value], Symbol[:raw], Symbol[:value])
end

# The ports of a call's kernel that read entry inputs declared data, each with
# the input it reads. RK emits a pure kernel with them as its prepared data;
# a factorization (`_pure_jax_source`) reads them as arguments.
function _jax_data_ports(e, x::ResolvedCall)
    isempty(e.data) && return Pair{Symbol, Symbol}[]
    k = x.kernel
    _jax_has_spec(k) &&
        isnothing(_factor_operation(k, _port_types(getfield(k, :types)))) || return Pair{Symbol, Symbol}[]
    Pair{Symbol, Symbol}[p => get(e.aliases, q, q) for (p, q) in zip(_taken_ports(k), _julia_names(x.inputs))
        if get(e.aliases, q, q) in e.data]
end

# The name `transition` takes a call's prepared data by: one per kernel and
# the inputs its data ports read, which the module's `prepare_data` computes.
function _jax_site!(e, k::PureKernel, f::_JAXCallee, ports)
    get!(e.sites, (f.prepare, ports)) do
        key = _jax_label!(e, "_prepared" * f.name[length("_kernel")+1:end])
        types = _port_types(k.types)
        kinds = String[]
        for (p, _) in ports
            T = types isa NamedTuple && haskey(types, p) ? types[p] : _port_type(k.spec.ports[p])
            # A floating-point scalar is not cast in double precision.
            kind = T <: Union{Float64, ComplexF64} && e.float_type === Float64 ? _ANY_DATA : _data_kind(T, e.float_type)
            push!(kinds, kind::String)
        end
        push!(e.prepared, _JAXPrepared(key, f.prepare, Pair{String,Symbol}[String(p) => q for (p, q) in ports], kinds))
        key
    end
end

# RK refuses a size, loop bound or branch whose value it traces. One that an
# entry input fixed for a run sets is known while JAX traces once that input is
# declared data (`jax_source(...; data)`), so the refusal names the entry
# inputs the call reads that are not. An input that the method assigns cannot
# be declared (`_refuse_assigned_data`), so the refusal does not name it.
function _jax_emission_error(e, x::ResolvedCall, err)
    call = "(" * join(x.outputs, ", ") * ") from (" * join(x.inputs, ", ") * ")"
    inputs = isnothing(e.program) ? () : e.program.inputs
    sources, written = _jax_sources(e, x.inputs)
    undeclared = [q for q in inputs if q in sources && !(q in e.data) && !(q in written)]
    hint = isempty(undeclared) ? "" :
        " It is computed from the entry inputs " * join(("`" * String(q) * "`" for q in undeclared), ", ") *
        ". Those of them that are the same for every call of a run can be declared data, for example " *
        "`jax_source(...; data = " * repr(Tuple(undeclared)) * ")`, " *
        "which makes the sizes, loop bounds and branches they set known while JAX traces."
    declared = isempty(e.data) ? "" : " The entry inputs declared data are " *
        join(("`" * String(q) * "`" for q in e.data), ", ") * "."
    ReactiveKernels.JAXEmissionError(err.message * "\n  in the transition's call that computes " * call * "." * hint *
        declared)
end

# The quantities that `names` are computed from, themselves included: what
# each write reads, followed back through the program to the entry inputs,
# but not past an integer known while JAX traces (`_jax_static_integers`).
# The second result is every quantity that the program writes.
function _jax_sources(e, names)
    isnothing(e.program) && return Set{Symbol}(names), Set{Symbol}()
    reads = Dict{Symbol, Set{Symbol}}()
    record!(output, inputs) = union!(get!(Set{Symbol}, reads, output), inputs)
    _each_instruction(e.program.body) do x
        if x isa _ResolvedCalling
            call = _resolved_call(e.graph, x)
            foreach(o -> record!(o, call.inputs), call.outputs)
        elseif x isa ResolvedPublish
            foreach((d, s) -> record!(d, (s,)), x.destinations, x.sources)
        end
    end
    seen = Set{Symbol}()
    pending = collect(Symbol, names)
    while !isempty(pending)
        q = pop!(pending)
        q in seen && continue
        push!(seen, q)
        haskey(e.statics, q) || append!(pending, get(reads, q, ()))
    end
    seen, Set{Symbol}(keys(reads))
end

# A mixed record is not run-fixed. Retain the pure call that built it and
# the values that call read, rather than treating the entire record as data.
# Its arguments are snapshots: a later assignment must not make a consumer
# reconstruct an earlier record from newer state. Snapshot locals are never
# reassigned, including when a nested loop unpacks its carry.
function _jax_snapshot!(e, env, q)
    q in e.data && return q
    haskey(e.aliases, q) && return e.aliases[q]
    !isnothing(_jax_producer(e, q)) && return q
    get!(env.snapshots, q) do
        key = gensym(:jax_value)
        e.names[key] = env.values[q]
        env.values[key] = env.values[q]
        push!(env.protected, env.values[q])
        key
    end
end

_jax_has_data(e, q) = q in e.data || haskey(e.fixed, q) || haskey(e.mixed, q)
# Whether the printer keeps what built a value, for a call that needs to know more of it than its numbers.
_jax_remembers(e) = !isempty(e.data) || e.records
_jax_builds_record(e, q) = e.records && get(e.prototypes, q, nothing) isa Union{Tuple, NamedTuple}

function _jax_remember_call!(e, env, x, inputs)
    isempty(inputs) && return
    length(x.outputs) == 1 && x.kernel isa PureKernel &&
        x.kernel.spec isa ReactiveKernels.KernelSpec || return
    # A tuple that bundles several kernel outputs has no single result port
    # for composition; ordinary tuple-valued ports still have one `want`.
    (x.kernel.want isa Symbol || length(x.kernel.want) == 1) || return
    any(q -> _jax_has_data(e, q), inputs) || _jax_builds_record(e, only(x.outputs)) || return
    p = ReactiveKernels.plan(x.kernel.spec; have=x.kernel.have, want=x.kernel.want)
    any(r -> r.effectful, p.recipes) && return
    q = only(x.outputs)
    # Globally fixed quantities already have their original producer.
    !isnothing(_jax_producer(e, q)) && return
    snapshot = _jax_snapshot!(e, env, q)
    e.mixed[snapshot] = (x.kernel, inputs)
end

function _jax_call_target!(e, x)
    ports = _jax_data_ports(e, x)
    data = Tuple(first.(ports))
    f = get!(e.callees, isempty(data) ? x.kernel : (x.kernel, data)) do
        isempty(data) ? _jax_callee!(e, x.kernel, x.outputs) :
            _jax_callee!(e, x.kernel, x.outputs, data)
    end
    _check_jax_axes(e, x, f.results)
    f, ports
end

# RK returns a NamedTuple as a dictionary, but its positional record inputs
# are tuples in field order. Bridge that interface for a materialized record;
# RK still owns all array/dtype conversion and static-data preparation.
function _jax_record_layout(T)
    T isa Type && T <: Union{Tuple, NamedTuple} && isconcretetype(T) || return "None"
    fields = ["(" * (T <: NamedTuple ? _jax_name(fieldname(T, i)) : string(i - 1)) *
        ", " * _jax_record_layout(fieldtype(T, i)) * ")" for i in 1:fieldcount(T)]
    _jax_pack(fields)
end

function _jax_call_values(env, x; data=())
    x.kernel isa PureKernel || return _jax_values(env, x.inputs)
    # The types of the ports are the kernel's own: read as fields, so that no closure holds them.
    types = _port_types(getfield(x.kernel, :types))
    values = String[]
    for (p, q) in zip(_taken_ports(x.kernel), _julia_names(x.inputs))
        p in data && continue
        value = _jax_read(env, q)
        layout = types isa NamedTuple && isdefined(types, p) ? _jax_record_layout(getfield(types, p)) : "None"
        push!(values, layout == "None" ? value : "_record_input(" * value * ", " * layout * ")")
    end
    values
end

# Only a call that needs more static information expands mixed producers.
# Expand one layer at a time: composing a record constructor usually exposes
# its data port immediately. Its numerical inputs can then stay materialized,
# instead of recomputing the possibly expensive work that produced them.
# When every layer fails too, the most expanded attempt's refusal is raised:
# it had the most static information, so what stopped the call alone may
# already be cured there.
function _jax_mixed_call!(e, env, x, inputs, original_error)
    x.kernel isa PureKernel || throw(original_error)
    frontier = collect(inputs)
    included = Set{Symbol}()
    latest = original_error
    while true
        next = Symbol[]
        for q in frontier
            q in included && continue
            haskey(e.mixed, q) || continue
            push!(included, q)
            append!(next, last(e.mixed[q]))
        end
        isempty(next) && throw(_jax_mixed_error(x, inputs, included, original_error, latest))
        producer(q) = q in included ? e.mixed[q] : _jax_producer(e, q)
        fused = _jax_fused_kernel(e, ResolvedCall(x.outputs, x.kernel, inputs); producer)
        if !isnothing(fused)
            kernel, leaves = fused
            if all(q -> haskey(env.values, q), leaves)
                call = ResolvedCall(x.outputs, kernel, leaves)
                try
                    return call, _jax_call_target!(e, call)...
                catch err
                    err isa ReactiveKernels.JAXEmissionError || rethrow()
                    latest = err
                end
            end
        end
        frontier = next
    end
end

# The refusal of the most expanded attempt, followed by the refusal of the
# call alone and the inputs whose producing calls were composed in, so that
# both causes stay visible. Those inputs are records or arrays alike.
function _jax_mixed_error(x, inputs, included, original, latest)
    (latest === original || latest.message == original.message) && return original
    composed = unique(String(q) for (q, s) in zip(x.inputs, inputs) if s in included)
    named = isempty(composed) ? "its inputs" : (length(composed) == 1 ? "its input " : "its inputs ") *
        join(("`" * r * "`" for r in composed), ", ")
    ReactiveKernels.JAXEmissionError(latest.message *
        "\n  This is where the call stops once the calls that produce " * named *
        " are composed into it, which is tried when the call alone fails. " *
        "The call alone fails with: " * original.message)
end

function _resolved_jax!(e, out, indent, env, original::ResolvedCall)
    snapshots = _jax_remembers(e) ? Tuple(_jax_snapshot!(e, env, q) for q in original.inputs) : ()
    x = _jax_fused_call(e, env, original)
    f, ports = try
        _jax_call_target!(e, x)
    catch err
        err isa ReactiveKernels.JAXEmissionError || rethrow()
        try
            x, target, fixed = _jax_mixed_call!(e, env, original, snapshots, err)
            target, fixed
        catch failure
            failure isa ReactiveKernels.JAXEmissionError || rethrow()
            throw(_jax_emission_error(e, original, failure))
        end
    end
    data = Tuple(first.(ports))
    args = _jax_call_values(env, x; data)
    rhs = if !isempty(f.prepare)
        f.name * _jax_pack([args..., "**" * _jax_site!(e, x.kernel, f, ports)], indent; single_comma=false)
    elseif isnothing(f.inline)
        f.name*_jax_pack(args, indent;single_comma=false)
    else
        _jax_inline_call(e, out, indent, env, f.inline, args)
    end
    if length(x.outputs) > 1
        # One result that the names take by its places. RK returns a named tuple as a dictionary, in the order of its fields.
        if x.kernel isa PureKernel && _procedure_results(x.kernel) == 1
            whole = _jax_label!(e, "result")
            println(out, indent, whole, " = ", rhs)
            rhs = "tuple($whole.values()) if isinstance($whole, dict) else $whole"
        end
        rhs = "_outputs($rhs, $(length(x.outputs)))"
    end
    rhs = _jax_held_result(e, x, rhs)
    _jax_assign!(e, out, indent, env, x.outputs, rhs)
    if !isnothing(f.inline) && length(x.outputs) == 1 && startswith(f.inline.returned,"jnp.asarray(")
        result = env.values[only(x.outputs)]
        env.arrays[result] = result
    end
    _jax_remember_call!(e, env, original, snapshots)
end
function _resolved_jax!(e, out, indent, env, x::ResolvedPublish)
    _check_jax_axes(e, x)
    sources = _jax_values(env.values, x.sources)
    snapshots = _jax_remembers(e) ? Tuple(_jax_snapshot!(e, env, q) for q in x.sources) : ()
    changed = findall(i -> get(env.values, x.destinations[i], nothing) != sources[i], eachindex(sources))
    isempty(changed) && return
    foreach(i -> _jax_read(env, x.sources[i]), changed)
    names = Tuple(x.destinations[i] for i in changed)
    values = Tuple(sources[i] for i in changed)
    rhs = length(values)==1 ? only(values) : _jax_pack(values, indent)
    array_sources = map(v -> get(env.arrays, v, nothing) == v, values)
    _jax_assign!(e, out, indent, env, names, rhs)
    for i in changed
        isempty(snapshots) || (env.snapshots[x.destinations[i]] = snapshots[i])
    end
    for (name, isarray) in zip(names, array_sources)
        result = env.values[name]
        isarray && (env.arrays[result] = result)
    end
end
function _resolved_jax!(e, out, indent, env, x::ResolvedConst)
    old = _jax_read(env, x.destination, "None")
    _jax_assign!(e, out, indent, env, (x.destination,),"_scalar_like($(_python_literal(x.value)), $old)")
end

_jax_extent(x, read) = _entry_python(x, read)
_jax_extent(x::_EntryPath, read) = "_static_size($(_entry_python(x,read)), $(_jax_name(_entry_text(x))))"
function _jax_extent(x::_AxisCalculation, read)
    a, b = _jax_extent(x.left, read), _jax_extent(x.right, read)
    x.op === :broadcast && return "jnp.broadcast_shapes(($a,), ($b,))[0]"
    x.op in (:min, :max) && return "$(x.op)($a, $b)"
    op = x.op === :^ ? "**" : string(x.op)
    "($a $op $b)"
end

function _jax_placeholder(e, value, layout, read, path, fixed)
    part(i) = isnothing(layout) ? nothing : getfield(layout,i)
    if value isa NamedTuple
        return "{" * join((_jax_name(n) * ": " * _jax_placeholder(e, v, part(n), read, "$path.$n", fixed)
            for (n, v) in pairs(value)), ", ") * "}"
    elseif value isa Tuple
        return _jax_pack(map(i -> _jax_placeholder(e, value[i], part(i), read, "$path[$i]", fixed), eachindex(value)))
    elseif value isa LinearAlgebra.Cholesky
        return _jax_placeholder(e, value.factors, isnothing(layout) ? nothing : layout.factors, read, path, fixed)
    elseif isnothing(value)
        return "None"
    end
    dtype = _jax_dtype(e, value isa AbstractArray ? eltype(value) : typeof(value))
    shape = "()"
    if value isa AbstractArray
        sizes = map(1:ndims(value)) do i
            axis = layout isa _AxesLayout ? layout.axes[i] : nothing
            isnothing(axis) || return _jax_extent(axis, read)
            push!(fixed, "size($path, $i) = $(size(value,i))")
            string(size(value,i))
        end
        shape = _jax_pack(sizes)
    end
    "jnp.zeros($shape, dtype=$dtype)"
end
# The dtype of a module for numbers of the type `T` that it makes. One of 64 bits needs JAX's 64-bit mode.
function _jax_dtype(e, @nospecialize(T))
    name = _jax_dtype_name(e, T)
    endswith(name, "64") && (e.enable_x64 = true)
    name
end
# The same for a dtype that the module only names, as what a function of Python is held to.
function _jax_dtype_name(e, @nospecialize(T))
    T <: AbstractFloat && (T = e.float_type)
    if T === Bool
        "jnp.bool_"
    elseif T === Int64 && e.float_type === Float32
        # As in RK's Float32 modules, JAX's x64 setting decides an Int's width.
        "int"
    elseif T <: Union{Signed,Unsigned,AbstractFloat} && isbitstype(T)
        "jnp." * lowercase(string(T))
    else
        throw(ArgumentError("unsupported JAX cache placeholder type $T"))
    end
end

function _resolved_jax!(e, out, indent, env, x::ResolvedPlaceholder)
    if !isnothing(x.like)
        like = _jax_read(env, x.like)
        record = get(e.graph.declared, x.destination, nothing) isa Union{Tuple,NamedTuple}
        return _jax_assign!(e, out, indent, env, (x.destination,), record ?
            "jax.tree_util.tree_map(jnp.zeros_like, $like)" : "jnp.zeros_like($like)")
    end
    haskey(e.prototypes, x.destination) || throw(ArgumentError(
        "JAX runtime cache storage for $(x.destination) needs prototypes=(name=example, ...); no recipe is evaluated to infer it"))
    value = e.prototypes[x.destination]
    fixed = String[]
    zeros = _jax_placeholder(e, value, x.layout, n -> _jax_read(env, n), string(x.destination), fixed)
    isempty(fixed) || @warn "JAX reserve for $(x.destination) fixes unresolved axes to the example: $(join(fixed, ", "))."
    _jax_assign!(e, out, indent, env, (x.destination,), zeros)
end
function _jax_arm!(body, e, out, indent, env, merged, label)
    f = _jax_label!(e, label)
    branch = copy(env)
    println(out, indent,"def $f():")
    inner=indent*"    "
    body(inner, branch)
    println(out, inner,"return ", _jax_return(branch, merged, inner))
    f
end
# `x` is the branch that is printed. Under `jax.vmap` with a condition that
# differs between chains, `jax.lax.cond` copies all that an arm reads once per
# chain. The caller's target closes over its data, which chains share, so a
# branch that calls it is `rkm_checks.guarded`, which copies no shared value.
# A module of `runtime_checks=:raise` does not import that helper.
function _jax_cond!(e, out, indent, env, x, condition, yes, no, merged)
    branch = _jax_checkify(e.runtime_checks) && _jax_calls_target(e, x) ? "rkm_checks.guarded" : "jax.lax.cond"
    _jax_assign!(e, out, indent, env, merged,"$branch($condition, $yes, $no)";destructure=true)
end
# Whether `x` calls the kernel that gives a chain its log density and gradient, at any depth.
function _jax_calls_target(e, x)
    target = _quorum_target(e.graph)
    isnothing(target) && return false
    found = false
    _each_instruction(x) do i
        i isa _ResolvedCalling && (found |= _resolved_call(e.graph, i).kernel === target)
    end
    found
end

# Let RK decide whether two producers compute the same function of their
# arguments: rename corresponding inputs alike, compose, and ask whether RK
# shares the results. Its CSE also distinguishes captured constants. Comparing
# the Julia source text here would duplicate that analysis and miss captures.
function _jax_same_producer(e, a, b)
    a === b && return true
    length(a.have) == length(b.have) || return false
    ta, tb = _port_types(a.types), _port_types(b.types)
    ta isa NamedTuple && tb isa NamedTuple || return false
    Tuple(ta[p] for p in a.have) == Tuple(tb[p] for p in b.have) || return false
    cache = get!(() -> Dict{Any, Any}(), e.fused, a)
    get!(cache, (:same_producer, b)) do
        specs = Any[]
        for (i, k) in enumerate((a, b))
            want = k.want isa Symbol ? k.want : only(k.want)
            names = Dict(p => Symbol("_join_input_", j) for (j, p) in enumerate(k.have))
            names[want] = Symbol("_join_output_", i)
            for p in k.spec.port_order
                get!(names, p, Symbol("_join_private_", i, "_", p))
            end
            push!(specs, ReactiveKernels.rename(k.spec, (p => n for (p, n) in names if p !== n)...))
        end
        try
            joined = ReactiveKernels.compose(specs...)
            ReactiveKernels.canon_id(joined.graph, joined.ports[:_join_output_1].id) ==
                ReactiveKernels.canon_id(joined.graph, joined.ports[:_join_output_2].id)
        catch err
            err isa ArgumentError || rethrow()
            false
        end
    end
end

function _jax_join_key!(e)
    key = gensym(:jax_join)
    e.names[key] = _jax_label!(e, "joined_value")
    key
end

# Equivalent producers on the two arms can be reconstructed after the join
# from their selected arguments. Shared data stays outside the conditional;
# differing arguments are extra results of it, preserving the selected values
# even when the arm assigns them again after constructing its record.
function _jax_join_value!(e, env, yes, no, a, b, extras, cache)
    get!(cache, (a, b)) do
        a == b && (haskey(env.values, a) || !isnothing(_jax_producer(e, a))) && return a
        pa, pb = get(e.mixed, a, nothing), get(e.mixed, b, nothing)
        if !isnothing(pa) && !isnothing(pb) && _jax_same_producer(e, first(pa), first(pb))
            args = map(last(pa), last(pb)) do x, y
                _jax_join_value!(e, env, yes, no, x, y, extras, cache)
            end
            if all(!isnothing, args)
                key = _jax_join_key!(e)
                e.mixed[key] = (first(pa), Tuple(args))
                return key
            end
        end
        haskey(yes.values, a) && haskey(no.values, b) || return nothing
        key = _jax_join_key!(e)
        push!(extras, (key, a, b))
        key
    end
end

function _resolved_jax!(e, out, indent, env, x::ResolvedIf)
    arms = map(((x.yes,"when_"), (x.no,"unless_"))) do (arm, label)
        name = _jax_label!(e, label * e.names[x.condition])
        branch, code = copy(env), IOBuffer()
        _resolved_jax!(e, code, indent * "    ", branch, arm)
        (; name, branch, code=take!(code))
    end
    yes, no = getproperty.(arms, :branch)
    extras = Tuple{Symbol, Symbol, Symbol}[]
    joined = Dict{Symbol, Symbol}()
    cache = Dict{Tuple{Symbol, Symbol}, Union{Nothing, Symbol}}()
    for q in x.merged
        a, b = get(yes.snapshots, q, nothing), get(no.snapshots, q, nothing)
        (isnothing(a) || isnothing(b)) && continue
        pa, pb = get(e.mixed, a, nothing), get(e.mixed, b, nothing)
        (isnothing(pa) || isnothing(pb)) && continue
        _jax_same_producer(e, first(pa), first(pb)) || continue
        key = _jax_join_value!(e, env, yes, no, a, b, extras, cache)
        isnothing(key) || !haskey(e.mixed, key) || (joined[q] = key)
    end
    for (i, arm) in enumerate(arms)
        println(out, indent, "def ", arm.name, "():")
        write(out, arm.code)
        results = (x.merged..., (extra[i + 1] for extra in extras)...)
        println(out, indent, "    return ", _jax_return(arm.branch, results, indent * "    "))
    end
    merged = (x.merged..., (first(extra) for extra in extras)...)
    _jax_cond!(e, out, indent, env, x, "_boolean($(_jax_read(env, x.condition)))", arms[1].name, arms[2].name, merged)
    for (q, key) in joined
        e.mixed[_jax_snapshot!(e, env, q)] = e.mixed[key]
    end
end
function _jax_count!(e, out, indent, env, name)
    count = _jax_label!(e,"count_"*e.names[name])
    # JAX counts in the type of the count, and the index is an `Int`: 64 bits, or
    # 32 where JAX's 64-bit types are off. So a count of another type is made one.
    other = haskey(e.prototypes, name) && !(e.prototypes[name] isa Int)
    println(out, indent,"$count = _repeat_count($(_jax_read(env, name)))", other ? ".astype(int)" : "")
    count
end
function _jax_set_index!(e, out, indent, env, name, value)
    isnothing(name) && return
    old = _jax_read(env, name, "None")
    _jax_assign!(e, out, indent, env, (name,),"_scalar_like($value, $old)")
end
function _jax_repeat!(e, out, indent, env, x, lower, count)
    f = _jax_label!(e,"repeat_"*e.names[x.count])
    index = _jax_label!(e,"iteration")
    carry = _jax_label!(e,"carry")
    entry = _jax_return(env, x.carried, indent)
    println(out, indent,"def $f($index, $carry):")
    inner = indent*"    "
    loop = _jax_unpack!(e, out, inner, copy(env), x.carried, carry)
    _jax_set_index!(e, out, inner, loop, x.index,"$index + 1")
    _resolved_jax!(e, out, inner, loop, x.body)
    println(out, inner,"return ", _jax_return(loop, x.carried, inner))
    _jax_assign!(e, out, indent, env, x.carried,"jax.lax.fori_loop($lower, $count, $f, $entry)";destructure=true)
end
function _resolved_jax!(e, out, indent, env, x::ResolvedRepeat)
    count = _jax_count!(e, out, indent, env, x.count)
    _jax_repeat!(e, out, indent, env, x,"jnp.zeros_like($count)", count)
end
# A first round that is the code of the later ones is a round of the loop, if
# everything the loop carries has a value before it. A loop of JAX takes the
# value of every name it carries, also of one that each round writes before it
# reads. Without such a value the first round stands ahead of the loop and
# makes it.
function _resolved_jax!(e, out, indent, env, x::ResolvedPeelRepeat)
    count = _jax_count!(e, out, indent, env, x.count)
    one = "jnp.ones_like($count)"
    apart = !(_rounds_alike(x) && all(n -> haskey(env.values, n), x.carried))
    positive = _jax_arm!(e, out, indent, env, x.merged,"with_"*e.names[x.count]) do inner, branch
        if apart
            _jax_set_index!(e, out, inner, branch, x.index, one)
            _resolved_jax!(e, out, inner, branch, x.first)
        end
        _jax_repeat!(e, out, inner, branch, x, apart ? one : "jnp.zeros_like($count)", count)
        _resolved_jax!(e, out, inner, branch, x.finish)
    end
    empty = _jax_arm!(e, out, indent, env, x.merged,"without_"*e.names[x.count]) do inner, branch
        _resolved_jax!(e, out, inner, branch, x.empty)
    end
    _jax_cond!(e, out, indent, env, x,"$count > 0", positive, empty, x.merged)
end
function _resolved_jax!(e, out, indent, env, x::ResolvedWhile)
    slots = Tuple(unique((x.condition, x.carried...)))
    entry = filter(n -> haskey(env.values, n), slots)
    label = e.names[x.condition]
    test = _jax_label!(e,"test_"*label)
    carry = _jax_label!(e,"carry")
    inner=indent*"    "
    println(out, indent,"def $test($carry):")
    local_env = _jax_unpack!(e, out, inner, copy(env), entry, carry)
    _resolved_jax!(e, out, inner, local_env, x.test)
    println(out, inner,"return ", _jax_return(local_env, slots, inner))

    step = _jax_label!(e,"advance_"*label)
    carry = _jax_label!(e,"carry")
    println(out, indent,"def $step($carry):")
    local_env = _jax_unpack!(e, out, inner, copy(env), slots, carry)
    _resolved_jax!(e, out, inner, local_env, x.body)
    println(out, inner,"return $test(", _jax_return(local_env, entry, inner),")")
    initial = _jax_return(env, entry, indent)
    rhs = "jax.lax.while_loop(lambda state: _boolean(state[0]), $step, $test($initial))"
    _jax_assign!(e, out, indent, env, slots, rhs;destructure=true)
end

"""
    jax_source(program::ResolvedMethod; float_type=Float64, prototypes=(;), data=(), runtime_checks=:raise)

Load the printer first (`using ReactiveKernelsJAX`).

Emit an executable Python module whose transition inputs and returned tuple
follow the ordered public names in `INPUTS` and `OUTPUTS`. Local assignments
retain the original quantity names, with distinct locals for overlapping scopes. Bind
external targets with `bind(**bindings)`, which raises a `TypeError` for a name
that no call of the module asks for. The module says the names that `bind`
takes in `BINDINGS`, a sorted tuple of strings, which is empty where the
program calls nothing from outside. Transitions support `jax.jit` and
`jax.vmap`; each branch and loop carry must preserve its pytree and dtypes.
Runtime-cache programs may carry unavailable values. Supply their shape/type
examples in `prototypes`; export reserves zero-valued storage without calling
any recipe or marking that cache current. Authored `SamplerTransition` export
supplies its inferred layouts and caller hints automatically. A reserve with
unresolved axes gives a warning naming each such axis and fixes just those
sizes in the module. Other fields of the same record retain their own sizes.
When an integer input determines a reserve size, the module lists its name
in `STATIC_INPUTS`. A record containing such an integer can still have array
fields. `STATIC_FIELDS` lists just the integer paths (such as `info.count`).
Pass each of those integers as a static argument to a wrapper that builds
the record inside the trace. Array axes alone need no static argument.
JAX leaves low-rank NUTS directions unchecked, so with `D = I` a single
column `U = [1,1]` and `S = [1/4]` can keep `q₁ + q₂` fixed forever.

A function that a kernel calls may read a global only if that is `const`. The
module holds the value of such a global. Export stops for another one and names
it: declare it `const`, or make it an input of the method.

A number that a bound function returns has the type of its prototype, where
`prototypes` has one. The module raises a `TypeError` for another type while JAX
traces it, with the names of the function and the value and both types. A plain
Python number and a weakly typed value of the same kind count as that type.

`data` names entry inputs that stay the same for every call of a run, such as
sizes, settings and the model's data. The module's `prepare_data(*DATA)` takes
them, in the order of `DATA`, and computes once what depends on them alone;
`transition(*inputs, **prepared)` takes the other inputs, `INPUTS`, and the
dictionary it returns: the data the transition still reads and each call's
prepared data. Data used only by preparation, such as string level names, is
not a transition argument. While JAX traces, the integers computed from them that
set a size, a loop bound or a branch are known: they are static to `jax.jit`,
and new values trace again. Their arrays and records keep their values on the
device. A pure record constructor may combine them with per-call state: a
consumer needing their fixed sizes composes that constructor through RK.
Nested records, local copies and equivalent constructors on both arms of an
`if` retain the data, with state arguments captured at construction. A copy
of a declared input into another entry input does not: that input is read as
the method reads it, with the caller's value until the copy has run, and a
size that it sets is not known while JAX traces. Sizes
depending on changing state remain dynamic and are refused. The method may
not assign a declared input: a method with an instruction that writes one is
refused, as `prepare_julia(...; data)` refuses it.

`prepare_data` casts the data to the types that the method reads, and refuses
by the entry's name a value that would become another number: 1.5 where that type
is `Int64`, 1e300 in a module of `float_type=Float32`, and, without JAX's 64-bit
mode, an integer of more than 32 bits or a number like 1e300 that the transition
is handed. Whole floating-point numbers for integers, integers for floating-point
numbers and numbers of another width are taken. A number that is too small for
the type becomes zero.

`runtime_checks` says how a failed runtime check of a kernel is reported.
With the default `:raise` it raises through a host callback, as a
ReactiveKernels module does by default, and `jax.jit(module.transition)`
compiles the transition. Under your own `jax.vmap`, JAX runs both arms of a
`jax.lax.cond` and the finished lanes of a `jax.lax.while_loop` for every
lane, and such a callback then raises for a lane that never took the branch.
With `:checkify` a failed check is a `jax.experimental.checkify` check
instead: ReactiveKernels emits the kernels so, every function the module
exports collects its checks, and the module says so in `RUNTIME_CHECKS`. Map
such a module over chains with `rkm_checks.lanes` and compile with
`rkm_checks.compiled` (`python/rkm_checks.py`, which the module imports):
plain `jax.jit` refuses it. A failed check then raises checkify's
`JaxRuntimeError`, a `ValueError`, also where a direct call of a `:raise`
module raises `IndexError`.

With `:debug_check` a check is a `checkify.debug_check`, for a compiled loop
that must not wait for the host: on a graphics card each call of the host does.
`jax.jit` and `jax.vmap` compile the module's functions as if there were no
check, and **a failed check then goes unnoticed**: an index outside an array
reads another entry, and a NUTS transition under number 0 repeats the draws of
the step-size search. The checks count where the caller collects them, inside
the map: `jax.vmap(checkify.checkify(module.transition))` returns each lane's
error beside its result. The module imports nothing of this package, says its
mode in `RUNTIME_CHECKS`, and gives the same numbers as the other two. The fit
drivers in `python/` refuse it. The checks that a quorum's own operations make
once per call stay as they are.

An array whose length is an input, as those of NUTS with `max_depth` levels, has
to have room for the number of each call. A number that is known while JAX traces
is refused with a `ValueError`. A traced one is a `checkify` check also with
`:raise`, so plain `jax.jit` does not report it, and JAX then uses the last entry
in place of a missing one: pass such a number as a static argument, or make the
arrays from it.
"""
function jax_source(program::ResolvedMethod; float_type=Float64, prototypes=(;), data=(), runtime_checks=:raise)
    _need_back_end(:jax, :jax_source)
    _resolved_jax_module(program; float_type, prototypes, data, runtime_checks)
end

function _resolved_jax_module(program::ResolvedMethod; data=(), runtime_checks=:raise, kwargs...)
    data = _jax_data_inputs(program, data)
    names = ["transition", "INPUTS", "OUTPUTS"]
    static = _static_sizes(program.body)
    isempty(static.inputs) || push!(names, "STATIC_INPUTS")
    isempty(static.fields) || push!(names, "STATIC_FIELDS")
    isempty(data) || append!(names, ["prepare_data", "DATA"])
    _bound_jax_module(_resolved_jax_body(program; data, static, runtime_checks, kwargs...), names; runtime_checks)
end

# The entry inputs `data` declares run-fixed, in the program's input order.
function _jax_data_inputs(program::ResolvedMethod, data)
    names = data isa Symbol ? (data,) : data isa Union{Tuple, AbstractVector} ? Tuple(data) :
        throw(ArgumentError("`data` names entry inputs as a tuple of `Symbol`s, got $(repr(data))"))
    for n in names
        n isa Symbol && n in program.inputs || throw(ArgumentError(
            "`data` names $(repr(n)), which is not an entry input; the entry inputs are $(program.inputs)"))
    end
    Tuple(n for n in program.inputs if n in names)
end

# The module's `prepare_data`: the run-fixed inputs, which `transition` reads
# where no kernel takes them as prepared data, and each call's prepared data.
# It refuses a value that a cast on this way would change. For a module that
# asks the data itself `casts` takes each input with a kind of its casts, and
# nothing is asked here but what is computed (`_check_handed`, in
# `_JAX_DATA_CHECK`).
function _jax_prepare_data!(out, e, data, runtime_data, casts)
    println(out)
    println(out, "def prepare_data", _jax_pack(data; single_comma=false), ":")
    for line in ("\"\"\"The data `DATA`, the same for every call of a run, as `transition` takes them.", "",
            "Call `transition(*inputs, **prepared)` with the result. It holds the data the",
            "transition still reads and, for each call that reads them, what depends on",
            "them alone, computed here once. Integers among it that set a size, a loop",
            "bound or a branch are static to `jax.jit`; new values trace again.", (isnothing(casts) ? ("",
            "A value that would become another number is refused, such as 1.5 where the",
            "method has integers.") : ())..., "\"\"\"")
        println(out, isempty(line) ? "" : "    " * line)
    end
    # Two calls may read one input as two types.
    asked = unique(q => kind for p in e.prepared for ((_, q), kind) in zip(p.ports, p.kinds))
    isnothing(casts) || append!(casts, asked)
    for (q, kind) in (isnothing(casts) ? asked : ())
        kind == _ANY_DATA || println(out, "    ", _data_check_line(e.names[q], q, kind, false))
    end
    for p in e.prepared
        arguments = ["**{" * join((_jax_name(port) * ": " * e.names[q] for (port, q) in p.ports), ", ") * "}"]
        println(out, "    ", p.key, " = ", p.prepare, _jax_pack(arguments, "    "; single_comma=false))
    end
    entries = [[_jax_name(n) * ": " * n for n in runtime_data]; [_jax_name(p.key) * ": " * p.key for p in e.prepared]]
    prepared = _jax_pack(entries, "    "; open="{", close="}", single_comma=false)
    println(out, "    return _check_handed(", prepared, ")")
end

# A condition at entry as Python, on the shapes that the trace sees. A record
# comes as a dictionary or as a tuple in the order of its fields.
function _entry_python(a::_EntryPath, read)
    x = read(a.name)
    for (f, i) in zip(a.fields, a.places)
        # A field that the example did not have (`_EntryFixed`) has no place in a tuple, and `{}[...]` is a `KeyError`.
        x = f isa Symbol ? "($x[$(_jax_name(f))] if isinstance($x, dict) else $(iszero(i) ? "{}[$(_jax_name(f))]" : "$x[$(i - 1)]"))" :
            "$x[$(i - 1)]"
    end
    x
end
_entry_python(x::Int, read) = string(x)
_entry_python(s::_EntrySize, read) = s.axis == 0 ? "jnp.size($(_entry_python(s.array, read)))" :
    "jnp.shape($(_entry_python(s.array, read)))[$(s.axis - 1)]"
_entry_python(c::_EntryComparison, read) = string(_entry_python(c.left, read), " ", c.op, " ", _entry_python(c.right, read))
_entry_python(c::_EntryShape, read) = string("tuple(jnp.shape(", _entry_python(c.array, read), ")) == ", c.size)
# The trace has one kind of array and no type of Julia. What it can tell of a
# value is its kind: `None`, a record, or a number or an array by the number
# of its axes and by its elements being Booleans, integers or reals.
_entry_python_axes(x, test) = "$x is not None and not isinstance($x, (dict, tuple)) and jnp.ndim($x) $test"
function _entry_python_kind(x, T::Type)
    T === Nothing && return "$x is None"
    T <: Union{NamedTuple,Tuple} && return "isinstance($x, (dict, tuple))"
    T <: Union{Number,AbstractArray} || return "$x is not None"
    E = T <: AbstractArray ? eltype(T) : T
    class = E === Bool ? " and jnp.result_type($x) == jnp.bool_" :
        E <: Integer ? " and jnp.issubdtype(jnp.result_type($x), jnp.integer)" :
        E <: AbstractFloat ? " and jnp.issubdtype(jnp.result_type($x), jnp.floating)" : ""
    _entry_python_axes(x, "== $(T <: AbstractArray ? ndims(T) : 0)") * class
end
# `isnothing` and the types that only count axes are tested as written. Any
# other type is tested as the kind of the example, which decides the same way
# and refuses more.
function _entry_python(c::_EntryType, read)
    x, T = _entry_python(c.value, read), c.type
    test = T === Nothing ? "$x is None" : T === Number ? _entry_python_axes(x, "== 0") :
        T === AbstractArray ? _entry_python_axes(x, "> 0") : T === AbstractVector ? _entry_python_axes(x, "== 1") :
        T === AbstractMatrix ? _entry_python_axes(x, "== 2") : nothing
    isnothing(test) ? _entry_python_kind(x, c.example) : c.holds ? test : "not ($test)"
end
_entry_python(c::_EntryKind, read) = _entry_python_kind(_entry_python(c.value, read), c.type)
# The test of one condition at the head of a traced function. `read` gives
# the Python expression of an entry.
function _entry_python_check(io, indent, condition, read)
    println(io, indent, "try:")
    println(io, indent, "    _entry_holds = ", _entry_python(condition, read))
    println(io, indent, "except (TypeError, KeyError, IndexError):")
    println(io, indent, "    _entry_holds = False")
    println(io, indent, "if not _entry_holds:")
    println(io, indent, "    raise ValueError(", _jax_name(_entry_message(condition)), ")")
end
# A number that is not known while JAX traces is not asked: no text says at the head what it will be. A `jnp` array that
# a traced function holds is known, but a comparison of it is traced, so the check asks its `int`.
function _entry_python_check(io, indent, condition::_EntryRange, read)
    x, low, high = _entry_python(condition.value, read), first(condition.range), last(condition.range)
    println(io, indent, "if not isinstance($x, jax.core.Tracer) and not $low <= int($x) <= $high:")
    println(io, indent, "    raise ValueError(", _jax_name(_entry_message(condition)), ")")
end

# A value that `constants` fixed. What is not known while JAX traces is not asked, as above. A `Symbol` is no value of JAX, and
# a caller who leaves the field out of a dictionary gives no other value.
function _entry_python_check(io, indent, condition::_EntryFixed, read)
    x, fixed = _entry_python(condition.value, read), condition.fixed
    fixed isa Symbol && return
    println(io, indent, "try:")
    println(io, indent, "    _entry_given = ", x)
    println(io, indent, "except (TypeError, KeyError, IndexError):")
    println(io, indent, "    _entry_given = ", _fixed_python(fixed))
    # As a number of Python, since a comparison of an array is traced, as above.
    isnothing(fixed) || println(io, indent, "_entry_given = getattr(_entry_given, 'item', lambda: _entry_given)() ",
        "if not isinstance(_entry_given, jax.core.Tracer) else ", _fixed_python(fixed))
    println(io, indent, "if _entry_given ", isnothing(fixed) ? "is not None" : "!= $(_fixed_python(fixed))", ":")
    before, after = split(_entry_message(condition, "\0"), '\0')
    println(io, indent, "    raise ValueError(", _jax_name(String(before)), " + str(_entry_given) + ", _jax_name(String(after)), ")")
end
# The room of an array. JAX stops at no index outside an array: it reads the last entry, and writes that one or none. The
# number of entries is known while JAX traces. A number that is not known then is a `checkify` check, as a repeat count
# is, and under plain `jax.jit` nothing asks it.
function _entry_python_check(io, indent, condition::_EntryRoom, read)
    x, most = _entry_python(condition.value, read), _room_python(condition, read)
    println(io, indent, "if isinstance($x, jax.core.Tracer):")
    println(io, indent, "    checkify.debug_check($x <= $most, ", _jax_name(_entry_message(condition)), ")")
    println(io, indent, "elif int($x) > $most:")
    _entry_python_refusal(io, indent * "    ", condition, x, read)
end
# The largest number whose entries the array has room for, as a number of Python.
function _room_python(condition::_EntryRoom, read)
    rows = "jnp.shape($(read(condition.array)))[0]"
    condition.base == 0 ? rows : "next(k for k in range(64) if $(condition.base) ** (k + 1) > $rows)"
end
function _entry_python_refusal(io, indent, condition::_EntryRoom, x, read)
    # The places of the two numbers in the words: 0 for the one that the call gives, 1 for the entries of the array.
    said = _entry_message(condition, _room_found(condition, "\0", "\x01"))
    parts = map(m -> m.match == "\0" ? "str(int($x))" : m.match == "\x01" ? "str(jnp.shape($(read(condition.array)))[0])" :
        _jax_name(String(m.match)), eachmatch(r"\x00|\x01|[^\x00\x01]+", said))
    println(io, indent, "raise ValueError(", join(parts, " + "), ")")
end
# The same refusal where a caller writes `name` into a state that it keeps, for a number that is known there. A traced one is
# left to the run: a caller who makes a state inside `jax.jit` can still write the larger arrays. `read` gives the value
# that is written for `name`, and the arrays of the state.
function _written_python_check(io, indent, condition::_EntryRoom, read)
    x = _entry_python(condition.value, read)
    println(io, indent, "if not isinstance($x, jax.core.Tracer) and jnp.ndim($x) == 0 and int($x) > $(_room_python(condition, read)):")
    _entry_python_refusal(io, indent * "    ", condition, x, read)
end
_rooms_of(graph, name) = _EntryRoom[c for c in graph.conditions if c isa _EntryRoom && c.value.name === name]
_fixed_python(x::Bool) = x ? "True" : "False"
_fixed_python(x::Integer) = string(x)
_fixed_python(::Nothing) = "None"

# The module body of a resolved program, before `bind` wraps it; a resolved
# quorum module composes two of them, and asks the data itself (`casts`).
#
# JAX holds the numbers of a record and no `Symbol`, so a function that is
# handed a record cannot compare one. Printed together with the call that built
# the record, the function knows each field that the build fixed. To keep these
# calls changes names in the text. A method that prints without them keeps its
# text, so only one that is refused is printed a second time, with them.
function _resolved_jax_body(program::ResolvedMethod; prototypes=(;), options...)
    try
        return _resolved_jax_text(program; prototypes, options...)
    catch err
        err isa ReactiveKernels.JAXEmissionError && any(x -> x isa Union{Tuple, NamedTuple}, values(prototypes)) || rethrow()
    end
    _resolved_jax_text(program; prototypes, options..., records=true)
end

function _resolved_jax_text(program::ResolvedMethod; float_type=Float64, output_names=program.outputs, prototypes=(;),
        data=(), position_vectors=(), runtime_checks=:raise, casts=nothing, static=_static_sizes(program.body), records=false)
    _jax_checkify(runtime_checks)
    program = _run_guarded(program)     # JAX does not test an `only_saves_work`
    _refuse_reassigned(program, "the JAX module")
    data = _jax_data_inputs(program, data)
    _check_number_types(program, _Prototypes(prototypes))
    graph = _resolved_storage_graph(program)
    # No instruction writes a declared input, which is the rule of the Julia
    # driver and its check. What follows takes a declared input for the value
    # the run was prepared with wherever the program reads it.
    isempty(data) || _refuse_assigned_data(program, _name_set(data),
        _flow!(IdDict{ResolvedInstruction,_ValueFlow}(), graph, program.body))
    writes = _jax_program_writes(program, graph)
    e = _ResolvedJAX(graph, float_type, prototypes;
        statics=_jax_static_integers(program, graph, prototypes, writes, data), program, data,
        fixed=_jax_run_fixed(program, writes, data),
        aliases=_jax_data_aliases(writes, program.inputs, data), runtime_checks, records)
    python(names) = map(n -> e.names[n], names)
    positional = Tuple(n for n in program.inputs if !(n in data))
    env = _JAXScope(Dict{Symbol, String}(zip(program.inputs, python(program.inputs))), Set(program.inputs),
        Dict{String, String}(), Dict{Symbol, Symbol}(), Set{String}(), Set{String}())
    code = IOBuffer()
    # Compare the actual entry shapes at trace time, including run-fixed inputs.
    for name in position_vectors
        position = _jax_read(env, :position)
        vector = _jax_read(env, name)
        println(code, "    if jnp.ndim($position) != 1 or jnp.shape($vector) != jnp.shape($position):")
        println(code, "        raise ValueError('$name must be a vector matching position')")
    end
    # A branch that the build decided by a size or a type: what this trace is
    # given decides it the same way. A record that is not there, or an array
    # without the axis, does not.
    for condition in _conditions_at_entry(program.graph, program.inputs)
        _entry_python_check(code, "    ", condition, name -> (_entry_index(program, name); _jax_read(env, name)))
    end
    _resolved_jax!(e, code,"    ", env, program.body)
    println(code,"    return ", _jax_return(env, program.outputs,"    "))
    # Run-fixed data and the calls' prepared data are keywords, after the
    # positional inputs: `transition(*inputs, **prepare_data(*data))`.
    runtime_data = filter(n -> e.names[n] in env.reads, data)
    keywords = [python(runtime_data)..., (p.key for p in e.prepared)...]
    parameters = isempty(keywords) ? python(positional) : [python(positional)..., "*", keywords...]
    body = IOBuffer()
    println(body,"def transition", _jax_pack(parameters;single_comma=false),":")
    code = String(take!(code))
    write(body, code)
    isempty(data) || _jax_prepare_data!(body, e, python(data), python(runtime_data), casts)

    out = IOBuffer()
    use_jsp = any(c -> !isnothing(c.inline) &&
        (occursin("jsp.", c.inline.expression) || occursin("jsp.", c.inline.returned)), values(e.callees))
    println(out, "import jax\nimport jax.numpy as jnp")
    use_jsp && println(out, "import jax.scipy.special as jsp")
    println(out, "from jax.experimental import checkify\n")
    names = Dict(name => _jax_name(name) for name in (program.inputs..., output_names...))
    println(out, "INPUTS = ", _jax_tuple(names, positional))
    isempty(static.inputs) || println(out, "STATIC_INPUTS = ", _jax_tuple(names, static.inputs))
    if !isempty(static.fields)
        println(out, "# Pass each listed integer as a static argument to a jax.jit wrapper.")
        println(out, "# Rebuild the enclosing record inside the wrapper, keeping array fields dynamic.")
        println(out, "STATIC_FIELDS = ", _jax_pack(_jax_name.(static.fields)))
    end
    if !isempty(static.inputs) || !isempty(static.fields)
        println(out, """
def _static_size(value, name):
    import operator
    try:
        return operator.index(value)
    except TypeError as error:
        raise TypeError(f"Reserve size {name} must be a static integer. Pass that integer as a static argument and build any enclosing record inside the traced function.") from error
""")
    end
    isempty(data) || println(out, "DATA = ", _jax_tuple(names, data))
    println(out, "OUTPUTS = ", _jax_tuple(names, output_names), "\n")
    !isempty(data) && isnothing(casts) && println(out, _JAX_DATA_CHECK)
    write(out, take!(body))
    println(out)
    occursin("_returned(", code) && println(out, _JAX_RETURNED)
    println(out, """def _outputs(value, n):
    if not isinstance(value, tuple) or len(value) != n:
        raise ValueError(f'kernel must return a tuple of {n} outputs')
    return value

def _record_input(value, fields):
    if fields is None:
        return value
    return tuple(_record_input(value[key] if isinstance(value, dict) else value[i], child)
                 for i, (key, child) in enumerate(fields))

$(_JAX_SCALAR_LIKE)
def _boolean(value):
    value = jnp.asarray(value)
    if value.shape != () or value.dtype != jnp.bool_:
        raise ValueError('condition must be a scalar boolean')
    return value

def _repeat_count(value):
    value = jnp.asarray(value)
    message = 'repeat count must be a nonnegative scalar integer'
    if value.shape == () and value.dtype == jnp.bool_:
        return value.astype(jnp.int32)  # Julia Bool is an Integer
    if value.shape != () or not jnp.issubdtype(value.dtype, jnp.integer):
        raise ValueError(message)
    if isinstance(value, jax.core.Tracer):
        checkify.debug_check(value >= 0, message)
    elif value < 0:
        raise ValueError(message)
    return value
""")
    e.enable_x64 && println(out,"jax.config.update(\"jax_enable_x64\", True)\n")
    any(k -> k isa BlackBoxKernel, keys(e.callees)) && println(out,"callbacks = SimpleNamespace()")
    write(out, take!(e.helpers))
    String(take!(out))
end
