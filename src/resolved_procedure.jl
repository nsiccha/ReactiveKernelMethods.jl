# A resolved schedule as ReactiveKernels' structured method form
# (`ReactiveKernels.Procedures`): one step for each instruction, with the
# method's own kernels as the callees. ReactiveKernels checks the form, decides
# where storage is reused, transforms it and prints it for each target. No
# sampler arithmetic, storage analysis or target syntax lives here.
const Procedures = ReactiveKernels.Procedures

const _PLAIN_NAME = r"^[A-Za-z][A-Za-z0-9_]*$"
_plain_name(n::Symbol) = occursin(_PLAIN_NAME, String(n))

# The first of `base`, `base_2`, `base_3`, … that is not taken. It then is.
function _fresh_name!(taken::Set{Symbol}, base::Symbol)
    candidate, k = base, 1
    while candidate in taken
        k += 1
        candidate = Symbol(base, :_, k)
    end
    push!(taken, candidate)
    candidate
end

# The name each name of a program has in its procedure. A plain identifier is
# kept. Any other name (`#turns_70_result`) is spelled `v_` and its word
# characters, and numbered while that is a name already. So a spelled name is
# never a name of the program, and no two names share one.
function _procedure_names(names)
    spelled = Dict{Symbol,Symbol}(n => n for n in names if _plain_name(n))
    taken = Set{Symbol}(values(spelled))
    for n in names
        haskey(spelled, n) && continue
        spelled[n] = _fresh_name!(taken, Symbol("v_", replace(String(n), r"[^A-Za-z0-9_]" => "_")))
    end
    spelled, taken
end

# `n` values as one tuple. A kernel with several results gives the form one
# name for each; a method that keeps them under one name has them as a tuple.
const _TUPLE_OF = Dict{Int,Any}()
for n in 2:8
    arguments = [Symbol(:x, i) for i in 1:n]
    @eval let
        @kernel tuple_of($(arguments...)) = begin
            result = ($(arguments...),)
        end
        _TUPLE_OF[$n] = tuple_of
    end
end

struct _ProcedureBuilder
    # The public function that builds, for its messages.
    entry::Symbol
    graph::MethodGraph
    prototypes::NamedTuple
    bindings::NamedTuple
    # Whether a black box without a binding stays an open call.
    open::Bool
    # Whether the scheduler's `merged` and `carried` are passed for the form to check.
    hints::Bool
    names::Dict{Symbol,Symbol}
    taken::Set{Symbol}
    # One callee for each kernel boundary, for each mapping of one, for each
    # open call by name, and for each field read the converter adds.
    kernels::Dict{Any,Procedures.Callee}
    mapped::Dict{Any,Procedures.Callee}
    externals::Dict{Symbol,Procedures.External}
    parts::Dict{Int,Procedures.Callee}
    # Types the form cannot find from a step: a reserve without `like`, a
    # literal of another number type than its name.
    types::Dict{Symbol,Type}
end

_procedure_name(b::_ProcedureBuilder, n::Symbol) = b.names[n]
_procedure_name(b::_ProcedureBuilder, ::Nothing) = nothing
_procedure_name(b::_ProcedureBuilder, ns) = Symbol[b.names[n] for n in ns]
_procedure_fresh!(b::_ProcedureBuilder, base::Symbol) = _fresh_name!(b.taken, base)
_procedure_hint(b::_ProcedureBuilder, ns) = b.hints ? _procedure_name(b, ns) : nothing
function _procedure_example(b::_ProcedureBuilder, n::Symbol, why)
    haskey(b.prototypes, n) || throw(ArgumentError(
        "$why needs an example value for $n; its type is not inferred"))
    typeof(b.prototypes[n])
end
_procedure_declare!(b::_ProcedureBuilder, n::Symbol, T::Type) = (b.types[b.names[n]] = T)

# --- callees ------------------------------------------------------------------------

# A kernel of the method is the cut of its specification from its HAVE names to
# its WANT names. ReactiveKernels prepares it and finds the types of its results.
function _procedure_kernel!(b::_ProcedureBuilder, spec, have::Tuple, want::Tuple)
    get!(b.kernels, (objectid(spec), have, want)) do
        ReactiveKernels.KernelCallee(spec; have, want, name=Symbol(:child_, length(b.kernels) + 1))
    end
end
function _procedure_kernel!(b::_ProcedureBuilder, k::PureKernel)
    have = _symbol_names(k.have)
    want = k.want isa Symbol ? Symbol[k.want] : _symbol_names(k.want)
    k.spec isa ReactiveKernels.KernelSpec && !isnothing(have) && !isnothing(want) || throw(ArgumentError(
        "$(b.entry) lowers a PureKernel of a KernelSpec with named HAVE and WANT ports, not " *
        "$(nameof(typeof(k.spec))) from $(k.have) to $(k.want)"))
    _procedure_kernel!(b, k.spec, Tuple(have), Tuple(want))
end
function _procedure_kernel!(b::_ProcedureBuilder, k::MappedKernel)
    inner = _procedure_kernel!(b, k.kernel)
    get!(() -> Procedures.Mapped(inner; mapped=k.mapped), b.mapped, (objectid(inner), k.mapped))
end

# The number of results a kernel hands the method. One result is handed as it
# is, whether its WANT name was given alone or in a tuple; several are handed
# as one tuple. A mapped kernel hands them as its kernel does, each stacked.
_procedure_results(k::PureKernel) = k.want isa Symbol ? 1 : length(k.want)
_procedure_results(k::MappedKernel) = _procedure_results(k.kernel)

_procedure_part!(b::_ProcedureBuilder, i::Int) = get!(b.parts, i) do
    spec = i <= length(_TUPLE_PARTS) ? _TUPLE_PARTS[i] : _tuple_part(i).spec
    _procedure_kernel!(b, spec, (:x,), (:result,))
end
function _procedure_tuple!(b::_ProcedureBuilder, n::Int)
    haskey(_TUPLE_OF, n) || throw(ArgumentError(
        "$(b.entry) keeps at most $(maximum(keys(_TUPLE_OF))) results of a kernel under one name, not $n"))
    _procedure_kernel!(b, _TUPLE_OF[n], ntuple(i -> Symbol(:x, i), n), (:result,))
end

# --- calls --------------------------------------------------------------------------

# A method takes a kernel's results as its interpreter does: one output is the
# value the kernel returns, several are the fields of the tuple it returns. The
# form has one output for each WANT name. Where the two differ, a kernel of
# this package builds the tuple or reads the field.
function _procedure_call!(out, b::_ProcedureBuilder, kernel::Union{PureKernel,MappedKernel}, inputs, outputs)
    callee, results = _procedure_kernel!(b, kernel), _procedure_results(kernel)
    read, assigned = _procedure_name(b, inputs), _procedure_name(b, outputs)
    if results == 1 && length(assigned) > 1
        # One result that is a tuple, taken apart by the call.
        whole = _procedure_fresh!(b, :joint)
        push!(out, Procedures.Call(whole, callee, read))
        for (i, n) in enumerate(assigned)
            push!(out, Procedures.Call(n, _procedure_part!(b, i), whole))
        end
    elseif results > 1 && length(assigned) == 1
        # Several results kept under one name, as a tuple.
        fields = Symbol[_procedure_fresh!(b, Symbol(only(assigned), :_, i)) for i in 1:results]
        push!(out, Procedures.Call(fields, callee, read))
        push!(out, Procedures.Call(assigned, _procedure_tuple!(b, results), fields))
    else
        length(assigned) == results || throw(ArgumentError(
            "$(b.entry): a call assigns $(Tuple(outputs)) from a kernel with $results results"))
        push!(out, Procedures.Call(assigned, callee, read))
    end
    out
end

# A black box with a binding is that kernel. Without one it stays an open call:
# a typed signature under its binding name, which whoever runs or cuts the
# procedure supplies. Its types are those of the example values.
function _procedure_call!(out, b::_ProcedureBuilder, k::BlackBoxKernel, inputs, outputs)
    if haskey(b.bindings, k.name)
        bound = b.bindings[k.name]
        bound isa PureKernel || throw(ArgumentError(
            "$(b.entry) binding $(k.name) must be a PureKernel with an explicit HAVE/WANT boundary"))
        return _procedure_call!(out, b, bound, inputs, outputs)
    end
    b.open || throw(ArgumentError(
        "$(b.entry) needs an RK graph binding for $(k.name); native/JAX callables cannot be emitted"))
    why = "the open call $(k.name)"
    taken = Type[_procedure_example(b, n, why) for n in inputs]
    given = Type[_procedure_example(b, n, why) for n in outputs]
    callee = get!(() -> Procedures.External(k.name; inputs=taken, outputs=given), b.externals, k.name)
    callee.inputs == taken && callee.outputs == given || throw(ArgumentError(
        "the open call $(k.name) is made with two signatures, $(Tuple(callee.inputs)) to " *
        "$(Tuple(callee.outputs)) and $(Tuple(taken)) to $(Tuple(given)); an open call has one for its name"))
    push!(out, Procedures.Call(_procedure_name(b, outputs), callee, _procedure_name(b, inputs)))
end

# Indexed storage is a step of the form: one whole slice read or replaced.
_procedure_call!(out, b::_ProcedureBuilder, k::_ReadSlice{D}, inputs, outputs) where {D} = push!(out,
    Procedures.ReadSlice(only(_procedure_name(b, outputs)), _procedure_name(b, inputs)...;
        dimension=D, origin=k.origin))
_procedure_call!(out, b::_ProcedureBuilder, k::_ReplaceSlice{D}, inputs, outputs) where {D} = push!(out,
    Procedures.ReplaceSlice(only(_procedure_name(b, outputs)), _procedure_name(b, inputs)...;
        dimension=D, origin=k.origin))
_procedure_call!(out, b::_ProcedureBuilder, kernel, inputs, outputs) = throw(ArgumentError(
    "$(b.entry) cannot lower the call that assigns $(Tuple(outputs)): " *
    (kernel === nothing ? "the quantity has no recipe" : "it calls a $(nameof(typeof(kernel)))")))

# --- instructions -------------------------------------------------------------------

function _procedure_steps(b::_ProcedureBuilder, node::ResolvedSequence)
    out = Procedures.Step[]
    foreach(n -> _procedure_step!(out, b, n), node.instructions)
    out
end
_procedure_step!(out, b::_ProcedureBuilder, node::ResolvedSequence) = append!(out, _procedure_steps(b, node))
function _procedure_step!(out, b::_ProcedureBuilder, node::_ResolvedCalling)
    call = _resolved_call(b.graph, node)
    _procedure_call!(out, b, call.kernel, call.inputs, call.outputs)
end
_procedure_step!(out, b::_ProcedureBuilder, node::ResolvedPublish) = push!(out,
    Procedures.Assign(_procedure_name(b, node.destinations), _procedure_name(b, node.sources)))
function _procedure_step!(out, b::_ProcedureBuilder, node::ResolvedConst)
    # A literal takes the type of its name. The name is declared where its
    # example value has another type than the literal as written.
    n = node.destination
    haskey(b.prototypes, n) && typeof(b.prototypes[n]) !== typeof(node.value) &&
        _procedure_declare!(b, n, typeof(b.prototypes[n]))
    push!(out, Procedures.Literal(_procedure_name(b, n), node.value))
end
# A slot that is not available at entry is written before any read. It takes
# the layout of `like`, or the type of its example value; no size is fixed.
function _procedure_step!(out, b::_ProcedureBuilder, node::ResolvedPlaceholder)
    n = node.destination
    if node.like === nothing
        haskey(b.prototypes, n) || throw(ArgumentError(
            "runtime cache storage for $n needs a prototype; no recipe is evaluated to infer it"))
        _procedure_declare!(b, n, typeof(b.prototypes[n]))
    end
    push!(out, Procedures.Reserve(_procedure_name(b, n); like=_procedure_name(b, node.like)))
end
_procedure_step!(out, b::_ProcedureBuilder, node::ResolvedIf) = push!(out,
    Procedures.If(_procedure_name(b, node.condition), _procedure_steps(b, node.yes), _procedure_steps(b, node.no);
        merged=_procedure_hint(b, node.merged)))
_procedure_step!(out, b::_ProcedureBuilder, node::ResolvedRepeat) = push!(out,
    Procedures.Repeat(_procedure_name(b, node.count), _procedure_steps(b, node.body);
        index=_procedure_name(b, node.index), carried=_procedure_hint(b, node.carried)))
function _procedure_step!(out, b::_ProcedureBuilder, node::ResolvedPeelRepeat)
    count = _procedure_name(b, node.count)
    # The first pass gives the index the literal 1. The index of a loop has the
    # type of its count, so it is declared where that is not `Int`.
    if node.index !== nothing && haskey(b.prototypes, node.count) && !(b.prototypes[node.count] isa Int)
        _procedure_declare!(b, node.index, typeof(b.prototypes[node.count]))
    end
    append!(out, Procedures.peeled_repeat(count; index=_procedure_name(b, node.index),
        first=_procedure_steps(b, node.first), body=_procedure_steps(b, node.body),
        finish=_procedure_steps(b, node.finish), empty=_procedure_steps(b, node.empty),
        captured=_procedure_fresh!(b, Symbol(count, :_captured)),
        positive=_procedure_fresh!(b, Symbol(count, :_positive)),
        carried=_procedure_hint(b, node.carried), merged=_procedure_hint(b, node.merged)))
end
_procedure_step!(out, b::_ProcedureBuilder, node::ResolvedWhile) = push!(out,
    Procedures.While(_procedure_steps(b, node.test), _procedure_name(b, node.condition),
        _procedure_steps(b, node.body); carried=_procedure_hint(b, node.carried)))

# --- entries ------------------------------------------------------------------------

function _resolved_selection(entry::Symbol, program::ResolvedMethod, outputs, output_names)
    outputs, output_names = _name_tuple(outputs), _name_tuple(output_names)
    isempty(outputs) && throw(ArgumentError("$entry needs at least one output"))
    all(n -> n in program.outputs, outputs) || throw(ArgumentError(
        "select only outputs present in the resolved method"))
    length(output_names) == length(outputs) && all(n -> n isa Symbol, output_names) &&
        allunique(output_names) || throw(ArgumentError(
            "output_names must give one distinct name for each selected output"))
    outputs, output_names
end

function _resolved_procedure(entry::Symbol, program::ResolvedMethod, prototypes::NamedTuple;
        bindings::NamedTuple, outputs, output_names, name::Symbol, hints::Bool, open::Bool)
    outputs, output_names = _resolved_selection(entry, program, outputs, output_names)
    graph = _resolved_storage_graph(program)
    prototypes = merge((; program.graph.implicit...), (; (n => false for n in program.cache_flags)...), prototypes)
    names, taken = _procedure_names(unique!(Symbol[(q.name for q in graph.quantities)..., output_names...]))
    b = _ProcedureBuilder(entry, graph, prototypes, bindings, open, hints, names, taken,
        Dict{Any,Procedures.Callee}(), Dict{Any,Procedures.Callee}(), Dict{Symbol,Procedures.External}(),
        Dict{Int,Procedures.Callee}(), Dict{Symbol,Type}())
    inputs = Pair{Symbol,Type}[]
    for n in program.inputs
        haskey(prototypes, n) || throw(ArgumentError("missing input prototype $n"))
        push!(inputs, names[n] => typeof(prototypes[n]))
    end
    body = _procedure_steps(b, program.body)
    procedure = Procedures.Procedure(name; inputs, outputs=_procedure_name(b, outputs),
        output_names=_procedure_name(b, output_names), body, types=b.types)
    (; procedure, names)
end

"""
    resolved_procedure(program, prototypes; bindings=(;), outputs=program.outputs, output_names=outputs,
        name=:method_kernel, hints=false) -> (; procedure, names)

A resolved method as ReactiveKernels' structured method form
(`ReactiveKernels.Procedures.Procedure`): one step for each instruction, in
order. `procedure` takes the values of `program.inputs` by position and
returns the selected output, or a named tuple of the selected outputs with the
fields `output_names`. Its meaning is by value, and it says nothing about
storage. ReactiveKernels transforms and prints it: `Procedures.cut_at` and
`Procedures.batched` first, then `Procedures.update_in_place`, then a printer,
or `ReactiveKernels.KernelSpec(procedure)` for one kernel.
[`resolved_kernel`](@ref) is that last route for a method without open calls.

`names` maps every name of the program, and every output name, to its name in
the procedure. A plain identifier keeps its name. Any other name, such as the
`#turns_70_result` a method text carries between passes, is spelled `v_` and
its word characters, and numbered where that is a name already. Pass and read
such a value under `names[n]` wherever a target goes by name: a kernel's
ports, the fields of a C record, the keys of a result.

A kernel of the method is a `ReactiveKernels.KernelCallee`, and ReactiveKernels
finds the types of its results. A `MappedKernel` is a `Procedures.Mapped`
callee. A black box named in `bindings` is the `PureKernel` given there. Every
other black box stays an open call under its binding name, a
`Procedures.External`, however many there are: supply it where the procedure
runs (`externals`), or cut the procedure at it. Indexed storage is one slice
step for each read or update. A method that keeps the several results of a
kernel under one name, or takes one result apart, does so through a kernel of
this package that builds the tuple or reads the field. As C++, ReactiveKernels
prints such a method only with `runtime = :portable`, which [`cpp_source`](@ref)
of this package passes: its default runtime refuses a tuple that holds arrays.

`prototypes` supplies types, never numerical constants or array sizes: of
every input, of a runtime-cache slot that names no value of its layout, of a
literal whose name has another number type, and of the arguments and results
of every open call. With `hints=true` the scheduler's lists of what each
branch joins and each loop carries are passed with the steps, and
ReactiveKernels refuses a list that lacks a name its own liveness finds.
Construction never calls a model or runs the method.
"""
function resolved_procedure(program::ResolvedMethod, prototypes::NamedTuple; bindings::NamedTuple=(;),
        outputs=program.outputs, output_names=outputs, name::Symbol=:method_kernel, hints::Bool=false)
    _resolved_procedure(:resolved_procedure, program, prototypes; bindings, outputs, output_names, name,
        hints, open=true)
end
