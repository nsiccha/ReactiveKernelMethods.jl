# A draft of the one lowering that is to replace the text `resolved_kernel`
# prints: a scheduled program as ReactiveKernels' structured method form
# (`ReactiveKernels.Procedures`). The ReactiveKernels this package pins does
# not have that module yet, so this file includes it from
# ENV["RK_PROCEDURES"], the path of its `src/procedures.jl`; it needs only Base.
#
# Until ReactiveKernels has a callee for a kernel, a child kernel is called
# through `invoke_kernel` and its results take the types of the example values.
# Everything else is the hand-over as agreed: names, steps, the types of the
# inputs, of reserved names and of literals.
include(ENV["RK_PROCEDURES"])

struct KernelFunction{K} <: Function
    kernel::K
end
(f::KernelFunction)(args...) = RKM.invoke_kernel(f.kernel, args...)

struct ExampleCallee{K} <: Procedures.Callee
    name::Symbol
    f::KernelFunction{K}
    outputs::Vector{Type}
end
Procedures.callee_name(c::ExampleCallee) = c.name
Procedures.output_types(c::ExampleCallee, inputs::Tuple) = Tuple(c.outputs)
Procedures.callable(c::ExampleCallee, externals) = c.f

struct FormBuilder{S}
    graph::RKM.MethodGraph
    prototypes::NamedTuple
    callees::IdDict{Any,Procedures.Callee}
    # Types the form cannot find from a step: reserves without `like`, literals.
    types::Dict{Symbol,Type}
    # Pass the scheduler's `merged` and `carried` for the form to check.
    hints::Bool
    # `_resolved_inplace`'s result, or `nothing` to leave storage to the form.
    storage::S
    serial::Base.RefValue{Int}
end
fresh!(b::FormBuilder, stem) = Symbol("#", stem, "_", b.serial[] += 1)
hint(b::FormBuilder, names) = b.hints ? collect(Symbol, names) : nothing
function example_type(b::FormBuilder, name)
    haskey(b.prototypes, name) || throw(ArgumentError("$name needs an example value: its type is not inferred here"))
    typeof(b.prototypes[name])
end
declare!(b::FormBuilder, name) = (b.types[name] = example_type(b, name))

function callee!(b::FormBuilder, kernel::RKM.PureKernel, inputs, outputs)
    types = Type[example_type(b, n) for n in outputs]
    c = get!(b.callees, kernel) do
        ExampleCallee(Symbol(:child_, length(b.callees) + 1), KernelFunction(kernel), types)
    end
    c.outputs == types || throw(ArgumentError("one kernel with two result layouts: $(c.outputs) and $types"))
    c
end
# A black box stays an open call: the caller supplies it, or the gradient cut names it.
callee!(b::FormBuilder, kernel::RKM.BlackBoxKernel, inputs, outputs) = get!(b.callees, kernel) do
    Procedures.External(kernel.name; inputs=map(n -> example_type(b, n), inputs),
        outputs=map(n -> example_type(b, n), outputs))
end
callee!(b::FormBuilder, kernel, inputs, outputs) =
    throw(ArgumentError("the draft converter does not lower a $(nameof(typeof(kernel)))"))

operation(b, kernel, targets, inputs, outputs; in_place=false) =
    Procedures.Call(collect(Symbol, targets), callee!(b, kernel, inputs, outputs), collect(Symbol, inputs))
operation(b, k::RKM._ReadSlice{D}, targets, inputs, outputs; in_place=false) where D =
    Procedures.ReadSlice(only(targets), inputs...; dimension=D, origin=k.origin)
operation(b, k::RKM._ReplaceSlice{D}, targets, inputs, outputs; in_place=false) where D =
    Procedures.ReplaceSlice(only(targets), inputs...; dimension=D, origin=k.origin, in_place)

steps(b::FormBuilder, node::RKM.ResolvedSequence) =
    foldl((out, n) -> step!(out, b, n), node.instructions; init=Procedures.Step[])
step!(out, b, node::RKM.ResolvedSequence) = append!(out, steps(b, node))
function step!(out, b, node::RKM.ResolvedCompute)
    q = b.graph.quantities[b.graph.index[node.quantity]]
    call!(out, b, node, q.kernel, Tuple(q.dependencies), (node.quantity,))
end
step!(out, b, node::RKM.ResolvedCall) = call!(out, b, node, node.kernel, Tuple(node.inputs), Tuple(node.outputs))

# With the scheduler's own storage analysis passed through, as today's text has
# it: a slice update of an array written in place writes it, and an output
# that would see such a write takes storage of its own, once.
function call!(out, b, node, kernel, inputs, outputs)
    s = b.storage
    s !== nothing && RKM._updates_array(kernel, inputs, outputs) && first(inputs) in s.inplace &&
        return push!(out, operation(b, kernel, outputs, inputs, outputs; in_place=true))
    apart = s !== nothing && RKM._lends(b, kernel, inputs) ?
        Set{Symbol}(n for n in outputs if n in s.inplace || n in get(s.copied, node, ())) : Set{Symbol}()
    targets = map(n -> n in apart ? fresh!(b, n) : n, outputs)
    push!(out, operation(b, kernel, targets, inputs, outputs))
    for (n, t) in zip(outputs, targets)
        n in apart && push!(out, Procedures.Copy(n, t))
    end
    out
end

step!(out, b, node::RKM.ResolvedPublish) =
    push!(out, Procedures.Assign(collect(Symbol, node.destinations), collect(Symbol, node.sources)))
function step!(out, b, node::RKM.ResolvedConst)
    v = node.value
    v isa Union{Bool,Int,Float64} || (v = v isa Integer ? Int(v) : v isa AbstractFloat ? Float64(v) :
        throw(ArgumentError("the literal $(repr(v)) of $(node.destination) is not a number")))
    haskey(b.prototypes, node.destination) && declare!(b, node.destination)
    push!(out, Procedures.Literal(node.destination, v))
end
function step!(out, b, node::RKM.ResolvedPlaceholder)
    node.like === nothing && declare!(b, node.destination)
    push!(out, Procedures.Reserve(node.destination; like=node.like))
end
step!(out, b, node::RKM.ResolvedIf) = push!(out, Procedures.If(node.condition, steps(b, node.yes), steps(b, node.no);
    merged=hint(b, node.merged)))
step!(out, b, node::RKM.ResolvedRepeat) = push!(out, Procedures.Repeat(node.count, steps(b, node.body);
    index=node.index, carried=hint(b, node.carried)))
function step!(out, b, node::RKM.ResolvedPeelRepeat)
    # The first pass assigns the index a literal 1, which takes the declared type.
    node.index === nothing || !haskey(b.prototypes, node.index) || declare!(b, node.index)
    append!(out, Procedures.peeled_repeat(node.count; index=node.index, first=steps(b, node.first),
        body=steps(b, node.body), finish=steps(b, node.finish), empty=steps(b, node.empty),
        captured=fresh!(b, :count), positive=fresh!(b, :positive), carried=hint(b, node.carried),
        merged=hint(b, node.merged)))
end
step!(out, b, node::RKM.ResolvedWhile) = push!(out, Procedures.While(steps(b, node.test), node.condition,
    steps(b, node.body); carried=hint(b, node.carried)))

"""
    resolved_procedure(program, prototypes; outputs, output_names, storage=:form, hints=true)

The structured form of a scheduled program, with the arguments and the meaning
of `resolved_kernel`. `storage=:form` hands over plain steps and lets the form
decide which slice updates write in place; `storage=:scheduler` passes
`_resolved_inplace`'s decisions, which is what today's text does.
"""
function resolved_procedure(program::ResolvedMethod, prototypes::NamedTuple; outputs=program.outputs,
        output_names=outputs, storage::Symbol=:form, hints::Bool=true, name::Symbol=:method_kernel)
    graph = RKM._resolved_storage_graph(program)
    prototypes = merge((; program.graph.implicit...), (; (n => false for n in program.cache_flags)...), prototypes)
    analysis = storage === :scheduler ? RKM._resolved_inplace(program, graph, prototypes) : nothing
    b = FormBuilder(graph, prototypes, IdDict{Any,Procedures.Callee}(), Dict{Symbol,Type}(), hints, analysis, Ref(0))
    body = Procedures.Step[]
    analysis === nothing ||
        append!(body, (Procedures.Copy(n, n) for n in program.inputs if n in analysis.inplace))
    append!(body, steps(b, program.body))
    p = Procedures.Procedure(name; inputs=[n => example_type(b, n) for n in program.inputs],
        outputs=collect(Symbol, outputs), output_names=collect(Symbol, output_names), body, types=b.types)
    storage === :form ? Procedures.update_in_place(p) : p
end

# The scheduler's `merged` and `carried` are passed for the form to check; if
# the two disagree, the procedure is built without them and the message kept.
function case_procedure(case::Case; storage=:form)
    build(hints) = resolved_procedure(case.program, case.prototypes; outputs=case.slots,
        output_names=case.names, storage, hints)
    try
        (procedure=build(true), disagreement=nothing)
    catch err
        err isa Procedures.ProcedureError && occursin("also carries", err.message) || rethrow()
        (procedure=build(false), disagreement=err.message)
    end
end

count_steps(block) = sum(s -> 1 + sum(count_steps, Procedures.blocks(s); init=0), block; init=0)
count_steps(test, block) = sum(s -> test(s) + sum(b -> count_steps(test, b), Procedures.blocks(s); init=0), block; init=0)
# Where a procedure writes a slice in place, where it copies the array per
# write, and how many values it copies to keep them apart.
storage_summary(p) = (in_place=count_steps(s -> s isa Procedures.ReplaceSlice && s.in_place, p.body),
    copy_per_write=count_steps(s -> s isa Procedures.ReplaceSlice && !s.in_place, p.body),
    copies=count_steps(s -> s isa Procedures.Copy, p.body))

# The form as ordinary Julia, `args -> outputs`. The function is evaluated
# here, so call it from a later world (`Base.invokelatest` around the caller).
# Storage is decided by the form; the scheduler's decisions are built beside it
# and only counted, to see where the two analyses differ.
function form_route(case::Case; out=nothing)
    built = case_procedure(case)
    p = built.procedure
    built.disagreement === nothing ||
        println("       the form's liveness disagrees with the scheduler: ", built.disagreement)
    code = Procedures.julia_function(p)
    if out !== nothing
        stem = joinpath(out, "$(case.name)_form")
        write(stem * ".txt", sprint(show, MIME"text/plain"(), p))
        write(stem * ".jl.txt", string(Base.remove_linenums!(deepcopy(code))))
    end
    kept = Procedures.slice_copies(p)
    println("       ", length(p.variables), " names, ", count_steps(p.body), " steps, ",
        length(Procedures.callees(p)), " callees")
    println("       storage by the form:      ", storage_summary(p), isempty(kept) ? "" :
        "; left as copies: " * join(("$a ($why)" for (a, why) in kept), "; "))
    scheduler = try
        storage_summary(case_procedure(case; storage=:scheduler).procedure)
    catch err
        "refused: " * first(sprint(showerror, err), 400)
    end
    println("       storage by the scheduler: ", scheduler)
    f, callees = Core.eval(Module(:FormRoute), code), Procedures.callables(p)
    let f = f, callees = callees
        args -> f(callees, args...)
    end
end
