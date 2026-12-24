# How the printed form (program_text.jl) and the checker (program_check.jl) read
# a scheduled program: the kind of each step, the call or copy it makes, and
# its regions. Neither of them names a field of a `Resolved*` struct. Another
# description of the same program, such as the typed method form planned in
# ReactiveKernels, takes the place of this file and leaves both as they are.
#
# An instruction without a kind is an error for both, never a skipped line:
# `_step_kind` raises on a type it does not know.

"""The kinds of step a scheduled program is made of, as `_step_kind` names them."""
const _STEP_KINDS = (:sequence, :compute, :call, :copy, :set, :reserve, :if, :repeat, :peel_repeat, :while)

_step_kind(::ResolvedSequence) = :sequence
_step_kind(::ResolvedCompute) = :compute
_step_kind(::ResolvedCall) = :call
_step_kind(::ResolvedPublish) = :copy
_step_kind(::ResolvedConst) = :set
_step_kind(::ResolvedPlaceholder) = :reserve
_step_kind(::ResolvedIf) = :if
_step_kind(::ResolvedRepeat) = :repeat
_step_kind(::ResolvedPeelRepeat) = :peel_repeat
_step_kind(::ResolvedWhile) = :while
_step_kind(@nospecialize(x)) = throw(ArgumentError(
    "a scheduled program holds an instruction of type $(typeof(x)), which the printed form and " *
    "the checker do not know. Give it a kind in src/program_steps.jl."))

# :sequence. The steps in order.
_step_steps(x::ResolvedSequence) = x.instructions

# :compute and :call. The call the step makes, `outputs = kernel(inputs)`. A
# compute calls the equation of its quantity on that quantity's dependencies.
# For a quantity the graph does not have, or one without an equation, the
# kernel is `nothing`: the checker reports such a compute as a fault, so this
# cannot be `_resolved_call` of resolved_program.jl, which raises there. A
# kernel has a type of its own, so nothing here is compiled for it: the field
# is untyped and the constructor does not specialize.
struct _StepCall
    outputs::Vector{Symbol}
    kernel::Any
    inputs::Vector{Symbol}
    _StepCall(outputs::Vector{Symbol}, @nospecialize(kernel), inputs::Vector{Symbol}) = new(outputs, kernel, inputs)
end
_step_call(graph, x::ResolvedCall) = _StepCall(_julia_names(x.outputs), x.kernel, _julia_names(x.inputs))
function _step_call(graph, x::ResolvedCompute)
    equation = _graph_equation(graph, x.quantity)
    isnothing(equation) ? _StepCall(Symbol[x.quantity], nothing, Symbol[]) : equation
end

# :copy. A parallel copy: every source is read before any destination is set.
_step_copy(x::ResolvedPublish) = (; destinations=_julia_names(x.destinations), sources=_julia_names(x.sources))
# :set. A literal value.
_step_set(x::ResolvedConst) = (; destination=x.destination, value=x.value)
# :reserve. The layout of a value that does not exist yet, taken from `like`,
# or from the example value when `like` is `nothing`. It holds no value.
_step_reserve(x::ResolvedPlaceholder) = (; destination=x.destination, like=x.like)

# The regions of a control-flow step in program order, and the quantity that
# chooses between them or counts them: `_regions` and `_region_guard` of
# resolved_program.jl, for the four kinds of step that have regions.
const _StepControl = Union{ResolvedIf,ResolvedWhile,ResolvedRepeat,ResolvedPeelRepeat}
_step_regions(x::_StepControl) = _regions(x)
_step_guard(x::_StepControl) = _region_guard(x)
# The regions as a path goes through them, for the checker. The first trip of a
# loop of kind `:peel_repeat` is a region of its own here also where it runs the
# code of the later trips (`_step_regions` has that code once): the facts on the
# way into the loop hold on that trip only, and an instruction runs once there.
_step_walk(x::_StepControl) = _step_regions(x)
_step_walk(x::ResolvedPeelRepeat) = (:first => x.first, :body => x.body, :finish => x.finish, :empty => x.empty)
# Whether the first trip of a loop of kind `:peel_repeat` runs other code than the later ones.
_step_first_apart(x::ResolvedPeelRepeat) = !_rounds_alike(x)
# The loop index of a counted loop, or `nothing`. It is 1 in the first trip.
_step_index(x::Union{ResolvedRepeat,ResolvedPeelRepeat}) = x.index
# What a loop writes that its next trip or the code after it reads.
_step_carried(x::Union{ResolvedRepeat,ResolvedPeelRepeat,ResolvedWhile}) = _julia_names(x.carried)
_step_carried(::ResolvedIf) = Symbol[]
# What some region writes that the code after the step reads.
_step_merged(x::Union{ResolvedIf,ResolvedPeelRepeat}) = _julia_names(x.merged)
_step_merged(::Union{ResolvedRepeat,ResolvedWhile}) = Symbol[]

# The scheduled program itself.
_program_graph(p::ResolvedMethod) = _resolved_storage_graph(p)
_program_inputs(p::ResolvedMethod) = _julia_names(p.inputs)
_program_outputs(p::ResolvedMethod) = _julia_names(p.outputs)
_program_body(p::ResolvedMethod) = p.body
# The graph as the method declares it: without the cache flags, and with its
# second producers.
_program_method_graph(p::ResolvedMethod) = p.graph

# Each cache flag with the quantity it guards: the flag is true while that
# quantity is current. The scheduled program records the flags by name only,
# and the name holds the quantity (`_cache_flag!` in resolve_method.jl), so
# this reads it back from there, and raises when a name does not say.
function _program_flags(p::ResolvedMethod)
    guards = Pair{Symbol,Symbol}[]
    for flag in p.cache_flags
        guarded = _flag_quantity(p.graph.quantities, flag)
        isnothing(guarded) && throw(ArgumentError("cache flag $flag does not name the quantity it guards"))
        push!(guards, flag => guarded)
    end
    guards
end
# The quantity that the name of a cache flag holds, or `nothing` for any other name.
function _flag_quantity(quantities, flag::Symbol)
    found = match(r"^#current#(\d+)#"s, String(flag))
    index = isnothing(found) ? nothing : tryparse(Int, found.captures[1])
    !isnothing(index) && 1 <= index <= length(quantities) || return nothing
    guarded = quantities[index].name
    rest = String(flag)[ncodeunits(found.match)+1:end]
    rest == String(guarded) || startswith(rest, String(guarded) * "#") ? guarded : nothing
end

# The graph of quantities.
_graph_names(graph::MethodGraph) = Symbol[q.name for q in graph.quantities]
_graph_has(graph::MethodGraph, name::Symbol) = haskey(graph.index, name)
# The equation of a quantity as the call that computes it, or `nothing` for a
# stored quantity and for a name the graph does not have.
function _graph_equation(graph::MethodGraph, name::Symbol)
    i = get(graph.index, name, 0)
    i == 0 && return nothing
    q = graph.quantities[i]
    isnothing(q.kernel) ? nothing : _StepCall(Symbol[name], q.kernel, _julia_names(q.dependencies))
end
# Every quantity that is stale once one of `names` has a new value, in graph order.
function _graph_dependents(graph::MethodGraph, names)
    seen = _dependent_indices(graph, Int[graph.index[n] for n in names])
    Symbol[graph.quantities[i].name for i in graph.order if i in seen]
end
# Graph order, then the name: a `Dict` has no order to print in.
_graph_position(graph::MethodGraph, name::Symbol) = (get(graph.index, name, typemax(Int)), String(name))
# Each field that has a second producer, with the quantity that producer computes.
_graph_seconds(graph::MethodGraph) =
    sort!(Pair{Symbol,Symbol}[field => second for (field, second) in graph.seconds]; by=p -> _graph_position(graph, first(p)))
# The example values the graph carries for slots the compiler made.
_graph_examples(graph::MethodGraph) =
    sort!(Pair{Symbol,Any}[name => value for (name, value) in graph.implicit]; by=p -> _graph_position(graph, first(p)))
