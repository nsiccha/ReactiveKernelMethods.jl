"""An instruction whose reads have already been resolved to available values."""
abstract type ResolvedInstruction end

struct ResolvedSequence <: ResolvedInstruction
    instructions::Vector{ResolvedInstruction}
end
ResolvedSequence(xs::ResolvedInstruction...) = ResolvedSequence(ResolvedInstruction[xs...])

"""Evaluate this quantity's declared recipe from already materialized dependencies."""
struct ResolvedCompute <: ResolvedInstruction
    quantity::Symbol
end

"""Capture all inputs, call the binding once, then publish all outputs simultaneously."""
struct ResolvedCall <: ResolvedInstruction
    outputs::Tuple{Vararg{Symbol}}
    kernel::_MethodKernel
    inputs::Tuple{Vararg{Symbol}}
    # One constructor for every kernel and every count of names (the rule at the head of bindings.jl).
    Base.@nospecializeinfer ResolvedCall(@nospecialize(outputs::Tuple), @nospecialize(kernel), @nospecialize(inputs::Tuple)) =
        new(outputs, kernel, inputs)
end

"""A parallel copy. Sources refer to values before any destination is assigned."""
struct ResolvedPublish <: ResolvedInstruction
    destinations::Tuple{Vararg{Symbol}}
    sources::Tuple{Vararg{Symbol}}
end

struct ResolvedConst <: ResolvedInstruction
    destination::Symbol
    value::Union{Bool,Int,Float64}
end

"""
Reserve an unavailable value's layout for tuple-carry emitters; never evaluate its recipe.
`like` names an available quantity of the same layout. Otherwise `layout`
gives the sizes to read at entry. An opaque value can lack both.
"""
struct ResolvedPlaceholder <: ResolvedInstruction
    destination::Symbol
    like::Union{Nothing,Symbol}
    layout::Any
end
ResolvedPlaceholder(destination, like) = ResolvedPlaceholder(destination, like, nothing)
ResolvedPlaceholder(destination) = ResolvedPlaceholder(destination, nothing)

# The same walk for the scheduler, liveness, checker and emitters. A shape
# read is a use of the entry even when no equation reads its elements.
function _each_size_input(f, @nospecialize(x))
    if x isa Union{_EntryPath,_EntrySize}
        f(x)
    elseif x isa _AxisCalculation
        _each_size_input(f, x.left)
        _each_size_input(f, x.right)
    elseif x isa _AxesLayout
        _each_size_input(f, x.axes)
    elseif x isa _CholeskyLayout
        _each_size_input(f, x.factors)
    elseif x isa Union{Tuple,NamedTuple}
        foreach(v -> _each_size_input(f, v), x)
    end
    nothing
end
function _axis_inputs(x)
    names = Symbol[]
    _each_size_input(x) do axis
        push!(names, axis isa _EntrySize ? axis.array.name : axis.name)
    end
    unique!(names)
end
function _static_sizes(body)
    names = _EntryPath[]
    _each_instruction(body) do x
        x isa ResolvedPlaceholder || return
        _each_size_input(path -> path isa _EntryPath && push!(names, path), x.layout)
    end
    unique!(names)
    (; inputs=Symbol[x.name for x in names if isempty(x.fields)],
       fields=String[_entry_text(x) for x in names if !isempty(x.fields)])
end
_reserve_inputs(x::ResolvedPlaceholder) = isnothing(x.like) ?
    (isnothing(x.layout) ? () : _axis_inputs(x.layout)) : (x.like,)
_proven_layout(@nospecialize(x)) = x isa _AxesLayout ? all(!isnothing, x.axes) :
    x isa _CholeskyLayout ? _proven_layout(x.factors) :
    x isa Union{Tuple,NamedTuple} ? all(_proven_layout, x) : x isa Type

# A printed program cannot read a local variable that the code around a kernel assigns again. Julia reads it at each run
# (`reassigned` of `recipe_source`), and `printed` could only hold the value of now. ReactiveKernels refuses such a kernel
# too, and its words tell of a `Core.Box`. Only the equations count that the kernel runs for its results.
function _refuse_reassigned(program, printed::String)
    _each_instruction(program.body) do x
        x isa _ResolvedCalling || return
        kernel = _resolved_call(program.graph, x).kernel
        kernel isa MappedKernel && (kernel = kernel.kernel)
        kernel isa PureKernel && !isnothing(_reassigned_in(getfield(kernel, :spec))) || return
        found = _reassigned_in(ReactiveKernels.plan(getfield(kernel, :spec); have=getfield(kernel, :have),
            want=_name_tuple(getfield(kernel, :want))))
        isnothing(found) && return
        name, text = found
        throw(ArgumentError("`$text` reads `$name`, which gets more than one value around the kernel. Julia reads it when the " *
            "method runs, and $printed could only hold the value that it has now. Give that value a name of its own before the " *
            "kernel, as in `$(name)_now = $name`, or make it an input of the kernel"))
    end
end
function _reassigned_in(@nospecialize(equations))
    for entry in ReactiveKernels.recipe_inventory(equations)
        src = ReactiveKernels.recipe_source(entry.recipe)
        isnothing(src) || isempty(src.reassigned) || return first(src.reassigned), _text_said(src.body)
    end
    nothing
end

struct ResolvedIf <: ResolvedInstruction
    condition::Symbol
    yes::ResolvedSequence
    no::ResolvedSequence
    merged::Tuple{Vararg{Symbol}}
end

"""The count is read once. An optional index takes Julia's values 1 through count."""
struct ResolvedRepeat <: ResolvedInstruction
    count::Symbol
    index::Union{Nothing,Symbol}
    body::ResolvedSequence
    carried::Tuple{Vararg{Symbol}}
end

"""Counted loop with a distinct first iteration and separate zero and positive exits.

Capture `count` before either arm. A positive count executes `first` at
index 1, `body` at indices 2 through count, then `finish`. A zero count
executes only `empty`. The steady-state loop threads `carried`. Both
exits produce the quantities listed in `merged`.

`first` can be the same code as `body`: then only the two exits differ
(`_rounds_alike`). The meaning is the same, and a form that can prints the
round once.
"""
struct ResolvedPeelRepeat <: ResolvedInstruction
    count::Symbol
    index::Union{Nothing,Symbol}
    first::ResolvedSequence
    body::ResolvedSequence
    carried::Tuple{Vararg{Symbol}}
    empty::ResolvedSequence
    finish::ResolvedSequence
    merged::Tuple{Vararg{Symbol}}
end

"""Execute test first and after every body. Its writes are visible on both exits."""
struct ResolvedWhile <: ResolvedInstruction
    test::ResolvedSequence
    condition::Symbol
    body::ResolvedSequence
    carried::Tuple{Vararg{Symbol}}
end

"""A method specialized to an entry validity set and an ordered tuple of requested reads."""
struct ResolvedMethod
    graph::MethodGraph
    inputs::Tuple{Vararg{Symbol}}
    outputs::Tuple{Vararg{Symbol}}
    body::ResolvedSequence
    cache_flags::Tuple{Vararg{Symbol}}
    guarded::Tuple{Vararg{Symbol}}
end
# Compatibility for a program assembled by hand with the old constructor.
function ResolvedMethod(graph, inputs, outputs, body, flags)
    guarded = Tuple(n for n in (_flag_quantity(graph.quantities, f) for f in flags) if !isnothing(n))
    ResolvedMethod(graph, inputs, outputs, body, flags, guarded)
end
ResolvedMethod(graph, inputs, outputs, body) = ResolvedMethod(graph, inputs, outputs, body, ())

# The place among the program's inputs of an entry that a condition of the build names.
function _entry_index(program::ResolvedMethod, name::Symbol)
    i = findfirst(==(name), program.inputs)
    isnothing(i) && throw(ArgumentError(
        "$(_entry_reason(program.graph.conditions, name)), and $name is no input of this program"))
    i
end

# Compiler-owned Boolean slots never become authored graph quantities or public
# inputs. Only the resolved storage/emission views include them. The view keeps
# the lengths that the method's graph keeps (`_KeptLength`) and not its second
# producers (`seconds`). An instruction attached to the view is asked what one
# attached to the method's graph is, with one difference: a `Supply` of a name
# on the way of a length, which the method's graph takes, is refused over the
# view. Nothing makes a `MethodSpec` over the view.
function _resolved_storage_graph(program::ResolvedMethod)
    isempty(program.cache_flags) && return program.graph
    declared = copy(program.graph.declared)
    for flag in program.cache_flags
        declared[flag] = Bool
    end
    MethodGraph([program.graph.quantities; Quantity.(collect(program.cache_flags))];
        implicit=program.graph.implicit, lengths=program.graph.lengths, declared)
end

# The call an instruction makes. A `ResolvedCompute` calls its quantity's
# declared recipe on that quantity's dependencies.
const _ResolvedCalling = Union{ResolvedCompute,ResolvedCall}
_resolved_call(graph, x::ResolvedCall) = x
function _resolved_call(graph, x::ResolvedCompute)
    q = graph.quantities[graph.index[x.quantity]]
    ResolvedCall((q.name,), q.kernel, q.dependencies)
end

# Whether two pieces of a program are the same code, instruction for
# instruction. A kernel and a literal are compared by `===`, so two kernels
# that compute the same can count as different. That costs a copy of a round
# and is never wrong.
Base.@nospecializeinfer function _same_code(@nospecialize(a::ResolvedInstruction), @nospecialize(b::ResolvedInstruction))
    a === b && return true
    typeof(a) === typeof(b) || return false
    if a isa ResolvedSequence
        xs, ys = a.instructions, (b::ResolvedSequence).instructions
        length(xs) == length(ys) || return false
        for i in eachindex(xs)
            _same_code(xs[i], ys[i]) || return false
        end
        return true
    end
    for i in 1:nfields(a)
        x, y = getfield(a, i), getfield(b, i)
        (x isa ResolvedSequence ? _same_code(x, y::ResolvedSequence) : x === y) || return false
    end
    true
end

# Whether the first round of such a loop is the code of its later rounds. The
# scheduler sets a first round apart for two reasons and has one shape for
# both. A round reads something that only the way into the loop has, or only
# the end of a round: then the first round is other code. Or what follows the
# loop reads something that only a call without a round has, or only one with
# rounds: then the two exits differ and every round is the same code. No pass
# has to keep the two alike. Where one round is changed alone, the forms print
# both again.
_rounds_alike(x::ResolvedPeelRepeat) = _same_code(x.first, x.body)

# The regions of a control-flow instruction in program order, and the quantity
# that chooses between them or counts them.
_regions(::ResolvedInstruction) = ()
_regions(x::ResolvedIf) = (:if_true => x.yes, :if_false => x.no)
_regions(x::ResolvedWhile) = (:while_test => x.test, :while_body => x.body)
_regions(x::ResolvedRepeat) = (:repeat => x.body,)
_regions(x::ResolvedPeelRepeat) = (:first => x.first, :body => x.body, :finish => x.finish, :empty => x.empty)
_region_guard(x::Union{ResolvedIf,ResolvedWhile}) = x.condition
_region_guard(x::Union{ResolvedRepeat,ResolvedPeelRepeat}) = x.count
# The same as places of the program's text: a round that every trip of a
# counted loop runs is one place, `:repeat`, also where the loop has two exits.
_text_regions(x::ResolvedInstruction) = _regions(x)
_text_regions(x::ResolvedPeelRepeat) = _rounds_alike(x) ?
    (:repeat => x.body, :finish => x.finish, :empty => x.empty) : _regions(x)

# Visit every instruction under `x` in program order, each before its regions.
# This is for facts that hold whatever runs. An analysis that follows values
# through branches and loops has its own rule for each kind of instruction.
_each_instruction(f, x::ResolvedSequence) = foreach(i -> _each_instruction(f, i), x.instructions)
function _each_instruction(f, x::ResolvedInstruction)
    f(x)
    # The regions are a tuple whose length depends on the instruction. Saying so keeps
    # this function compiled when another package gives `foreach` a method for its own type.
    foreach(((_, body),) -> _each_instruction(f, body), _regions(x)::Tuple)
end

"""
    resolved_kernel_sites(program)

List each scheduled black-box call and its enclosing control-flow regions, in
program order. Each region is a pair of the region kind and its guard or count.
Under JAX batching, calls in a mapped conditional can execute on both arms.
These are static sites. A loop can execute one site many times.

The regions of a counted loop are `:repeat` for a round that every trip runs,
or `:first` and `:body` where the first trip runs other code than the later
ones, and `:finish` and `:empty` for what follows the last trip and what runs
without one. A site under `:repeat` is one place of the scheduled program and
of compiled Julia. Where the loop also has `:finish` and `:empty`, emitted C++
writes that round twice, for the first trip and for the later ones, and so
does emitted JAX if the round makes a value that the code after the loop reads
and that has none before the loop.
"""
function resolved_kernel_sites(program::ResolvedMethod)
    sites = NamedTuple{(:kernel, :regions),Tuple{Symbol,Tuple}}[]
    function visit(sequence, path)
        for node in sequence.instructions
            if node isa _ResolvedCalling
                k = _resolved_call(program.graph, node).kernel
                k isa BlackBoxKernel && push!(sites, (; kernel=k.name, regions=path))
            elseif node isa ResolvedSequence
                visit(node, path)
            else
                foreach(((kind, body),) -> visit(body, (path..., kind => _region_guard(node))), _text_regions(node))
            end
        end
    end
    visit(program.body, ())
    sites
end

# ---- `only_saves_work` ---------------------------------------------------

# Rebuild a body. `f` gets every instruction, a branch or a loop with its
# regions rebuilt, and returns the instructions that take its place.
function _rebuild(f, x::ResolvedSequence)
    out = ResolvedInstruction[]
    foreach(i -> append!(out, f(_rebuild(f, i))), x.instructions)
    ResolvedSequence(out)
end
_rebuild(f, x::ResolvedInstruction) = x
_rebuild(f, x::ResolvedIf) = ResolvedIf(x.condition, _rebuild(f, x.yes), _rebuild(f, x.no), x.merged)
_rebuild(f, x::ResolvedRepeat) = ResolvedRepeat(x.count, x.index, _rebuild(f, x.body), x.carried)
_rebuild(f, x::ResolvedWhile) = ResolvedWhile(_rebuild(f, x.test), x.condition, _rebuild(f, x.body), x.carried)
_rebuild(f, x::ResolvedPeelRepeat) = ResolvedPeelRepeat(x.count, x.index, _rebuild(f, x.first),
    _rebuild(f, x.body), x.carried, _rebuild(f, x.empty), _rebuild(f, x.finish), x.merged)

_guards(x::ResolvedInstruction) = false
_guards(x::ResolvedIf) = _is_guard(x.condition)
function _count_guards(program::ResolvedMethod)
    guards = 0
    _each_instruction(i -> _guards(i) && (guards += 1), program.body)
    guards
end

# Whether the value of `name` comes from a kernel that no target sees into (a
# `BlackBoxKernel`, as a rule the model): that kernel computes it, or it
# depends on a value that kernel computes.
function _reads_opaque(g, name::Symbol, seen=Set{Symbol}())
    name in seen && return false
    push!(seen, name)
    i = get(g.index, name, 0)
    i == 0 && return false
    q = g.quantities[i]
    isnothing(q.kernel) && return false
    q.kernel isa BlackBoxKernel || any(d -> _reads_opaque(g, d, seen), q.dependencies)
end
# The calls under `x` that no target sees into. A step that calls such a
# kernel is one. So is a step that can make such a kernel's value stale, since
# the next read of the quantity then makes the call: a step that clears the
# cache flag of a quantity whose value comes from that kernel, and a record
# copy that gives that flag the flag of its source, which may be false. The
# count is of steps, not of how often they run, and it errs toward more calls.
function _opaque_calls(graph, x)
    found = 0
    cached(flag) = (name = _flag_quantity(graph.quantities, flag); !isnothing(name) && _reads_opaque(graph, name))
    _each_instruction(x) do i
        if i isa _ResolvedCalling
            _step_call(graph, i).kernel isa BlackBoxKernel && (found += 1)
        elseif i isa ResolvedConst
            i.value === false && cached(i.destination) && (found += 1)
        elseif i isa ResolvedPublish
            found += count(cached, i.destinations)
        end
    end
    found
end
# Whether a target that does not test guards runs the statements of this one
# always. It does not where they make a call that no target sees into: every
# chain would pay for that call, and where chains wait for the model together,
# every chain would wait for a call it does not need. Such a guard stays a
# branch that every target tests. The other arm counts against the first: the
# scheduler may have moved what follows the branch into both.
_runs_always(graph, x::ResolvedInstruction) = _guards(x) && _opaque_calls(graph, x.yes) <= _opaque_calls(graph, x.no)
# The guards of a body unfolded: the first arm of each one that runs always
# (`every`: of each one) in the place of its branch. A guard is asked after
# the guards inside it, so a guard that stays a branch around a call of the
# model keeps the guard around it a branch too.
_unfold_guards(graph, x; every::Bool=false) = _rebuild(x) do i
    _guards(i) && (every || _runs_always(graph, i)) ? i.yes.instructions : ResolvedInstruction[i]
end
# Whether the guard `x` stays a branch that every target tests.
function _stays_tested(graph, x::ResolvedIf)
    unfolded = _unfold_guards(graph, ResolvedSequence(ResolvedInstruction[x])).instructions
    length(unfolded) == 1 && _guards(only(unfolded)) && only(unfolded).condition === x.condition
end

# The program of a target that does not test a guard: the guarded statements
# run always (`every`: also those that call the model, for the check of the
# claim). The scheduler has written them as the first arm of a branch that is
# right whichever arm runs, so that arm takes the branch's place. Nothing else
# reads the guard's condition (`check_program`), so its equation goes too,
# unless a branch that stays still tests it or the caller asked for its value.
function _run_guarded(program::ResolvedMethod; every::Bool=false)
    iszero(_count_guards(program)) && return program
    graph = _resolved_storage_graph(program)
    unfolded = _unfold_guards(graph, program.body; every)
    tested = Set{Symbol}(program.outputs)
    _each_instruction(i -> _guards(i) && push!(tested, i.condition), unfolded)
    body = _rebuild(unfolded) do i
        i isa ResolvedCompute && _is_guard(i.quantity) && !(i.quantity in tested) ? ResolvedInstruction[] : ResolvedInstruction[i]
    end
    body = _resolve_liveness(graph, body, program.outputs)
    ResolvedMethod(program.graph, program.inputs, program.outputs, body, program.cache_flags, program.guarded)
end

# For the interpreter only: one more guard was false.
struct _CountSkipped <: ResolvedInstruction
    count::Base.RefValue{Int}
end
_execute_resolved!(values, graph, node::_CountSkipped) = (node.count[] += 1; nothing)

# ReactiveKernels owns the name (since its 0.2.281, which the floor is past),
# and the name exported here is its binding: two packages must not export two
# functions of one name. A method's text is read by name. Its docstring speaks
# of the text of a kernel; what the mark means in a method of a state is said
# in the docstring of `check_only_saves_work`.
using ReactiveKernels: only_saves_work

"""
    check_only_saves_work(program, args...) -> (; guards, skipped, differ)

Test the claim of every [`only_saves_work`](@ref) in a scheduled program on
the entry values `args` (as for [`run_resolved`](@ref)).

    if only_saves_work(condition)
        statements
    end

In a method of a state this is the author's word that `statements` change no
result of the method when `condition` is false: skipping them only saves work.
The name is ReactiveKernels'; its own docstring says what it means in the text
of a kernel. In a method:

- Compiled Julia (`prepare_julia`) and the interpreters test the condition and
  skip the statements.
- Emitted JAX does not test it and runs the statements always. Under
  `jax.vmap` a branch computes both of its sides where every chain has its own
  condition, so a test would save nothing there. The emitted text is the same
  for one chain and for many.
- A closed `resolved_kernel` keeps the condition. Native execution, C,
  C++ and WebAssembly test it. The JAX printer takes the first arm for
  a dynamic condition. A static condition can select its arm when tracing.
- `resolved_procedure` keeps the statements without the test, including
  when the procedure is cut at a model call.
- Statements that call a kernel no target sees into (a `BlackBoxKernel`, as a
  rule the model), or that write what its value depends on, are the
  exception: run always, they would cost a call of that kernel at every pass.
  Every target tests such a guard as an ordinary `if`, and the printed program
  says so on the line of the branch.

No emitter can check the claim. This function tests it on the values it is
given. The interpreter runs the program twice: once it tests each guard, as
compiled Julia does, and once it runs the guarded statements always, as
emitted JAX does.

- `guards`: how many guarded branches the program has. With none, nothing
  runs.
- `skipped`: how often a guard was false in the first run. With 0 these
  values did not exercise the claim, so run it on entry values on which the
  condition is false at least once.
- `differ`: the outputs that are not `isequal` between the two runs. The
  claim held on these values if it is empty.

Statements whose results agree only to rounding are not this construct: write
an ordinary `if`, which every target tests. The statements must also be able
to run where the condition is false: an index out of range, a runtime check
that fails or a loop that needs the condition to end is an error on the
targets that run them always, and this function then throws, or does not
return, instead of reporting.

The form is fixed: no `else`, no `return`, `break` or `continue` in the
statements, and no other use of the name in a method.

For a transition `s` of `compile_state_transition` the program is `s.program`
and its entry values are `(s.inputs[n] for n in s.program.inputs)`.
"""
function check_only_saves_work(program::ResolvedMethod, args...)
    guards = _count_guards(program)
    iszero(guards) && return (; guards, skipped=0, differ=Symbol[])
    skipped = Ref(0)
    counting = _rebuild(program.body) do i
        _guards(i) || return ResolvedInstruction[i]
        no = ResolvedSequence(ResolvedInstruction[i.no.instructions; _CountSkipped(skipped)])
        ResolvedInstruction[ResolvedIf(i.condition, i.yes, no, i.merged)]
    end
    tested = run_resolved(ResolvedMethod(program.graph, program.inputs, program.outputs, counting, program.cache_flags, program.guarded),
        map(deepcopy, args)...)
    always = run_resolved(_run_guarded(program; every=true), map(deepcopy, args)...)
    differ = Symbol[n for (n, a, b) in zip(program.outputs, tested, always) if !isequal(a, b)]
    (; guards, skipped=skipped[], differ)
end

"""
    run_resolved(program, args...; prototypes=nothing) -> Tuple

Execute a resolved method with the exact entry values in `program.inputs`
order. Return the requested values in `program.outputs` order. All recipe
calls are explicit in the instruction stream. This reference interpreter
keeps the ordinary kernel and publication semantics of [`run!`](@ref), and
like it refuses entries for which a branch that the build decided would go
the other way. Like `run!` it keeps its own copy of each array that a black
box returns, so a bound function may fill and return the same array at
every call.

`prototypes` gives an example of each quantity by name, as for
[`prepare_julia`](@ref). With them the run refuses a number that the method
makes in another type than its prototype's, as every other way of running
the method does. A quantity that they leave out is not checked.
"""
function run_resolved(program::ResolvedMethod, args...; prototypes=nothing)
    conditions = _conditions_at_entry(program.graph, program.inputs)
    if !isempty(conditions)
        length(program.inputs) == length(args) || throw(DimensionMismatch("resolved value count"))
        _check_entry(conditions, name -> args[_entry_index(program, name)])
    end
    graph = _resolved_storage_graph(program)
    values = Vector{Any}(undef, length(graph.quantities))
    numbers = nothing
    if !isnothing(prototypes)
        prototype = _Prototypes(prototypes)
        _check_number_types(program, prototype)
        foreach((n, x) -> _check_entry_number(n, prototype(n), x), program.inputs, args)
        numbers = _graph_numbers(graph, prototype)
    end
    isempty(program.cache_flags) && isnothing(numbers) || (values = _RunValues(values, !isempty(program.cache_flags), numbers))
    _store_resolved!(values, graph, program.inputs, args)
    _execute_resolved!(values, graph, program.body)
    _resolved_values(values, graph, program.outputs)
end

_execute_resolved!(values, graph, ::ResolvedPlaceholder) = nothing

_resolved_values(values, graph, names) = map(name -> values[graph.index[name]], names)

function _store_resolved!(values, graph, names, result::Tuple)
    length(names) == length(result) || throw(DimensionMismatch("resolved value count"))
    for (name, value) in zip(names, result)
        values[graph.index[name]] = value
    end
end

function _execute_resolved!(values, graph, node::ResolvedSequence)
    for instruction in node.instructions
        _execute_resolved!(values, graph, instruction)
    end
end

function _execute_resolved!(values, graph, node::_ResolvedCalling)
    call = _resolved_call(graph, node)
    args = _resolved_values(values, graph, call.inputs)
    # The table's own copy of what a black box returns, as a state keeps it (`_kept`, state.jl).
    result = _kept(call.kernel, _number_call(_run_numbers(values), graph, call.kernel, call.outputs, args), args)
    _store_resolved!(values, graph, call.outputs, length(call.outputs) == 1 ? (result,) : _results_by_place(call.kernel, result))
end

function _execute_resolved!(values, graph, node::ResolvedPublish)
    snapshot = _resolved_values(values, graph, node.sources)
    _store_resolved!(values, graph, node.destinations, snapshot)
end

# A program with cache flags copies a field whether or not it is current, and
# the flag that travels with the copy says which. A field that was never
# computed has no value here; its copy gets `_NeverComputed`, which no kernel
# accepts. A program without flags copies only what is current, and stops at a
# copy of a quantity without a value like at any other read of one.
struct _NeverComputed end
# The values of a run of a program with flags, or with prototypes: `numbers` is what its results are held to.
struct _RunValues
    values::Vector{Any}
    flagged::Bool
    numbers::Union{Nothing,Vector{Any}}
end
Base.getindex(v::_RunValues, i) = v.values[i]
Base.setindex!(v::_RunValues, value, i) = (v.values[i] = value)
_run_numbers(values) = nothing
_run_numbers(values::_RunValues) = values.numbers
function _execute_resolved!(values::_RunValues, graph, node::ResolvedPublish)
    snapshot = map(node.sources) do name
        i = graph.index[name]
        values.flagged && !isassigned(values.values, i) ? _NeverComputed() : values.values[i]
    end
    _store_resolved!(values, graph, node.destinations, snapshot)
end

function _execute_resolved!(values, graph, node::ResolvedConst)
    values[graph.index[node.destination]] = node.value
end

function _execute_resolved!(values, graph, node::ResolvedIf)
    arm = values[graph.index[node.condition]] ? node.yes : node.no
    _execute_resolved!(values, graph, arm)
end

function _repeat_region!(values, graph, body, index, range)
    for i in range
        index === nothing || (values[graph.index[index]] = i)
        _execute_resolved!(values, graph, body)
    end
end

function _execute_resolved!(values, graph, node::ResolvedRepeat)
    count = _repeat_count(values[graph.index[node.count]])
    _repeat_region!(values, graph, node.body, node.index, 1:count)
end

function _execute_resolved!(values, graph, node::ResolvedPeelRepeat)
    count = _repeat_count(values[graph.index[node.count]])
    if iszero(count)
        _execute_resolved!(values, graph, node.empty)
    else
        first_index = first(1:count)
        node.index === nothing || (values[graph.index[node.index]] = first_index)
        _execute_resolved!(values, graph, node.first)
        _repeat_region!(values, graph, node.body, node.index, 2:count)
        _execute_resolved!(values, graph, node.finish)
    end
end

function _execute_resolved!(values, graph, node::ResolvedWhile)
    while true
        _execute_resolved!(values, graph, node.test)
        values[graph.index[node.condition]] || break
        _execute_resolved!(values, graph, node.body)
    end
end
