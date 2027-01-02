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
# never a name of the program, and no two names share one. The names `reserved`
# are the caller's own, and are spelled so too.
function _procedure_names(names; reserved=())
    spelled = Dict{Symbol,Symbol}(n => n for n in names if _plain_name(n) && n ∉ reserved)
    taken = Set{Symbol}(values(spelled))
    for n in names
        haskey(spelled, n) && continue
        spelled[n] = _fresh_name!(taken, Symbol("v_", replace(String(n), r"[^A-Za-z0-9_]" => "_")))
    end
    spelled, taken
end

# `n` values as one tuple. A kernel with several results gives the form one
# name for each; a method that keeps them under one name has them as a tuple.
# The kernels for two to eight values are made with the package. One for more
# values is made where the first method needs it (`_tuple_of`).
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

# A number as a number of the type of `like`: what Julia does where a value is
# stored in an entry of another number type. And the numbers of an array, for
# a row or a column that is stored in an array of another number type.
@kernel _number_like(like, x) = begin
    result = oftype(like, x)
end
@kernel _numbers_like(like, x) = begin
    result = oftype.(like, x)
end

# A kernel of one equation, `result = value`, over the given arguments. The
# test at entry calls four of them (`_entry_callee`), each made where the first
# method needs it: a method that decided no branch by a size makes none.
_entry_kernel(arguments::Vector{Symbol}, @nospecialize(value)) = ReactiveKernels.KernelSpec(
    Expr(:(=), Expr(:call, :at_entry, arguments...), Expr(:block, Expr(:(=), :result, value))); mod=@__MODULE__)
# The comparisons a size is tested by (`_SIZE_OPPOSITES`, kernel_static.jl), and the name of the callee of each.
const _ENTRY_COMPARISONS = Dict{Symbol,Symbol}(:(==) => :sizes_equal, :(!=) => :sizes_differ, :< => :size_below,
    :(<=) => :size_at_most, :> => :size_above, :(>=) => :size_at_least)
# The field `n` of a record (`:field`), the length of an array (`:length`), its
# size along the axis `n` (`:size`), and the comparison `n` of two sizes (`:compared`).
function _entry_callee(kind::Symbol, @nospecialize(n))
    if kind === :extent
        expr = n === :compatible ? :((a == b) | (a == 1) | (b == 1)) :
            n === :broadcast ? :(ifelse(a == 1, b, a)) : Expr(:call, n, :a, :b)
        return ReactiveKernels.KernelCallee(_entry_kernel(Symbol[:a, :b], expr);
            have=(:a, :b), want=(:result,), name=:extent_at_entry)
    end
    kind === :compared && return ReactiveKernels.KernelCallee(_entry_kernel(Symbol[:a, :b], Expr(:call, n, :a, :b));
        have=(:a, :b), want=(:result,), name=_ENTRY_COMPARISONS[n::Symbol])
    value, name = kind === :field ? (Expr(:., :x, QuoteNode(n)), :field_at_entry) :
        kind === :length ? (Expr(:call, :length, :x), :length_at_entry) :
        (Expr(:call, :size, :x, n), :size_at_entry)
    ReactiveKernels.KernelCallee(_entry_kernel(Symbol[:x], value); have=(:x,), want=(:result,), name)
end

# The kernel that makes one tuple of `n` values: the package's own for up to
# eight, and past the eighth a kernel of the same one equation over `n`
# arguments. `_own_callee` asks once for each `n` in a session.
function _tuple_of(n::Int)
    haskey(_TUPLE_OF, n) && return _TUPLE_OF[n]
    arguments = Symbol[Symbol(:x, i) for i in 1:n]
    _entry_kernel(arguments, Expr(:tuple, arguments...))
end

# The kernels of this package that the converter adds to a method, or meets in
# every one: the read of field `i` (`:part`), the tuple of `n` values
# (`:tuple`), a number or the numbers of an array as those of another type
# (`:number` and `:numbers`, one callee for each pair of types, because a
# printer may want one signature for a callee), and the reads and comparisons
# of the test at entry (`_entry_callee`, one callee for each type read). Each
# is one callee for the whole session.
const _OWN_CALLEES = Dict{Any,Procedures.Callee}()
const _OWN_CALLEES_LOCK = ReentrantLock()
function _own_callee(kind::Symbol, which...)
    lock(_OWN_CALLEES_LOCK) do
        get!(_OWN_CALLEES, (kind, which...)) do
            n = first(which)
            kind === :part ? ReactiveKernels.KernelCallee(_TUPLE_PARTS[n];
                    have=(:x,), want=(:result,), name=Symbol(:part_, n)) :
            kind === :tuple ? ReactiveKernels.KernelCallee(_tuple_of(n);
                    have=ntuple(i -> Symbol(:x, i), n), want=(:result,), name=Symbol(:tuple_of_, n)) :
            kind === :number ? ReactiveKernels.KernelCallee(_number_like;
                    have=(:like, :x), want=(:result,), name=:number_like) :
            kind === :numbers ? ReactiveKernels.KernelCallee(_numbers_like;
                    have=(:like, :x), want=(:result,), name=:numbers_like) :
                _entry_callee(kind, n)
        end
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
    # open call by name, and for each field read past the eighth.
    kernels::Dict{Any,Procedures.Callee}
    mapped::Dict{Any,Procedures.Callee}
    externals::Dict{Symbol,Procedures.External}
    parts::Dict{Int,Procedures.Callee}
    # The joint results the procedure keeps as their fields, each with the
    # names of the fields (`_split_joints!`).
    joints::Dict{Symbol,Vector{Symbol}}
    # Types the form cannot find from a step: a reserve without `like`, a
    # literal of another number type than its name.
    types::Dict{Symbol,Type}
end

# An instruction keeps its names as a tuple, whose type holds its length. The
# converter walks them as vectors (`_julia_names`), so that one compiled copy
# of each of its functions serves every instruction, as the rule at the head
# of bindings.jl has it.
_procedure_name(b::_ProcedureBuilder, n::Symbol) = b.names[n]
_procedure_name(b::_ProcedureBuilder, ::Nothing) = nothing
_procedure_name(b::_ProcedureBuilder, ns::Vector{Symbol}) = Symbol[b.names[n] for n in ns]
Base.@nospecializeinfer _procedure_name(b::_ProcedureBuilder, @nospecialize(ns::Tuple)) =
    _procedure_name(b, _julia_names(ns))
_procedure_fresh!(b::_ProcedureBuilder, base::Symbol) = _fresh_name!(b.taken, base)
# The scheduler's list of what a branch joins or a loop carries. A joint that
# is kept as its fields is listed as those.
Base.@nospecializeinfer function _procedure_hint(b::_ProcedureBuilder, @nospecialize(ns::Tuple))
    b.hints || return nothing
    listed = Symbol[]
    for n in _julia_names(ns)
        fields = get(b.joints, n, nothing)
        fields === nothing ? push!(listed, b.names[n]) : append!(listed, fields)
    end
    listed
end
function _procedure_example(b::_ProcedureBuilder, n::Symbol, why)
    haskey(b.prototypes, n) || throw(ArgumentError(
        "$why needs an example value for $n; its type is not inferred"))
    typeof(b.prototypes[n])
end
_procedure_declare!(b::_ProcedureBuilder, n::Symbol, T::Type) = (b.types[b.names[n]] = T)

# The types the procedure declares, once its steps are made. A source that is
# no input is a name the procedure computes, and it would take the type of its
# first assignment whatever its example value is. So the example's type is
# declared for it, and ReactiveKernels refuses a step that assigns the name
# another type, as it does for an input. A type can be declared only for a
# name that a step assigns, and a name that a joint is kept under is none
# where the joint is kept as its fields. The index of a loop is an `Int`
# whatever its example is (`_procedure_count!`), and a type that a step has
# declared (a literal's, a reserved slot's) stays.
function _procedure_types!(b::_ProcedureBuilder, program::ResolvedMethod, steps)
    assigned = Set{Symbol}()
    for step in steps
        Procedures.assigned_in(step, assigned)
    end
    unheld = Set{Symbol}(_julia_names(program.inputs))
    _each_instruction(program.body) do x
        if x isa Union{ResolvedRepeat,ResolvedPeelRepeat}
            index = x.index
            index === nothing || push!(unheld, index)
        end
    end
    for q in program.graph.quantities
        n = q.name
        q.kernel === nothing && n ∉ unheld && haskey(b.prototypes, n) && !haskey(b.joints, n) || continue
        b.names[n] in assigned && !haskey(b.types, b.names[n]) && _procedure_declare!(b, n, typeof(b.prototypes[n]))
    end
    b.types
end

# --- callees ------------------------------------------------------------------------

# Whether `prepared` is a `PreparedKernel` whose input and output ports match
# `have` and `want` in order, so `KernelCallee` can reuse it without preparing
# the cut again.
Base.@nospecializeinfer function _same_port_names(@nospecialize(values::Tuple), names::Vector{Symbol})
    nfields(values) == length(names) || return false
    for i in eachindex(names)
        (getfield(values, i)::ReactiveKernels.Value).name === names[i] || return false
    end
    true
end
function _same_port_names(values::Vector, names::Vector{Symbol})
    length(values) == length(names) || return false
    for i in eachindex(names)
        (values[i]::ReactiveKernels.Value).name === names[i] || return false
    end
    true
end
_same_port_names(@nospecialize(values), names::Vector{Symbol}) = false

Base.@nospecializeinfer function _prepared_matches(@nospecialize(prepared), have::Vector{Symbol}, want::Vector{Symbol})
    prepared isa ReactiveKernels.PreparedKernel || return false
    _same_port_names(ReactiveKernels.inputs(prepared), have) &&
        _same_port_names(ReactiveKernels.outputs(prepared), want)
end

# A kernel of the method is the cut of its specification from its HAVE names to
# its WANT names. Passing `k.prepared` to `KernelCallee` reuses the kernel that
# `PureKernel` already prepared instead of preparing that cut again; caching the
# resulting callee in `PureKernel.callee` preserves callee identity across
# procedures and avoids repeated cut extraction.
#
# These functions handle a kernel of every type a method has. As the builders
# in bindings.jl, they take one as `@nospecialize`, let no closure capture it
# and walk its names as vectors, so that Julia compiles each of them once and
# not once for each kernel.
Base.@nospecializeinfer function _kernel_callee(@nospecialize(k::PureKernel), @nospecialize(spec),
        have::Vector{Symbol}, want::Vector{Symbol})
    slot = getfield(k, :callee)
    kept = @atomic slot.callee
    kept === nothing || return kept::Procedures.Callee
    prepared = getfield(k, :prepared)
    reused = _prepared_matches(prepared, have, want) ? prepared : nothing
    callee = ReactiveKernels.KernelCallee(spec; have=Tuple(have), want=Tuple(want),
        prepared=reused)::Procedures.Callee
    @atomic slot.callee = callee
    callee
end

# The field a kernel reads from its one input, where it is a field read `x[i]`
# of this package (`_tuple_part`); else nothing. The read is known by its
# specification, which is one object for each index in a session.
Base.@nospecializeinfer function _part_index(@nospecialize(kernel))
    kernel isa PureKernel || return nothing
    spec = getfield(kernel, :spec)
    for i in eachindex(_TUPLE_PARTS)
        _TUPLE_PARTS[i] === spec && return i
    end
    lock(_TUPLE_PARTS_LOCK)
    try
        for (i, part) in _TUPLE_PARTS_PAST
            part === spec && return i
        end
    finally
        unlock(_TUPLE_PARTS_LOCK)
    end
    nothing
end

Base.@nospecializeinfer function _procedure_kernel!(b::_ProcedureBuilder, @nospecialize(k::PureKernel))
    part = _part_index(k)
    part === nothing || return _procedure_part!(b, part)
    spec, wanted = getfield(k, :spec), getfield(k, :want)
    have = _symbol_names(getfield(k, :have))
    want = wanted isa Symbol ? Symbol[wanted] : _symbol_names(wanted)
    spec isa ReactiveKernels.KernelSpec && !isnothing(have) && !isnothing(want) || throw(ArgumentError(
        "$(b.entry) lowers a PureKernel of a KernelSpec with named HAVE and WANT ports, not " *
        "$(nameof(typeof(spec))) from $(getfield(k, :have)) to $wanted"))
    # Kernels of one cut share one callee within a procedure.
    key = (objectid(spec), have, want)
    callee = get(b.kernels, key, nothing)
    callee === nothing || return callee
    b.kernels[key] = _kernel_callee(k, spec, have, want)
end
Base.@nospecializeinfer function _procedure_kernel!(b::_ProcedureBuilder, @nospecialize(k::MappedKernel))
    inner = _procedure_kernel!(b, getfield(k, :kernel))
    key = (objectid(inner), collect(Bool, getfield(k, :mapped)))
    callee = get(b.mapped, key, nothing)
    callee === nothing || return callee
    b.mapped[key] = Procedures.Mapped(inner; mapped=last(key))
end

# The number of results a kernel hands the method. One result is handed as it
# is, whether its WANT name was given alone or in a tuple; several are handed
# as one tuple. A mapped kernel hands them as its kernel does, each stacked.
Base.@nospecializeinfer function _procedure_results(@nospecialize(k::Union{PureKernel,MappedKernel}))
    k isa MappedKernel && return _procedure_results(getfield(k, :kernel))
    want = getfield(k, :want)
    want isa Symbol ? 1 : length(want)::Int
end

# The callee that reads field `i`. Past the eighth it is made for the procedure.
_procedure_part!(b::_ProcedureBuilder, i::Int) = i <= length(_TUPLE_PARTS) ? _own_callee(:part, i) :
    get!(() -> ReactiveKernels.KernelCallee(_tuple_part(i).spec; have=(:x,), want=(:result,)), b.parts, i)

# The kernel a call runs: a black box with a binding is the kernel bound.
Base.@nospecializeinfer function _procedure_bound(b::_ProcedureBuilder, @nospecialize(kernel))
    kernel isa BlackBoxKernel && haskey(b.bindings, getfield(kernel, :name)) || return kernel
    bound = b.bindings[getfield(kernel, :name)]
    bound isa PureKernel || throw(ArgumentError(
        "$(b.entry) binding $(getfield(kernel, :name)) must be a PureKernel with an explicit HAVE/WANT boundary"))
    bound
end

# --- joint results ------------------------------------------------------------------

# A method that keeps the several results of a kernel under one name has them
# as a tuple, and reads each with a field read `x[i]`. The form names every
# result of a call, so the tuple is needed only where the method reads the
# joint as one value. `_split_joints!` finds the joints that it never does.
# Such a joint is its fields in the procedure: a call assigns them, and a field
# read is an assignment of the field. The target's value and gradient, which
# every leapfrog step computes, are the common case.
#
# A joint is kept as its fields when
#   - every step that assigns it is a call of a kernel with the same number of
#     results, more than one, that assigns it alone;
#   - every step that reads it is a field read of this package, of one of
#     those results;
#   - it is no input and no output of the method; and
#   - none of the names its fields are read into is an array the method
#     updates by slices: an assignment would bar that array from being written
#     in place, where the field read lets ReactiveKernels copy it once.
# These hold or fail whatever path runs, so the instructions are visited in
# any order.
struct _JointUse
    # Each joint with the number of its results, and the joints in program order.
    results::Dict{Symbol,Int}
    order::Vector{Symbol}
    # The names the fields of a joint are read into, and the last field read.
    reads::Dict{Symbol,Vector{Symbol}}
    last::Dict{Symbol,Int}
    # The names that some step needs as one value.
    whole::Set{Symbol}
    # The arrays that the method updates by slices under their own name.
    updated::Set{Symbol}
end

Base.@nospecializeinfer function _joint_use!(use::_JointUse, b::_ProcedureBuilder, @nospecialize(kernel),
        inputs::Vector{Symbol}, outputs::Vector{Symbol})
    kernel = _procedure_bound(b, kernel)
    part = _part_index(kernel)
    if part !== nothing && length(inputs) == 1 && length(outputs) == 1
        joint = only(inputs)
        push!(get!(Vector{Symbol}, use.reads, joint), only(outputs))
        use.last[joint] = max(get(use.last, joint, 0), part)
    else
        union!(use.whole, inputs)
    end
    if kernel isa Union{PureKernel,MappedKernel} && length(outputs) == 1 && _procedure_results(kernel) > 1
        joint, n = only(outputs), _procedure_results(kernel)
        haskey(use.results, joint) || push!(use.order, joint)
        get!(use.results, joint, n) == n || push!(use.whole, joint)
    else
        union!(use.whole, outputs)
    end
    # A slice replaced under the array's own name, as `_updates_array` has it.
    kernel isa _ReplaceSlice && length(outputs) == 1 && only(outputs) === first(inputs) &&
        push!(use.updated, first(inputs))
    nothing
end

function _split_joints!(b::_ProcedureBuilder, program::ResolvedMethod)
    use = _JointUse(Dict{Symbol,Int}(), Symbol[], Dict{Symbol,Vector{Symbol}}(), Dict{Symbol,Int}(),
        Set{Symbol}(_julia_names(program.inputs)), Set{Symbol}())
    union!(use.whole, _julia_names(program.outputs))
    _each_instruction(program.body) do x
        if x isa _ResolvedCalling
            call = _resolved_call(b.graph, x)
            _joint_use!(use, b, call.kernel, _julia_names(call.inputs), _julia_names(call.outputs))
        elseif x isa ResolvedPublish
            union!(use.whole, _julia_names(x.sources))
            union!(use.whole, _julia_names(x.destinations))
        elseif x isa ResolvedConst
            push!(use.whole, x.destination)
        elseif x isa ResolvedPlaceholder
            push!(use.whole, x.destination)
            x.like === nothing || push!(use.whole, x.like)
        elseif x isa Union{ResolvedIf,ResolvedWhile}
            push!(use.whole, x.condition)
        elseif x isa Union{ResolvedRepeat,ResolvedPeelRepeat}
            push!(use.whole, x.count)
            x.index === nothing || push!(use.whole, x.index)
        end
    end
    for joint in use.order
        n = use.results[joint]
        (joint in use.whole || get(use.last, joint, 0) > n) && continue
        any(in(use.updated), get(use.reads, joint, ())) && continue
        b.joints[joint] = Symbol[_procedure_fresh!(b, Symbol(b.names[joint], :_, i)) for i in 1:n]
    end
    b
end

# --- calls --------------------------------------------------------------------------

# A method takes a kernel's results as its interpreter does: one output is the
# value the kernel returns, several are the fields of the tuple it returns. The
# form has one output for each WANT name. Where the two differ, a kernel of
# this package builds the tuple or reads the field, unless the joint is kept as
# its fields (`_split_joints!`).
Base.@nospecializeinfer function _procedure_call!(out, b::_ProcedureBuilder,
        @nospecialize(kernel::Union{PureKernel,MappedKernel}), inputs::Vector{Symbol}, outputs::Vector{Symbol},
        binding::Union{Nothing,Symbol}=nothing)
    part = _part_index(kernel)
    if part !== nothing && length(inputs) == 1 && haskey(b.joints, only(inputs))
        # A field of a joint that is kept as its fields is that field.
        return push!(out, Procedures.Assign(_procedure_name(b, outputs), Symbol[b.joints[only(inputs)][part]]))
    end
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
        fields = get(b.joints, only(outputs), nothing)
        if fields === nothing
            # Several results under one name that is read as a whole: a tuple.
            fields = Symbol[_procedure_fresh!(b, Symbol(only(assigned), :_, i)) for i in 1:results]
            push!(out, Procedures.Call(fields, callee, read))
            push!(out, Procedures.Call(assigned, _own_callee(:tuple, results), fields))
        else
            push!(out, Procedures.Call(fields, callee, read))
        end
    else
        if length(assigned) != results
            who = isnothing(binding) ? "the kernel" : "the binding `$binding`"
            throw(ArgumentError("$(b.entry): the call assigns $(length(assigned)) values but $who returns $results results. " *
                "Its destinations in the compiled method are $(Tuple(outputs))."))
        end
        push!(out, Procedures.Call(assigned, callee, read))
    end
    out
end

# A black box without a binding stays an open call: a typed signature under
# its binding name, which whoever runs or cuts the procedure supplies. Its
# types are those of the example values. Keep the binding name when handing
# a bound call on, so a mismatch can identify the call.
Base.@nospecializeinfer function _procedure_call!(out, b::_ProcedureBuilder, @nospecialize(k::BlackBoxKernel),
        inputs::Vector{Symbol}, outputs::Vector{Symbol})
    name = getfield(k, :name)
    bound = _procedure_bound(b, k)
    bound isa PureKernel && return _procedure_call!(out, b, bound, inputs, outputs, name)
    b.open || throw(ArgumentError(
        "$(b.entry) needs an RK graph binding for $name; native/JAX callables cannot be emitted"))
    why = "the open call $name"
    taken = Type[_procedure_example(b, n, why) for n in inputs]
    given = Type[_procedure_example(b, n, why) for n in outputs]
    callee = get!(() -> Procedures.External(name; inputs=taken, outputs=given), b.externals, name)
    callee.inputs == taken && callee.outputs == given || throw(ArgumentError(
        "the open call $name is made with two signatures, $(Tuple(callee.inputs)) to " *
        "$(Tuple(callee.outputs)) and $(Tuple(taken)) to $(Tuple(given)); an open call has one for its name"))
    push!(out, Procedures.Call(_procedure_name(b, outputs), callee, _procedure_name(b, inputs)))
end

# Indexed storage is a step of the form: one whole slice read or replaced.
_procedure_call!(out, b::_ProcedureBuilder, k::_ReadSlice{D}, inputs::Vector{Symbol},
        outputs::Vector{Symbol}) where {D} = push!(out,
    Procedures.ReadSlice(only(_procedure_name(b, outputs)), _procedure_name(b, inputs)...;
        dimension=D, origin=k.origin))
function _procedure_call!(out, b::_ProcedureBuilder, k::_ReplaceSlice{D}, inputs::Vector{Symbol},
        outputs::Vector{Symbol}) where {D}
    array, index, value = inputs
    stored = _procedure_entry!(out, b, array, value)
    push!(out, Procedures.ReplaceSlice(only(_procedure_name(b, outputs)), b.names[array], b.names[index], stored;
        dimension=D, origin=k.origin, add=k.add))
end
# The value a store writes. Julia converts what is stored in an array of
# another number type, entry by entry, and so did the kernel text this package
# printed. The form stores a value of the entries' own type, so the conversion
# is a step here: a number as a number of that type (`_number_like`) for an
# entry of a vector, and the numbers of an array (`_numbers_like`) for a row,
# a column or any other slice. It is added where the example values say that
# real numbers go into an array of another floating-point type. Every other
# store of another type is left as it is, and the form's check refuses it:
# into integer or Boolean entries, where Julia stores only what is whole, and
# wherever one of the two example values is missing.
function _procedure_entry!(out, b::_ProcedureBuilder, array::Symbol, value::Symbol)
    name = b.names[value]
    haskey(b.prototypes, array) && haskey(b.prototypes, value) || return name
    entries, v = b.prototypes[array], b.prototypes[value]
    entries isa AbstractArray || return name
    # The element type is asked of the type: packages define `eltype` for values
    # of their own types, and a call of it on a value of unknown type is dropped
    # from the package image when such a package loads.
    E = eltype(typeof(entries))
    E <: AbstractFloat && isconcretetype(E) || return name
    kind = if ndims(entries) == 1
        v isa Real && isbits(v) && typeof(v) !== E ? :number : nothing
    elseif v isa AbstractArray && ndims(v) == ndims(entries) - 1
        V = eltype(typeof(v))
        V !== E && V <: Real && isbitstype(V) ? :numbers : nothing
    else
        nothing
    end
    kind === nothing && return name
    like, converted = _procedure_fresh!(b, Symbol(name, :_entry_type)), _procedure_fresh!(b, Symbol(name, :_entry))
    # The literal 0.0 has the entries' type where that is declared.
    E === Float64 || (b.types[like] = E)
    push!(out, Procedures.Literal(like, 0.0))
    push!(out, Procedures.Call(converted, _own_callee(kind, E, typeof(v)), Symbol[like, name]))
    converted
end
Base.@nospecializeinfer _procedure_call!(out, b::_ProcedureBuilder, @nospecialize(kernel), inputs::Vector{Symbol},
        outputs::Vector{Symbol}) = throw(ArgumentError(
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
    _procedure_call!(out, b, call.kernel, _julia_names(call.inputs), _julia_names(call.outputs))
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
# Reuse the entry projection and size kernels. Reserve accepts literal sizes,
# integer names and array => axis directly. Only an operand of a calculation
# needs a separate step to put its number under a name.
_reserve_size!(out, b, n::Int) = n
_reserve_size!(out, b, path::_EntryPath) = first(_procedure_field!(out, b, path))
function _reserve_size!(out, b, x::_EntrySize)
    name, T = _procedure_field!(out, b, x.array)
    x.axis == 0 ? _procedure_axis!(out, b, name, T, 0) : name => x.axis
end
function _reserve_number!(out, b, x)
    x isa _EntrySize && return _procedure_axis!(out, b, _procedure_field!(out, b, x.array)..., x.axis)
    x isa Int ? _procedure_size!(out, b, nothing, nothing, x) : _reserve_size!(out, b, x)
end
function _reserve_size!(out, b, x::_AxisCalculation)
    args = Symbol[_reserve_number!(out, b, x.left), _reserve_number!(out, b, x.right)]
    if x.op === :broadcast
        ok = _procedure_fresh!(b, :broadcastable)
        push!(out, Procedures.Call(ok, _own_callee(:extent, :compatible), args))
        push!(out, Procedures.Check(ok, Procedures.ErrorSite(:dimension,
            "incompatible broadcast sizes $(_entry_text(x.left)) and $(_entry_text(x.right))")))
    end
    name = _procedure_fresh!(b, :extent)
    push!(out, Procedures.Call(name, _own_callee(:extent, x.op), args))
    name
end
function _procedure_step!(out, b::_ProcedureBuilder, node::ResolvedPlaceholder)
    n = node.destination
    if node.like === nothing
        haskey(b.prototypes, n) || throw(ArgumentError(
            "runtime cache storage for $n needs a prototype; no recipe is evaluated to infer it"))
        _procedure_declare!(b, n, typeof(b.prototypes[n]))
        if node.layout isa _AxesLayout && _proven_layout(node.layout)
            sizes = map(x -> _reserve_size!(out, b, x), node.layout.axes)
            return push!(out, Procedures.Reserve(_procedure_name(b, n); size=sizes))
        end
        # A reserved record stays whole in _split_joints!. Reserve(size=...)
        # accepts only arrays. The interpreter needs no size, but a printer
        # requiring fixed shapes refuses such a carry in the absence of like.
        if node.layout isa Union{Tuple,NamedTuple} && _needs_axes(b.prototypes[n])
            @warn "Procedures reserves record $n without sizes. A fixed-shape loop carry needs a record of the same layout available for like."
        elseif b.prototypes[n] isa AbstractArray
            @warn "Procedures reserves array $n without sizes. A fixed-shape loop carry needs all its axes declared or an available value for like."
        end
    end
    push!(out, Procedures.Reserve(_procedure_name(b, n); like=_procedure_name(b, node.like)))
end
function _procedure_step!(out, b::_ProcedureBuilder, node::ResolvedIf)
    # JAX takes the first arm of a marked branch. Classify from the inside
    # out as in _run_guarded: a nested guard may discard a copy of a model
    # call in its second arm. Keep both arms here for the other printers.
    eligible = b.entry === :resolved_kernel && _guards(node) && !_stays_tested(b.graph, node)
    mark = eligible ? :only_saves_work : nothing
    push!(out, Procedures.If(_procedure_name(b, node.condition), _procedure_steps(b, node.yes),
        _procedure_steps(b, node.no); merged=_procedure_hint(b, node.merged), mark))
end
# The count of a loop, by the name that the loop reads. ReactiveKernels gives the
# index of a loop the type of its count. The index is an `Int` in every form of a
# method, so a count of another integer type is made one first.
function _procedure_count!(out, b::_ProcedureBuilder, count::Symbol)
    name = _procedure_name(b, count)
    haskey(b.prototypes, count) && !(b.prototypes[count] isa Int) || return name
    like, converted = _procedure_fresh!(b, Symbol(name, :_as)), _procedure_fresh!(b, Symbol(name, :_rounds))
    push!(out, Procedures.Literal(like, 1))
    push!(out, Procedures.Call(converted, _own_callee(:number, Int, typeof(b.prototypes[count])), Symbol[like, name]))
    converted
end
function _procedure_step!(out, b::_ProcedureBuilder, node::ResolvedRepeat)
    count = _procedure_count!(out, b, node.count)
    push!(out, Procedures.Repeat(count, _procedure_steps(b, node.body);
        index=_procedure_name(b, node.index), carried=_procedure_hint(b, node.carried)))
end
# A first round that is the code of the later ones (`_rounds_alike`) is a round
# of the loop. `peeled_repeat` then makes a loop that runs at least once, so
# `finish` can read what only a round assigns.
function _procedure_step!(out, b::_ProcedureBuilder, node::ResolvedPeelRepeat)
    count = _procedure_count!(out, b, node.count)
    append!(out, Procedures.peeled_repeat(count; index=_procedure_name(b, node.index),
        first=_rounds_alike(node) ? nothing : _procedure_steps(b, node.first), body=_procedure_steps(b, node.body),
        finish=_procedure_steps(b, node.finish), empty=_procedure_steps(b, node.empty),
        captured=_procedure_fresh!(b, Symbol(count, :_captured)),
        positive=_procedure_fresh!(b, Symbol(count, :_positive)),
        carried=_procedure_hint(b, node.carried), merged=_procedure_hint(b, node.merged)))
end
_procedure_step!(out, b::_ProcedureBuilder, node::ResolvedWhile) = push!(out,
    Procedures.While(_procedure_steps(b, node.test), _procedure_name(b, node.condition),
        _procedure_steps(b, node.body); carried=_procedure_hint(b, node.carried)))

# --- what holds at entry ------------------------------------------------------------

# A branch that the build of a method decided by a size or by a type of its
# example is right for what decides it the same way. The method keeps each
# such test as it held (`MethodGraph.conditions`, state.jl), and its procedure
# tests them ahead of its first instruction, as the interpreter, native Julia
# and JAX do:
#   - a type (`isnothing`, `isa`): an input of the procedure has the type of
#     its example value, and the form takes no value of another type. So the
#     test is made here, on the example values, and is no step;
#   - a size: one step reads each size from its array, one compares, and a
#     `Procedures.Check` fails with the message that the other routes give, as
#     a `DimensionMismatch`. The numbers of the test are those the build kept:
#     an integer of the comparison as it was written, and, where the size is
#     that of an array the method computes, the sizes its example gave the
#     arrays of the entries (`_EntryShape`). No size of `prototypes` goes into
#     the procedure: they supply types here as everywhere;
#   - a number that has a range (`_EntryRange`): two comparisons, and a failed
#     one is an `ArgumentError`;
#   - a field that `constants` fixed (`_EntryFixed`): one comparison of a
#     number, and a failed one is an `ArgumentError`;
#   - the room of an array whose length is an entry (`_EntryRoom`): one
#     comparison with its size, for a program that takes both.
# A condition names an entry, and the conditions are those of everything the
# method was built from. A program that does not take that entry as an input
# cannot test it and is refused (`_entry_index`), also where this method reads
# nothing that the branch decided.

# The number of axes of an array type, and -1 for any other type. It is asked
# of the type by a method of this package: a call of `ndims` on a value of
# unknown type is one that another package's method drops from the package image.
_array_rank(::Type{<:AbstractArray{<:Any,N}}) where {N} = N
_array_rank(::Type) = -1

# The value `a` of an entry under a name of the procedure, with the type of its
# example: the entry, or a field of the record it holds, which a step reads.
# `fits` says of that type whether such a value can decide the condition `c`
# at all. One that cannot (no array, an array without the axis, a record
# without the field) is refused as the condition is.
function _procedure_entry_value!(out, b::_ProcedureBuilder, program::ResolvedMethod, c, a::_EntryPath, fits)
    _entry_index(program, a.name)
    value = _entry_value(a, n -> b.prototypes[n])
    fits(typeof(value)) || throw(_entry_error(c)(_entry_message(c)))
    _procedure_field!(out, b, a)
end
function _procedure_field!(out, b::_ProcedureBuilder, a::_EntryPath)
    name, held = b.names[a.name], b.prototypes[a.name]
    for (f, place) in zip(a.fields, a.places)
        field = _procedure_fresh!(b, Symbol(name, :_, replace(string(f), r"[^A-Za-z0-9_]" => "_")))
        callee = f isa Symbol ? _own_callee(:field, f, typeof(held)) : _procedure_part!(b, place)
        push!(out, Procedures.Call(field, callee, Symbol[name]))
        name, held = field, getfield(held, f)
    end
    name, typeof(held)
end
# `length(array)` for the axis 0 and `size(array, axis)` for any other, under a new name.
function _procedure_axis!(out, b::_ProcedureBuilder, array::Symbol, T::Type, axis::Int)
    name = _procedure_fresh!(b, axis == 0 ? Symbol(array, :_length) : Symbol(array, :_size_, axis))
    push!(out, Procedures.Call(name, axis == 0 ? _own_callee(:length, T) : _own_callee(:size, axis, T), Symbol[array]))
    name
end
# A side of a comparison under a name of the procedure: an integer is a
# literal, and a size is read from its array.
function _procedure_size!(out, b::_ProcedureBuilder, program, c, x::Int)
    name = _procedure_fresh!(b, :size_at_entry)
    push!(out, Procedures.Literal(name, x))
    name
end
function _procedure_size!(out, b::_ProcedureBuilder, program::ResolvedMethod, c, s::_EntrySize)
    array, T = _procedure_entry_value!(out, b, program, c, s.array, E -> _array_rank(E)::Int >= s.axis)
    _procedure_axis!(out, b, array, T, s.axis)
end
function _procedure_check!(out, b::_ProcedureBuilder, c, op::Symbol, left::Symbol, right::Symbol)
    holds = _procedure_fresh!(b, :holds_at_entry)
    push!(out, Procedures.Call(holds, _own_callee(:compared, op), Symbol[left, right]))
    kind = _entry_error(c) === DimensionMismatch ? :dimension : :argument
    push!(out, Procedures.Check(holds, Procedures.ErrorSite(kind, _entry_message(c))))
end

function _procedure_condition!(out, b::_ProcedureBuilder, program::ResolvedMethod, c::_EntryComparison)
    left = _procedure_size!(out, b, program, c, c.left)
    right = _procedure_size!(out, b, program, c, c.right)
    _procedure_check!(out, b, c, c.op, left, right)
end
# The array has the size of the example: one comparison for each axis. The
# number of its axes is in its type.
function _procedure_condition!(out, b::_ProcedureBuilder, program::ResolvedMethod, c::_EntryShape)
    rank = length(c.size)
    array, T = _procedure_entry_value!(out, b, program, c, c.array, E -> _array_rank(E)::Int == rank)
    for (axis, n) in enumerate(c.size)
        _procedure_check!(out, b, c, :(==), _procedure_axis!(out, b, array, T, axis),
            _procedure_size!(out, b, program, c, n))
    end
    out
end
# A number in its range: one comparison with each end.
function _procedure_condition!(out, b::_ProcedureBuilder, program::ResolvedMethod, c::_EntryRange)
    number, _ = _procedure_entry_value!(out, b, program, c, c.value, T -> T <: Integer)
    for (op, bound) in (:(>=) => first(c.range), :(<=) => last(c.range))
        _procedure_check!(out, b, c, op, number, _procedure_size!(out, b, program, c, bound))
    end
    out
end
function _procedure_condition!(out, b::_ProcedureBuilder, program::ResolvedMethod, c::_EntryRoom)
    needed, _ = _procedure_entry_value!(out, b, program, c, c.value, T -> T <: Integer)
    array, T = _procedure_entry_value!(out, b, program, c, _EntryPath(c.array, (), ()), E -> _array_rank(E)::Int >= 1)
    if c.base != 0
        # A power past the integers is refused before it is computed, and a number below 0 counts one entry as 0 does.
        literal(n) = _procedure_size!(out, b, program, c, n)
        _procedure_check!(out, b, c, :(<=), needed, literal(_most_for(typemax(Int), c.base)))
        for (op, left) in (:max => 0, :^ => c.base)
            name = _procedure_fresh!(b, :entries_needed)
            push!(out, Procedures.Call(name, _own_callee(:extent, op), Symbol[literal(left), needed]))
            needed = name
        end
    end
    _procedure_check!(out, b, c, :(<=), needed, _procedure_axis!(out, b, array, T, 1))
    out
end
function _procedure_condition!(out, b::_ProcedureBuilder, program::ResolvedMethod, c::Union{_EntryType,_EntryKind})
    _entry_index(program, c.value.name)
    _entry_holds(c, n -> b.prototypes[n]) || throw(_entry_error(c)(_entry_message(c)))
    out
end
# A number that `constants` fixed is compared. A `Symbol` and `nothing` are in the example values, as a type is.
function _procedure_condition!(out, b::_ProcedureBuilder, program::ResolvedMethod, c::_EntryFixed)
    _entry_index(program, c.value.name)
    given = _entry_value(c.value, n -> b.prototypes[n])
    given isa _EntryMissing && return out
    isequal(given, c.fixed) || _refuse_fixed(c, given)
    c.fixed isa Integer || return out
    field, _ = _procedure_field!(out, b, c.value)
    fixed = _procedure_fresh!(b, :fixed_at_entry)
    push!(out, Procedures.Literal(fixed, c.fixed))
    _procedure_check!(out, b, c, :(==), field, fixed)
end
function _procedure_conditions(b::_ProcedureBuilder, program::ResolvedMethod)
    out = Procedures.Step[]
    foreach(c -> _procedure_condition!(out, b, program, c), _conditions_at_entry(program.graph, program.inputs))
    out
end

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
    # Keep guards and their conditions in closed kernels. A procedure may be cut
    # at an open call, which would discard the mark and add branches to JAX.
    entry === :resolved_kernel || (program = _run_guarded(program))
    graph = _resolved_storage_graph(program)
    # Two merges of two with the first result stated. A merge of three leaves
    # that result untyped inside Base, and the call on it is dropped from the
    # package image when another package gives `merge` a method for its own type.
    implicit = merge((; program.graph.implicit...), (; (n => false for n in program.cache_flags)...))::NamedTuple
    prototypes = merge(implicit, prototypes)
    _check_number_types(program, _Prototypes(prototypes))
    named = Symbol[q.name for q in graph.quantities]
    append!(named, _julia_names(output_names))
    # The one result of a kernel is `result`, so no port of it is. A field of that result can have the name.
    reserved = entry === :resolved_kernel && :result in program.inputs ? (:result,) : ()
    names, taken = _procedure_names(unique!(named); reserved)
    b = _ProcedureBuilder(entry, graph, prototypes, bindings, open, hints, names, taken,
        Dict{Any,Procedures.Callee}(), Dict{Any,Procedures.Callee}(), Dict{Symbol,Procedures.External}(),
        Dict{Int,Procedures.Callee}(), Dict{Symbol,Vector{Symbol}}(), Dict{Symbol,Type}())
    _split_joints!(b, program)
    inputs = Pair{Symbol,Type}[]
    for n in _julia_names(program.inputs)
        haskey(prototypes, n) || throw(ArgumentError("missing input prototype $n"))
        push!(inputs, names[n] => typeof(prototypes[n]))
    end
    head = _procedure_conditions(b, program)
    body = prepend!(_procedure_steps(b, program.body), head)
    procedure = Procedures.Procedure(name; inputs, outputs=_procedure_name(b, outputs),
        output_names=Symbol[n in reserved ? n : names[n] for n in _julia_names(output_names)], body,
        types=_procedure_types!(b, program, body))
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
This procedure unfolds eligible `only_saves_work` guards even when every
call has a binding. A kernel built from it therefore runs those statements
unconditionally. [`resolved_kernel`](@ref) requires bindings for all open
calls and keeps the guards so that native and portable code can test them.

`names` maps every name of the program, and every output name, to its name in
the procedure. A plain identifier keeps its name. Any other name, such as the
`#turns_70_result` a method text carries between passes, is spelled `v_` and
its word characters, and numbered where that is a name already. Pass and read
such a value under `names[n]` wherever a target goes by name: a kernel's
ports, the fields of a C record, the keys of a result.

A kernel of the method is a `ReactiveKernels.KernelCallee` backed by the
kernel's already-prepared `PreparedKernel`, and ReactiveKernels finds the types
of its results. The callee is made at the kernel's first use and kept with the
kernel, so later procedures reuse it.
A `MappedKernel` is a `Procedures.Mapped` callee. A black box named in
`bindings` is the `PureKernel` given there. Every other black box stays an open
call under its binding name, a `Procedures.External`, however many there are:
supply it where the procedure runs (`externals`), or cut the procedure at it.
Indexed storage is one slice step for each read or update.

A method that keeps the several results of a kernel under one name, such as a
target's value and gradient, reads them through field reads. Where it reads
such a name in no other way, the procedure has one name for each result: the
call assigns them, a field read is an assignment, and the joint name itself is
no name of the procedure. Where the method reads the joint as one value
(another kernel takes it, it is copied, it is an output), or a field is read
into an array that is then updated by slices, a kernel of this package builds
the tuple, for more than eight results as for fewer, and its fields are read
by kernels. So is one result that a call takes apart. As C++, ReactiveKernels
prints a method with such a tuple only with `runtime = :portable`, which
[`cpp_source`](@ref) of this package passes: its default runtime refuses a
tuple that holds arrays.

`prototypes` supplies types, never numerical constants or array sizes: of
every input, of a runtime-cache slot that names no value of its layout, of a
literal whose name has another number type, and of the arguments and results
of every open call. A source that is no input, because the program assigns it
before it reads it, needs no example value. Where it has one, the procedure
holds the source to that type as it holds an input: ReactiveKernels refuses a
step that assigns it a value of another type (`is declared`). A quantity with
a recipe is not held to an example value, and neither is the index of a loop,
which is an `Int`.

A reserved array takes its sizes from a value of the same layout or from
its declared axes. A reserve keeps a record whole. The ReactiveKernels
0.2.555 interpreter accepts a record without sizes. ReactiveKernelsJAX
0.1.82 needs an available matching value (`like`) for a record with array
fields carried by a loop. ReactiveKernels accepts Cholesky inputs and
rejects a reserve of a Cholesky factor.

A name has one type in the procedure, and a store writes a value of the type
of the array's entries. Where the example values of an array and of what is
stored in it say that real numbers go into floating-point entries of another
type, they are converted first, as Julia does on a store: a number for an
entry of a vector, and a row, a column or any other slice of numbers.
ReactiveKernels refuses any other store of another type: into integer or
Boolean entries, and where one of the two example values is not given.

A branch that the build of the method decided by a size or by a type of its
example (`size`, `length`, `isnothing`, `isa`) is tested ahead of the first
step, as every other way of running the method tests it. For each comparison
of sizes the procedure reads the sizes from the arrays it is given and has a
`Procedures.Check`, which fails with a `DimensionMismatch` and the message
"this method was built for ...". The numbers of such a test are those the
build of the method kept: an integer of the comparison as it was written, and,
where the size is that of an array the method computes, the sizes that the
build's example gave the arrays of the entries. No size of `prototypes` goes
into the procedure. As C++ with `runtime = :portable`, which is what this
package emits, a failed check has no message: the function returns the status
1, which it also returns for an `ArgumentError`.

A type needs no step: an input has the type of its example value, and the form
takes no value of another type. Given one when it runs, ReactiveKernels
refuses it in its own words, which name the input and the two types, and not
with "this method was built for ...". Example values whose types decide such a
branch the other way are refused here, with an `ArgumentError` and that
message.

The conditions are those of everything the method was built from: of the
equations of its state as of its own text. So the procedure can test an entry
that this method does not read, and a program that does not take such an entry
as an input is refused here, with an `ArgumentError` that names the entry.

With `hints=true` the scheduler's lists of what each branch joins and each loop
carries are passed with the steps, and ReactiveKernels refuses a list that
lacks a name its own liveness finds.
Construction never calls a model or runs the method.
"""
function resolved_procedure(program::ResolvedMethod, prototypes::NamedTuple; bindings::NamedTuple=(;),
        outputs=program.outputs, output_names=outputs, name::Symbol=:method_kernel, hints::Bool=false)
    _resolved_procedure(:resolved_procedure, program, prototypes; bindings, outputs, output_names, name,
        hints, open=true)
end
