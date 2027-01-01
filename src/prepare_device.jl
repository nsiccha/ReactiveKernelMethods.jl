# A resolved method for many chains at once, on a graphics card or on the CPU:
# ReactiveKernels' device form (`ReactiveKernels.ProceduresDevice`), entered and
# left by the method's own names. No back end is named here. The caller's arrays
# or `backend` choose it, and ReactiveKernels' extension for KernelAbstractions
# launches the kernel, so this package depends on neither.
#
# `keep!` and `kept` get methods here and are not exported. The reader of a
# method's text asks the module the text is written in whether a name is a
# function (`_is_function_name`), and with `kept` exported a quantity of that
# name would read as one there.

const ProceduresDevice = ReactiveKernels.ProceduresDevice
import ReactiveKernels.ProceduresDevice: prepare_device

# How one of the method's values is passed: a layout (julia.jl) is that of one
# array over the chains, or of a record of them. A value that all chains share
# has one chain's layout, and a kept one is not passed.
struct _SharedPort{L}
    layout::L
end
struct _KeptPort{K}
    place::K
end

"""
    DeviceWorkspace

A resolved method that [`prepare_device`](@ref) made ready for many chains, with
the storage of every chain. [`transition!`](@ref) runs it. `storage` holds the
entries of each element type that one chain has. For a method cut at its
gradient it records only the requested storage, since ReactiveKernels also
measures what it needs.
"""
struct DeviceWorkspace{M,B,I<:NamedTuple,O<:NamedTuple,F<:AbstractVector{Int}}
    method::M
    backend::B
    inputs::I
    outputs::O
    failures::F
    # Each kept name's name in the procedure, and the kept inputs that have no value yet.
    kept::Dict{Symbol,Symbol}
    unset::Set{Symbol}
    sites::Vector{Procedures.ErrorSite}
    storage::Dict{Type,Int}
end

"""
    prepare_device(program::ResolvedMethod, prototypes; chains, shared=(), keep=(), gradient=nothing,
        bindings=(;), storage=nothing, to=identity, backend=nothing) -> DeviceWorkspace

Compile a resolved method for a device that runs it for `chains` chains at
once, and set aside the storage of every chain. [`transition!`](@ref) then runs
it. Use it as [`prepare_julia`](@ref) is used for one chain: `prototypes` is a
named tuple with one chain's example of every input and output, and of what a
black box takes and gives where a function answers it, for their types and
sizes. A device takes numbers, arrays of numbers, and tuples and named tuples of
them.

**By default one call is one launch**, and it returns when every chain has finished. So
resolve the method to a whole transition, a segment of transitions or a round,
with the gradient inside. A method of one leapfrog step works too, and then the
host waits for the device at every step.

- `shared` names the inputs that are the same for all chains, such as a model's
  data. They are passed as one chain has them, and an array among them is read
  where it is. A key for random numbers does not belong here: all chains would
  draw the same numbers. A stream is refused, also inside a record.
- `keep` names values that stay on the device from one call to the next. They are
  neither passed to `transition!` nor returned. Set each once with
  `ReactiveKernels.ProceduresDevice.keep!(device, name, value)`, with the chains
  on the last axis, and read it with `ReactiveKernels.ProceduresDevice.kept(device, name)`.
  A number alone is set for every chain. One stream for all, `random_stream(7)`,
  is refused.
  A kept input has to be among the program's outputs as well, so that a call
  starts where the last one ended. One that the method leaves alone costs nothing
  there.
- `bindings` answers the method's black boxes inside the kernel, by name. A
  `PureKernel` is inlined. A function is called with arrays of the device form:
  the chain's own, and those of `shared` inputs, which it can only read. They are
  an `AbstractArray` each and no `Array`. The function has to compile for the
  device, and returns what the black box returns. With ordinary arrays and no
  `backend`, a function that is only for a `Vector` gets copies that are Julia's
  own arrays, which every call allocates. A back end has no such copies: write
  the function for an `AbstractVector` there.
  `gradient = :eval => kernel` says the same of the target alone. A black box
  without an answer is refused. An array that a function captures stays where
  it is, so give data as a `shared` input.
  A gradient that ReactiveKernels derives is taken inside the kernel as well, in
  the chain's own storage: `ad_value_and_gradient_kernel(density, AutoEnzyme(); ...)`
  as an answer in `bindings`, or called by a `PureKernel`, also by one that the
  method has itself, as in `warmuphmc_method` with `logdensity` and
  `ad_backend=AutoEnzyme()`. Load Enzyme for it. The other derivative kernels, and
  this one with another backend, run as ordinary Julia: only ordinary arrays take
  them, and a graphics card and `CPU()` of KernelAbstractions 0.10 refuse them.
  That `CPU()` also cannot compile the derivative of every density that a card
  can, of one with `exp` for example: ReactiveKernels' guide on devices names the
  limits.
- `gradient = :eval` alone cuts the method at the black box named `eval`.
  Use this only to supply the gradient **between kernels**. Each request
  stops the launch and the host calls `supply!` once for all waiting chains
  (see [`transition!`](@ref)). Other black boxes still need `bindings`.
  A cut method takes no `keep`. Preparation runs one chain on the host
  using the target's native binding, which must be the same function at
  every site with this name. Give prototypes that reach the target
  and set every array carried across calls, with sizes valid for every chain.
  ReactiveKernels measures this run even if you request more `storage`.
- For a single launch, `storage` is the number of entries of each element type
  that a chain gets, such as `[Float64 => 200, Int => 20, Bool => 10]`.
  Without it ReactiveKernels works
  it out from the method's steps, for every branch of the method and any number
  of passes (`storage_bound`), with the sizes and the integers of `prototypes`
  and for the device that `to` gives.
  For a method whose steps do not say, one run on `prototypes` is measured and
  doubled. Both ways run the kernels and the functions of `bindings` on the host,
  several times and also with other numbers than those of `prototypes`. A chain
  can need more: after a measured run where it takes a longer way, and in both
  cases where a branch inside a kernel or a function takes more. Such a chain
  fails, and [`device_failure`](@ref) says so.
- `to` moves an array to the device, such as `CuArray`, and every array passed
  later has to be there already.
- `backend` is a backend of KernelAbstractions to launch on, such as `CPU()`.
  Without one the arrays choose it, and ordinary arrays run one chain after
  another. Load KernelAbstractions, and the package of a card, to have one.

**Random numbers are drawn inside the kernel** where the method's draws are
kernels: a method that takes a stream ([`random_stream`](@ref)) or makes one
itself, or a NUTS method or a warm-up that is built with one
([`nuts_randomness`](@ref)`(:stream)`, [`warmuphmc_randomness`](@ref)`(:stream)`).
Give every chain a stream or a key of its own,
`rng = (; key = keys, counter = zeros(Int64, chains))`, and the next one at the
next call. One stream for all chains is refused, in `shared` and in `keep!`,
because they would draw the same numbers. A bare key cannot be told from other
integers and is not refused, and neither is a number in `shared` from which the
method makes its stream. With one key the chains' counters have to lie further
apart than a chain draws: a vector of `n` draws takes `n` counters. A method that
draws from a Julia generator has a black box for its draws: build it with a
stream, or so that it takes its numbers as inputs.

**A NUTS method with a stream** takes a key for each chain, `chain_key`. One that
makes transitions also takes the number of the chain's next transition:
`transition`, or for a segment that of the call's first one, `first_transition`.
The number counts from 1. A number below 1 is an error that the kernel throws,
and what [`transition!`](@ref) says of such an error holds: on a back end that
chain gets the number -9, and with ordinary arrays and no `backend` the error
ends the call for all chains and comes out of `transition!`. The step-size search
(`nuts_step_size_search_method`) takes the key alone: it draws under number 0.

```julia
using ReactiveKernelMethods
using ReactiveKernels: @kernel
using ReactiveKernels.ProceduresDevice: keep!, kept
using KernelAbstractions: CPU

@kernel pulled(x, centre, rate) = begin
    moved = x .+ rate .* (centre .- x)
end
pull = PureKernel(pulled; have=(:x, :centre, :rate), want=:moved)
graph = MethodGraph([Quantity(:x), Quantity(:centre), Quantity(:rate), Quantity(:steps)])
method = MethodSpec(graph, Repeat(:steps, Transition(:x, pull, (:x, :centre, :rate))))
program = resolve_method(method; valid=(:x, :centre, :rate, :steps), outputs=(:x,))

device = prepare_device(program, (; x=zeros(2), centre=ones(2), rate=0.1, steps=5);
    chains=4, shared=:centre, keep=:x, backend=CPU())
keep!(device, :x, [0.0 1.0 2.0 3.0; 3.0 2.0 1.0 0.0])
failures = transition!(device, (;), (; centre=ones(2), rate=[0.1, 0.2, 0.3, 0.4], steps=[5, 3, 1, 0]))
all(iszero, failures) || error(device_failure(device, first(filter(!iszero, failures))))
kept(device, :x)
```
"""
function prepare_device(program::ResolvedMethod, @nospecialize(prototypes::NamedTuple); chains::Integer,
        shared=(), keep=(), gradient=nothing, bindings::NamedTuple=(;), storage=nothing, to=identity, backend=nothing)
    chains >= 1 || throw(ArgumentError("a device method needs at least one chain, not $chains"))
    shared, keep = _name_tuple(shared), _name_tuple(keep)
    examples = copy(program.graph.implicit)
    for (i, name) in enumerate(_julia_names(fieldnames(typeof(prototypes))))
        examples[name] = getfield(prototypes, i)
    end
    values = union(program.inputs, program.outputs)
    for name in values
        haskey(examples, name) || throw(ArgumentError("missing prototype `$name`"))
        _on_device(examples[name]) || throw(ArgumentError(
            "`$name` is a $(typeof(examples[name])); a device takes numbers, arrays of numbers and tuples of them"))
    end
    _device_names(:shared, shared, program.inputs, "inputs")
    _device_names(:keep, keep, values, "inputs and outputs")
    for name in intersect(shared, keep)
        throw(ArgumentError("`$name` is in `shared` and in `keep`: every chain keeps a value of its own"))
    end
    for name in shared
        _refuse_one_stream("`shared` gives", examples[name], name)
    end
    # Its place on the device is written for a result alone. Whether the method
    # assigns the input cannot be asked here: resolving it drops an assignment
    # whose value is not returned.
    for name in keep
        name in program.inputs && name ∉ program.outputs && throw(ArgumentError(
            "`keep` names the input `$name`, which the program does not return, so every call would start from the " *
            "value that `keep!` set, whatever the last call did: resolve the method with `$name` among its `outputs`"))
    end
    kernels, functions, target = _device_answers(program, gradient, bindings)

    lowered = resolved_procedure(program, prototypes; bindings=kernels)
    names = lowered.names
    if target === nothing
        procedure = Procedures.update_in_place(lowered.procedure)
        kept_examples = NamedTuple{map(n -> names[n], keep)}(map(n -> examples[n], keep))
        if storage === nothing
            # A shared array is no storage of a chain, whatever its size.
            inputs = map(n -> n in shared ? _device_shared(examples[n]) : examples[n], program.inputs)
            storage = _device_storage(procedure, inputs, kept_examples, functions, to)
        end
        storage = Dict{Type,Int}(storage)
        # Leave derivative storage to ReactiveKernels, which sees all the callees.
        method = prepare_device(procedure, chains; storage, keep=kept_examples, externals=functions, to)
    else
        isempty(keep) || throw(ArgumentError(
            "a method cut at `$(target.name)` takes no `keep`: pass the state as inputs and results"))
        # Cutting changes which slices can be written in place and the numbering
        # of failure sites. Size the cut on ordinary inputs for a single chain.
        # Include the temporaries that lowering introduced, as well as inputs
        # and names of the method itself. A sampler can already use `phase`.
        taken = Set{Symbol}(Base.values(names))
        for step in lowered.procedure.body
            Procedures.assigned_in(step, taken)
        end
        cut = Procedures.cut_at(lowered.procedure, target.name; phase=_fresh_name!(taken, :phase))
        procedure = Procedures.update_in_place(cut.procedure)
        storage = storage === nothing ? Dict{Type,Int}() : Dict{Type,Int}(storage)
        inputs = map(n -> examples[n], program.inputs)
        # A native target may reuse its gradient array. Keep earlier answers
        # live across later requests, just as the interpreter does.
        supply(args...) = _kept(target, invoke_kernel(target, args...), args)
        method = prepare_device(Procedures.Cut(cut, procedure), chains, supply, inputs...;
            storage, externals=functions, to)
    end

    port(name, shared) = name in keep ? _KeptPort(method.kept[names[name]]) :
        name in shared ? _SharedPort(_julia_layout(examples[name])) : _device_layout(examples[name], Int(chains))
    DeviceWorkspace(method, backend,
        NamedTuple{program.inputs}(map(n -> port(n, shared), program.inputs)),
        NamedTuple{program.outputs}(map(n -> port(n, ()), program.outputs)),
        to(zeros(Int, chains)), Dict{Symbol,Symbol}(n => names[n] for n in keep),
        Set{Symbol}(n for n in keep if n in program.inputs), Procedures.error_sites(procedure), storage)
end

# One stream for all chains, also inside a record: `said` who gives it, in the value `x` of `name`.
function _refuse_one_stream(said, @nospecialize(x), name)
    x isa typeof(random_stream(0)) && throw(ArgumentError(
        "$said all chains the stream `$name`, and every chain would draw the same numbers: give each chain a stream " *
        "of its own, `(; key = keys, counter = counters)` with an entry of each vector for every chain"))
    x isa _JuliaProduct && foreach((n, y) -> _refuse_one_stream(said, y, "$name.$n"), keys(x), Tuple(x))
    nothing
end

_on_device(@nospecialize(x)) = x isa Union{Number,AbstractArray{<:Number}} || x isa _JuliaProduct && all(_on_device, Tuple(x))

function _device_names(keyword::Symbol, names, known, what)
    for name in names
        name in known || throw(ArgumentError("`$keyword` names `$name`, which is none of the method's $what $(Tuple(known))"))
    end
end

# A symbol names the call to cut. Keep its native binding for the sizing run.
function _device_answers(program::ResolvedMethod, @nospecialize(gradient), @nospecialize(bindings::NamedTuple))
    cut = gradient isa Symbol ? gradient : nothing
    if gradient !== nothing
        cut !== nothing || gradient isa Pair{Symbol,<:PureKernel} || throw(ArgumentError(
            "`gradient` takes a target name such as `:eval` or a pair `:eval => kernel`; " *
            "a function that returns the value and the gradient goes into `bindings`"))
        name = gradient isa Symbol ? gradient : first(gradient)
        haskey(bindings, name) && throw(ArgumentError(
            "`gradient` and `bindings` both answer the black box `$name`"))
        cut === nothing && (bindings = merge(bindings, NamedTuple{(name,)}((last(gradient),))))
    end
    called = Dict{Symbol,BlackBoxKernel}()
    _each_instruction(program.body) do node
        node isa _ResolvedCalling || return
        k = _resolved_call(program.graph, node).kernel
        k isa BlackBoxKernel || return
        previous = get!(called, k.name, k)
        if k.name === cut && previous.native.callable !== k.native.callable
            throw(ArgumentError("`gradient` names `$cut` with different native functions for the sizing run"))
        end
    end
    cut === nothing || haskey(called, cut) || throw(ArgumentError(
        "`gradient` names `$cut`, and the method calls no black box of that name"))
    for name in keys(bindings)
        haskey(called, name) || throw(ArgumentError("`bindings` answers `$name`, and the method calls no black box of that name"))
    end
    for name in keys(called)
        name === cut && continue
        haskey(bindings, name) || throw(ArgumentError("nothing answers the black box `$name` inside the kernel: " *
            "give a kernel or a function for it, as in `bindings = (; $name = f)`. If it draws random numbers, " *
            "build the method so that it draws from a stream or takes its numbers as inputs"))
    end
    kernels = filter(n -> bindings[n] isa PureKernel, keys(bindings))
    functions = filter(n -> !(n in kernels), keys(bindings))
    NamedTuple{kernels}(bindings), NamedTuple{functions}(bindings), get(called, cut, nothing)
end

# `to` tells a processor from a card. Beside a function of `bindings`, which could keep state, a processor gives some kernels
# Julia's own arrays, and a card runs them in the chain's storage, so the two need different storage.
function _device_storage(procedure, inputs::Tuple, keep::NamedTuple, externals::NamedTuple, to)
    try
        ProceduresDevice.storage_bound(procedure, inputs...; keep, externals, to)
    catch e
        e isa Procedures.ProcedureError || rethrow()
        needed = ProceduresDevice.storage_needed(procedure, inputs...; keep, externals, to)
        [T => 2 * entries + 64 for (T, entries) in needed]
    end
end

# One array over the chains, which are its last axis, for every number and array of an example.
function _device_layout(x::AbstractArray{T}, chains::Int) where T
    along = (axes(x)..., Base.OneTo(chains))
    _JuliaArray{T,typeof(along)}(along)
end
_device_layout(x::Number, chains::Int) = _device_layout(fill(x), chains)
_device_layout(@nospecialize(x::_JuliaProduct), chains::Int) = _julia_map_fields(y -> _device_layout(y, chains), x)

# ---- A call ------------------------------------------------------------------

function _device_check(name::Symbol, layout::_JuliaArray{T}, value) where T
    value isa AbstractArray{T} || throw(ArgumentError("`$name` takes an array of $T, not a $(typeof(value))"))
    axes(value) == layout.axes || throw(DimensionMismatch(
        "`$name` takes an array of the size $(map(length, layout.axes)), not $(size(value))"))
    nothing
end
function _device_check(name::Symbol, ::_JuliaScalar{T}, value) where T
    value isa T || throw(ArgumentError("`$name` is shared and takes one $T, not a $(typeof(value))"))
    nothing
end
function _device_check(name::Symbol, layout::_JuliaProduct, value)
    value isa _JuliaProduct && _julia_shape(typeof(layout)) == _julia_shape(typeof(value)) || throw(ArgumentError(
        "`$name` takes a tuple with the parts of its prototype, not a $(typeof(value))"))
    _julia_map((l, v) -> _device_check(name, l, v), layout, value)
    nothing
end
_device_shared(x::AbstractArray) = ProceduresDevice.Shared(x)
_device_shared(x::_JuliaProduct) = _julia_map(_device_shared, x)
_device_shared(x) = x

_device_value(name::Symbol, layout, value) = (_device_check(name, layout, value); value)
_device_value(name::Symbol, port::_SharedPort, value) = (_device_check(name, port.layout, value); _device_shared(value))

_refuse_kept(name) = throw(ArgumentError("the chains keep `$name`: set it with `keep!`, read it with `kept`, and do not pass it"))
_refuse_missing(name, what) = throw(ArgumentError("the method's $what `$name` is missing"))
_refuse_unknown(name) = throw(ArgumentError("the method returns no `$name`"))

# The arguments of a launch, in the method's order: each value from its place on
# the device, or from what the caller gave under its name. An input that the
# method does not read may be given. A result that it does not return may not:
# nothing would ever be written there.
@generated function _device_values(ports::NamedTuple{names,T}, given::NamedTuple{passed}, ::Val{what}) where {names,T,passed,what}
    fields = Any[]
    for (i, name) in enumerate(names)
        quoted = QuoteNode(name)
        if fieldtype(T, i) <: _KeptPort
            name in passed && return :(_refuse_kept($quoted))
            push!(fields, :(getfield(ports, $i).place))
        elseif name in passed
            push!(fields, :(_device_value($quoted, getfield(ports, $i), getfield(given, $quoted))))
        else
            return :(_refuse_missing($quoted, $(QuoteNode(what))))
        end
    end
    what === :result && for name in passed
        name in names || return :(_refuse_unknown($(QuoteNode(name))))
    end
    Expr(:tuple, fields...)
end

"""
    transition!(device::DeviceWorkspace, results::NamedTuple, inputs::NamedTuple) -> failures
    transition!(device::DeviceWorkspace, results::NamedTuple, supply!, inputs::NamedTuple) -> failures

Run a method from [`prepare_device`](@ref) once for every chain. `inputs` has the
method's inputs by name and `results` an array for each of its outputs, which the
call fills. An array has the chains on its last axis: a number of a chain is an
entry of a vector, a vector a column of a matrix, and a tuple is a tuple of such
arrays. An input named in `shared` is given as one chain has it. What the chains
keep is in neither, and has to be set once with `keep!` before the first call.
`inputs` may hold more names than the method reads.

Only a method prepared with `gradient=:eval` (or another black-box name)
takes `supply!`. Between launches `supply!(supplied, request, waiting)` reads
the tuple of arguments and fills the tuple of results for the chains marked
in `waiting`. The arrays have chains last and are reused. For a NUTS segment
the target returns a pair under one name, so the callback takes
`((values, gradients),)`, `(positions, controls)` and the mask. For two
separate output names the first argument is `(values, gradients)`.
Read only waiting columns. Overwrite every result for each of those columns
before returning. Skipped writes can leave stale values, and neither those
nor nonfinite numbers automatically signal failure. The return value is
ignored. An exception from this host callback ends the entire call. Discard
all results and failure numbers from an interrupted call. A result may
already have been written. Keep the inputs separate from the results so
you can retry from the original state.

`failures` holds a number for each chain: 0, or where the chain failed, which
[`device_failure`](@ref) puts into words. **Look at it after every call.** A
failure is one that the method states or that an array operation meets, or, on a
back end, an error that the chain's code threw. It leaves the other chains alone.
Use no result of a chain that failed. In a single launch a chain that failed
with another number than -9 has written none. A cut method can already have
written intermediate results. What a failed chain keeps means nothing until `keep!` sets it
again, for all chains. `failures` belongs to the device method, and the next call
writes over it.

**An error that a kernel or a function throws** ends its chain alone on a back
end. That chain gets the number -9, and the other chains have their results. -9
can also stand for storage that ran out before the error, where the code then
read an entry that is not there. Which functions throw depends on the device:
ReactiveKernels says of `sqrt(-1.0)` that it throws on an NVIDIA card and gives
`NaN` on `CPU()` of KernelAbstractions 0.10. With ordinary arrays and no `backend`
the error ends the call for all chains instead, as `log(-1.0)` does, and comes
out of `transition!`. The chains before that one have their results, those after
it have not run, and `failures` does not say which one it was. What the chains
keep is then of different calls, so set all of it again with `keep!`. Only a
chain that had failed already does not end the call: it has the number of that
failure. `CPU()` of KernelAbstractions before 0.10 runs ordinary code and does
the same. So write a target that returns `NaN` or `-Inf` where it has no value:
that is a result of its chain wherever it runs, which the method can act on.

**Code that needs Julia's own arrays**, as a function that is only for a `Vector`
does, is found by the first call with ordinary arrays and no `backend`, and the
chain then starts again with copies. Where the chains keep an array that the
method updates in place, slice by slice, that call cannot start again: it ends
with `ReactiveKernels.ProceduresDevice.KeptChanged`. Set what the chains keep
again with `keep!`, and the next call runs. ReactiveKernels writes a slice
update in place wherever that gives the same results.
"""
function transition!(device::DeviceWorkspace, results::NamedTuple, inputs::NamedTuple)
    device.method isa ProceduresDevice.DeviceCut && throw(ArgumentError(
        "a method cut at its gradient needs `transition!(device, results, supply!, inputs)`"))
    _device_launch!(device, results, inputs)
end
function transition!(device::DeviceWorkspace, results::NamedTuple, supply!, inputs::NamedTuple)
    device.method isa ProceduresDevice.DeviceCut || throw(ArgumentError(
        "`supply!` needs a method cut at a black box: prepare with `gradient=:eval` or its name"))
    supply! === nothing && throw(ArgumentError("a method cut at its gradient needs a `supply!` callback"))
    _device_launch!(device, results, inputs, supply!)
end
function _device_launch!(device, results, inputs, callbacks...)
    isempty(device.unset) || throw(ArgumentError(
        "set $(join(("`$n`" for n in sort!(collect(device.unset))), ", ")) with `keep!` before the first call"))
    filled = _device_values(device.outputs, results, Val(:result))
    given = _device_values(device.inputs, inputs, Val(:input))
    if device.backend === nothing
        ProceduresDevice.launch!(device.method, callbacks..., device.failures, filled, given)
    else
        ProceduresDevice.launch!(device.backend, device.method, callbacks..., device.failures, filled, given)
    end
    device.failures
end

_kept_name(device::DeviceWorkspace, name::Symbol) = get(device.kept, name) do
    throw(ArgumentError("the chains do not keep `$name`; `keep` of `prepare_device` names what they keep"))
end
function ProceduresDevice.keep!(device::DeviceWorkspace, name::Symbol, value)
    kept = _kept_name(device, name)
    _refuse_one_stream("`keep!` gives", value, name)
    ProceduresDevice.keep!(device.method, kept, value)
    delete!(device.unset, name)
    nothing
end
ProceduresDevice.kept(device::DeviceWorkspace, name::Symbol) =
    ProceduresDevice.kept(device.method, _kept_name(device, name))

"""
    device_failure(device::DeviceWorkspace, number) -> String

What a chain's number in the result of [`transition!`](@ref) says: 0 is a chain
that succeeded, a positive number a place in the method where it failed, a
negative number an array operation that failed, and -9 an error that the chain's
code threw on a back end.
"""
function device_failure(device::DeviceWorkspace, number::Integer)
    number == 0 && return "the chain succeeded"
    if number > 0
        site = device.sites[number]
        # A call that finds no storage reports its own place.
        return site.kind === :failure ? "$(site.message), or $(_no_storage(device))" : site.message
    end
    # The numbers that `ReactiveKernels.ProceduresDevice.status` documents, and
    # -9, which `launch!` on a back end gives a chain that an error ended
    # (`ProceduresDevice.THREW`, written here as the number that ReactiveKernels'
    # page on devices states). -5 to -7 are those of a mapped call, which reports
    # a place in the method.
    number == -1 ? _no_storage(device) :
    number == -2 ? "an index is out of range" :
    number == -3 ? "arrays of different sizes meet in an array operation" :
    number == -4 ? "a reduction of no entries has no value" :
    number == -8 ? "a quantile of entries of which one is NaN has no value" :
    number == -9 ? string("a kernel or a function threw an error, which ended the chain. The chain's storage can ",
        "have run out before that, so that the code read an entry that is not there: if nothing throws for these ",
        "inputs, prepare with more `storage` than ", _storage_given(device)) :
    throw(ArgumentError("a chain does not fail with the number $number"))
end
_no_storage(device) = string("the chain's storage ran out: prepare with more `storage` than ", _storage_given(device))
_storage_given(device::DeviceWorkspace{<:ProceduresDevice.DeviceCut}) =
    "the sizing run measured (requested storage: $(_storage_request(device)))"
_storage_given(device) = _storage_request(device)
_storage_request(device) =
    string("[", join(("$T => $n" for (T, n) in sort!(collect(device.storage); by=string ∘ first)), ", "), "]")
