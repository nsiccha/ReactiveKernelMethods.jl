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
entries of each element type that one chain has.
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

Compile a resolved method into one kernel that runs it for `chains` chains at
once, and set aside the storage of every chain. [`transition!`](@ref) then runs
it. Use it as [`prepare_julia`](@ref) is used for one chain: `prototypes` is a
named tuple with one chain's example of every input and output, and of what a
black box takes and gives where a function answers it, for their types and
sizes. A device takes numbers, arrays of numbers, and tuples and named tuples of
them.

**One call is one launch**, and it returns when every chain has finished. So
resolve the method to a whole transition, a segment of transitions or a round,
with the gradient inside. A method of one leapfrog step works too, and then the
host waits for the device at every step.

- `shared` names the inputs that are the same for all chains. They are passed as
  one chain has them, and an array among them is read where it is.
- `keep` names values that stay on the device from one call to the next. They are
  neither passed to `transition!` nor returned. Set each once with
  `ReactiveKernels.ProceduresDevice.keep!(device, name, value)`, with the chains
  on the last axis, and read it with `ReactiveKernels.ProceduresDevice.kept(device, name)`.
- `bindings` answers the method's black boxes inside the kernel, by name. A
  `PureKernel` is inlined. A function is called with the chain's own arrays, has
  to compile for the device, and returns what the black box returns.
  `gradient = :eval => kernel` says the same of the target alone. A black box
  without an answer is refused: this entry never stops the chains to wait for the
  host.
- `storage` is the number of entries of each element type that a chain gets, such
  as `[Float64 => 200, Int => 20, Bool => 10]`. Without it ReactiveKernels works
  it out from the method's steps, for every branch and any number of passes
  (`storage_bound`), with the sizes and the integers of `prototypes`. For a method
  whose steps do not say, one run on `prototypes` is measured and doubled, and a
  chain that takes a longer way can then run out. Such a chain fails, and
  [`device_failure`](@ref) says so.
- `to` moves an array to the device, such as `CuArray`, and every array passed
  later has to be there already.
- `backend` is a backend of KernelAbstractions to launch on, such as `CPU()`.
  Without one the arrays choose it, and ordinary arrays run one chain after
  another. Load KernelAbstractions, and the package of a card, to have one.

```julia
using ReactiveKernelMethods
using ReactiveKernels: @kernel
using KernelAbstractions: CPU
using ReactiveKernels.ProceduresDevice: keep!, kept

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
    kernels, functions = _device_answers(program, gradient, bindings)

    lowered = resolved_procedure(program, prototypes; bindings=kernels)
    names = lowered.names
    procedure = Procedures.update_in_place(lowered.procedure)
    kept_examples = NamedTuple{map(n -> names[n], keep)}(map(n -> examples[n], keep))
    if storage === nothing
        # A shared array is no storage of a chain, whatever its size.
        inputs = map(n -> n in shared ? _device_shared(examples[n]) : examples[n], program.inputs)
        storage = _device_storage(procedure, inputs, kept_examples, functions)
    end
    # Without storage for the derivatives every chain would fail, and none would say why.
    derivatives = any(f -> f isa ProceduresDevice.DeviceGradient, Tuple(functions))
    storage = Dict{Type,Int}(storage)
    method = prepare_device(procedure, chains; storage, keep=kept_examples, externals=functions, derivatives, to)

    port(name, shared) = name in keep ? _KeptPort(method.kept[names[name]]) :
        name in shared ? _SharedPort(_julia_layout(examples[name])) : _device_layout(examples[name], Int(chains))
    DeviceWorkspace(method, backend,
        NamedTuple{program.inputs}(map(n -> port(n, shared), program.inputs)),
        NamedTuple{program.outputs}(map(n -> port(n, ()), program.outputs)),
        to(zeros(Int, chains)), Dict{Symbol,Symbol}(n => names[n] for n in keep),
        Set{Symbol}(n for n in keep if n in program.inputs), Procedures.error_sites(procedure), storage)
end

_on_device(@nospecialize(x)) = x isa Union{Number,AbstractArray{<:Number}} || x isa _JuliaProduct && all(_on_device, Tuple(x))

function _device_names(keyword::Symbol, names, known, what)
    for name in names
        name in known || throw(ArgumentError("`$keyword` names `$name`, which is none of the method's $what $(Tuple(known))"))
    end
end

# What answers each black box inside the kernel: the kernels that are inlined,
# and the functions that are called.
function _device_answers(program::ResolvedMethod, @nospecialize(gradient), @nospecialize(bindings::NamedTuple))
    if gradient !== nothing
        gradient isa Pair{Symbol,<:PureKernel} || throw(ArgumentError(
            "`gradient` takes the target's name and a kernel, `:eval => kernel`; " *
            "a function that returns the value and the gradient goes into `bindings`"))
        haskey(bindings, first(gradient)) && throw(ArgumentError(
            "`gradient` and `bindings` both answer the black box `$(first(gradient))`"))
        bindings = merge(bindings, NamedTuple{(first(gradient),)}((last(gradient),)))
    end
    called = unique(Symbol[site.kernel for site in resolved_kernel_sites(program)])
    for name in keys(bindings)
        name in called || throw(ArgumentError("`bindings` answers `$name`, and the method calls no black box of that name"))
    end
    for name in called
        haskey(bindings, name) || throw(ArgumentError("nothing answers the black box `$name` inside the kernel: " *
            "give a kernel or a function for it, as in `bindings = (; $name = f)`"))
    end
    kernels = filter(n -> bindings[n] isa PureKernel, keys(bindings))
    functions = filter(n -> !(n in kernels), keys(bindings))
    NamedTuple{kernels}(bindings), NamedTuple{functions}(bindings)
end

function _device_storage(procedure, inputs::Tuple, keep::NamedTuple, externals::NamedTuple)
    try
        ProceduresDevice.storage_bound(procedure, inputs...; keep, externals)
    catch e
        e isa Procedures.ProcedureError || rethrow()
        needed = ProceduresDevice.storage_needed(procedure, inputs...; keep, externals)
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

Run a method from [`prepare_device`](@ref) once for every chain. `inputs` has the
method's inputs by name and `results` an array for each of its outputs, which the
call fills. An array has the chains on its last axis: a number of a chain is an
entry of a vector, a vector a column of a matrix, and a tuple is a tuple of such
arrays. An input named in `shared` is given as one chain has it. What the chains
keep is in neither, and has to be set once with `keep!` before the first call.
`inputs` may hold more names than the method reads.

A kernel cannot throw. `failures` holds a number for each chain: 0, or where the
chain failed, which [`device_failure`](@ref) puts into words. **Look at it after
every call.** A chain that failed has written no result, and what it keeps means
nothing until it is set again. `failures` belongs to the device method, and the
next call writes over it.
"""
function transition!(device::DeviceWorkspace, results::NamedTuple, inputs::NamedTuple)
    isempty(device.unset) || throw(ArgumentError(
        "set $(join(("`$n`" for n in sort!(collect(device.unset))), ", ")) with `keep!` before the first call"))
    filled = _device_values(device.outputs, results, Val(:result))
    given = _device_values(device.inputs, inputs, Val(:input))
    if device.backend === nothing
        ProceduresDevice.launch!(device.method, device.failures, filled, given)
    else
        ProceduresDevice.launch!(device.backend, device.method, device.failures, filled, given)
    end
    device.failures
end

_kept_name(device::DeviceWorkspace, name::Symbol) = get(device.kept, name) do
    throw(ArgumentError("the chains do not keep `$name`; `keep` of `prepare_device` names what they keep"))
end
function ProceduresDevice.keep!(device::DeviceWorkspace, name::Symbol, value)
    ProceduresDevice.keep!(device.method, _kept_name(device, name), value)
    delete!(device.unset, name)
    nothing
end
ProceduresDevice.kept(device::DeviceWorkspace, name::Symbol) =
    ProceduresDevice.kept(device.method, _kept_name(device, name))

"""
    device_failure(device::DeviceWorkspace, number) -> String

What a chain's number in the result of [`transition!`](@ref) says: 0 is a chain
that succeeded, a positive number a place in the method where it failed, and a
negative number an array operation that failed.
"""
function device_failure(device::DeviceWorkspace, number::Integer)
    number == 0 && return "the chain succeeded"
    if number > 0
        site = device.sites[number]
        # A call that finds no storage reports its own place.
        return site.kind === :failure ? "$(site.message), or $(_no_storage(device))" : site.message
    end
    # The numbers that `ReactiveKernels.ProceduresDevice.status` documents.
    number == -1 ? _no_storage(device) :
    number == -2 ? "an index is out of range" :
    number == -3 ? "arrays of different sizes meet in an array operation" :
    number == -4 ? "a reduction of no entries has no value" :
    throw(ArgumentError("a chain does not fail with the number $number"))
end
_no_storage(device) = string("the chain's storage ran out: prepare with more `storage` than ",
    "[", join(("$T => $n" for (T, n) in sort!(collect(device.storage); by=string ∘ first)), ", "), "]")
