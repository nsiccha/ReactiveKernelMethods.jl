# A resolved schedule as one RK kernel. The schedule is handed over as
# ReactiveKernels' structured method form (resolved_procedure.jl), and
# ReactiveKernels builds the kernel from it: it decides which arrays are
# written in place, and owns the lowering, temporaries, error handling and
# exported ABI. Numerical equations stay in their original child graphs.
#
# The steps from a method's text to its kernel, their order and the reasons for
# it are in design/transform-order.md, with those of every other target. A step
# that takes a method or a scheduled program and returns one belongs before this
# file, so that every target that reads the kernel gets it.
#
# `prepare_julia` does not read the kernel. It takes the scheduled program and
# removes the copies nothing needs itself (`_without_needless_copies`,
# forward_copies.jl). The kernel needs no such step: a publication is handed
# over as an assignment by value, and ReactiveKernels' `update_in_place` copies
# a value only where a write in place would otherwise reach a later read of it.

# An input is a port of the kernel under its name in the procedure. These are
# the names ReactiveKernels gives the kernel, its result and its children. An
# input named `result` is spelled `v_result` in the procedure of a kernel
# (`_resolved_procedure`).
const _RESOLVED_GENERATED = r"^callee_[0-9]+$"
function _resolved_port_name(n::Symbol)
    (n === :method_kernel || occursin(_RESOLVED_GENERATED, String(n))) && throw(ArgumentError(
        "resolved_kernel input $n collides with a generated name; rename that quantity"))
    n
end

"""
    resolved_kernel(program, prototypes; bindings=(;), outputs=program.outputs, output_names=outputs)

Lower a resolved method to one RK `KernelSpec`, preserving its ordered calls,
parallel publications, branches, loops, indexed storage and runtime-cache
slots. The kernel's positional inputs follow `program.inputs` and keep their
quantity names; an input whose name is not a plain identifier has the port
name that [`resolved_procedure`](@ref) returns for it, and an input named
`result` has the port `v_result`. Its sole WANT `result`
is the selected output, or a named tuple of all selected outputs in order,
whose fields are named by `output_names` (one distinct name per output, by
position). `prototypes` supplies types, never numerical constants or fixed
array sizes; an input and a runtime-cache slot that names no value of its
layout need one. Construction never calls a model or runs the method.
A branch that the build of the method decided by a size or by a type of its
example is tested as [`resolved_procedure`](@ref) says: the kernel fails with a
`DimensionMismatch` on sizes that decide such a branch the other way, and with
the message "this method was built for ...". A value of another type than its
example's is refused by ReactiveKernels in its own words: a port of the kernel
has the type of the example.

The kernel is `ReactiveKernels.KernelSpec` of the method's structured form
after `Procedures.update_in_place`. The method writes slice updates in place
wherever that gives the same results. It never writes an input array.

This route retains eligible `only_saves_work` tests. Native execution, C,
C++ and WebAssembly can skip the guarded statements. The JAX printer takes
the first arm for a dynamic condition. Building a kernel from the public
[`resolved_procedure`](@ref) instead unfolds eligible guards before printing.
See [`check_only_saves_work`](@ref) for guards that every target tests.

Every black-box operation must be closed over an explicit `PureKernel` in
`bindings`, keyed by its binding name; a method built from `PureKernel`s
needs none. For a method with an open call, cut its `resolved_procedure` at
that call and build the kernel of the cut procedure. RK's backend determines
which resulting types and operations can be emitted. A `MappedKernel` is a
mapped call, which the kernel runs as a loop over the slices on every target;
one whose result is a tuple kept as one value is lowered for native Julia only.

Experimental: see `benchmark/c_emission/README.md` for the validated scope.
"""
function resolved_kernel(program::ResolvedMethod, prototypes::NamedTuple;
        bindings::NamedTuple=(;), outputs=program.outputs, output_names=outputs)
    outputs, output_names = _resolved_selection(:resolved_kernel, program, outputs, output_names)
    foreach(_resolved_port_name, program.inputs)
    lowered = _resolved_procedure(:resolved_kernel, program, prototypes; bindings, outputs, output_names,
        name=:method_kernel, hints=false, open=false)
    ReactiveKernels.KernelSpec(Procedures.update_in_place(lowered.procedure))
end

# Every C++ entry this package emits leaves through RK's portable record ABI as
# a kernel whose one result is `result`. RK owns the ABI; a wasm or R build
# takes the same kernel through `ReactiveKernels.cpp_entry`.
_portable_cpp_source(spec, name) = ReactiveKernels.cpp_source(spec; want=:result, runtime=:portable, name)
_portable_cpp_header(spec, name) = ReactiveKernels.cpp_header(spec; want=:result, runtime=:portable, name)

"""
    cpp_source(program::ResolvedMethod, prototypes; bindings=(;), outputs=program.outputs, output_names=outputs, name=:transition)

Emit a closed resolved method through RK's portable C++ backend. A single
scalar or vector output keeps `ReactiveKernels.cpp_source(runtime=:portable)`'s
pointer/length signature. Several outputs, or tuple and matrix inputs, use RK's
generated record ABI: `int name(const name_inputs*, name_outputs*)`, with input
fields `rk_<input>` in `program.inputs` order and the state in
`outputs.rk_result.rk_<name>`, one field per `output_names` entry in order.
An input or output name that is not a plain identifier has the field of the
name [`resolved_procedure`](@ref) returns for it, and an input named `result`
has the field `rk_v_result`.
Generic C++ leaves low-rank NUTS directions unchecked, so with `D = I` a single
column `U = [1,1]` and `S = [1/4]` can keep `q₁ + q₂` fixed forever.
A `SamplerTransition` passes its public output names, so a free update's
exported locals appear as `rk_<output>` as well. [`cpp_header`](@ref) gives
the matching C declarations. No native callback, RNG or sampler execution is
used during emission. Where the build of the method decided a branch by a size,
the function tests the sizes it is given first ([`resolved_procedure`](@ref)).
On sizes that decide the branch the other way it returns the status 1, as for
any argument it refuses, and carries no message.
Load ReactiveKernelsCpp first (`using ReactiveKernelsCpp`). Emitted sources take the publication scope of the model and data they embed: code from a private model stays private.
"""
function cpp_source(program::ResolvedMethod, prototypes::NamedTuple;
        bindings::NamedTuple=(;), outputs=program.outputs, output_names=outputs, name=:transition)
    _need_back_end(:cpp, :cpp_source)
    _refuse_reassigned(program, "the C++ function")
    _portable_cpp_source(resolved_kernel(program, prototypes; bindings, outputs, output_names), name)
end

"""
    cpp_header(program::ResolvedMethod, prototypes; bindings=(;), outputs=program.outputs, output_names=outputs, name=:transition)

The C declarations for [`cpp_source`](@ref) with the same arguments, which needs
ReactiveKernelsCpp loaded as that does.
"""
function cpp_header(program::ResolvedMethod, prototypes::NamedTuple;
        bindings::NamedTuple=(;), outputs=program.outputs, output_names=outputs, name=:transition)
    _need_back_end(:cpp, :cpp_header)
    _refuse_reassigned(program, "the C++ function")
    _portable_cpp_header(resolved_kernel(program, prototypes; bindings, outputs, output_names), name)
end
