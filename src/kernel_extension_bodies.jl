# What the checks of kernel_extensions.jl ask of a built body: two walks over
# the instructions of a method. Their methods are chosen by the types of the
# instructions, which program.jl defines, and a method's signature needs its
# types where it is defined. So this file is included after program.jl, and
# kernel_extensions.jl, which is included before it, only calls the two walks
# where a method is built.

# The quantities that the instructions of a built body assign.
_assigned!(out, x::Union{Assign,SetValue}) = push!(out, x.destination)
_assigned!(out, x::Transition) = union!(out, x.outputs)
_assigned!(out, x::Union{Publish,CopyFields}) = union!(out, x.destinations)
_assigned!(out, x::Sequence) = foreach(i -> _assigned!(out, i), x.instructions)
_assigned!(out, x::Choose) = (_assigned!(out, x.yes); _assigned!(out, x.no))
_assigned!(out, x::Repeat) = (isnothing(x.index) || push!(out, x.index); _assigned!(out, x.body))
_assigned!(out, x::While) = (isnothing(x.test) || _assigned!(out, x.test); _assigned!(out, x.body))
_assigned!(out, ::MethodInstruction) = out

# The quantities that a built body assigns in the statements of an
# `only_saves_work`. Those statements are the first arm of a branch whose
# condition has the guard's name (`_is_guard`, authoring.jl; the lowering never
# turns that test round). A guard whose condition the build knows is no branch
# of the body: its statements run on every target or on none.
_guarded!(out, x::Choose) = _is_guard(x.condition) ? _assigned!(out, x.yes) : (_guarded!(out, x.yes); _guarded!(out, x.no))
_guarded!(out, x::Sequence) = foreach(i -> _guarded!(out, i), x.instructions)
_guarded!(out, x::Repeat) = _guarded!(out, x.body)
_guarded!(out, x::While) = (isnothing(x.test) || _guarded!(out, x.test); _guarded!(out, x.body))
_guarded!(out, ::MethodInstruction) = out
