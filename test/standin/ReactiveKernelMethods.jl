# The stand-in for the package (see run.jl in this directory): the source files
# that define methods, scheduled programs, the scheduler, the interpreter, the
# printed form and the checker, loaded from `src/` as they are, beside a hollow
# ReactiveKernels. No source is copied here.
#
# The order of the files and the exported names are read from
# `src/ReactiveKernelMethods.jl`. From a file that needs ReactiveKernels or
# another package, only the definitions named below are taken. When a source
# file of the stand-in starts to call a function from a file that is not
# listed, the call raises an `UndefVarError` that names it: add the file, or the
# name, to `_STANDIN_PARTS`.
__precompile__(false)

module ReactiveKernelMethods

import LinearAlgebra
import ReactiveKernels
import Base: isvalid, read!
using ReactiveKernels: prepare

const _STANDIN_SOURCE = normpath(joinpath(@__DIR__, "..", "..", "src"))

# What the stand-in takes from each source file: all of it, or the definitions
# of the names listed.
const _STANDIN_PARTS = (
    "bindings.jl" => :all,
    "indexed.jl" => :all,
    "state.jl" => :all,
    "program.jl" => :all,
    # The copy that an interpreter keeps of the arrays a black box returns (`_kept`, state.jl).
    "mapped.jl" => (:_mapped_own,),
    # A `MethodSpec` asks of its graph whether the body writes a length as the build saw it written
    # (`_check_kept_lengths`, called in program.jl). The stand-in builds no method that keeps a length, so the
    # check returns at its first line, and what it calls behind that line is not taken.
    "kernel_bank.jl" => (:_check_kept_lengths,),
    # `_each_write` has a method for each mark that a copy leaves in a body while a method is built. The stand-in
    # builds no such method, and takes the two types so that those methods can be defined.
    "kernel_records.jl" => (:_copies_records, :_local_name, :_each_write, :_KnownAgain, :_LeftOut),
    # The interpreter asks it at each call, and holds the numbers of a run to their prototypes where it gets some.
    "number_types.jl" => :all,
    "resolved_program.jl" => :all,
    "resolve_liveness.jl" => :all,
    "resolve_method.jl" => :all,
    "resolved_entry.jl" => :all,
    # The name of a branch that only saves work, which the printed form marks.
    "authoring.jl" => (:_is_guard,),
    # `resolve_method` asks for the schedule kept with a NUTS form's list of
    # inputs. The stand-in has no such form, so the table stays empty and the
    # answer is `nothing`.
    "nuts_state.jl" => (:_NutsEntry, :_NUTS_ENTRIES, :_NUTS_ENTRIES_LOCK, :_body_identity, :_kept_schedule),
    "sampler_transition.jl" => (:SamplerTransition,),
    "program_steps.jl" => :all,
    "program_text.jl" => :all,
    "program_check.jl" => :all,
)

# The name a top-level expression defines, when it is a struct, a method or a
# constant.
_standin_defines(@nospecialize(ex)) = nothing
function _standin_defines(ex::Expr)
    # A docstring or another macro in front of a definition.
    ex.head === :macrocall && return _standin_defines(last(ex.args))
    if ex.head === :const
        assigned = only(ex.args)
        return assigned isa Expr && assigned.head === :(=) && assigned.args[1] isa Symbol ? assigned.args[1] : nothing
    end
    if ex.head === :struct
        name = ex.args[2]
        name isa Expr && name.head === :<: && (name = name.args[1])
        name isa Expr && name.head === :curly && (name = name.args[1])
        return name isa Symbol ? name : nothing
    elseif ex.head === :function || ex.head === :(=)
        signature = ex.args[1]
        while signature isa Expr && signature.head in (:where, :(::))
            signature = signature.args[1]
        end
        signature isa Expr && signature.head === :call || return nothing
        name = signature.args[1]
        name isa Expr && name.head === :curly && (name = name.args[1])
        return name isa Symbol ? name : nothing
    end
    nothing
end

# Evaluate, from a file the stand-in cannot include whole, the definitions of `names`.
function _standin_include(path, names)
    found = Set{Symbol}()
    line = LineNumberNode(1, Symbol(path))
    for ex in Meta.parseall(read(path, String); filename=path).args
        ex isa LineNumberNode && (line = ex; continue)
        name = _standin_defines(ex)
        name in names || continue
        Core.eval(@__MODULE__, Expr(:toplevel, line, ex))
        push!(found, name)
    end
    absent = setdiff(names, found)
    isempty(absent) || error("$path no longer defines $(join(absent, ", ")), which the stand-in takes from it. " *
        "Adjust `_STANDIN_PARTS` in $(@__FILE__).")
end

function _standin_load()
    entry = joinpath(_STANDIN_SOURCE, "ReactiveKernelMethods.jl")
    package = only(ex for ex in Meta.parseall(read(entry, String); filename=entry).args
        if ex isa Expr && ex.head === :module)
    parts = Dict{String,Any}(_STANDIN_PARTS)
    for ex in package.args[3].args
        ex isa Expr || continue
        if ex.head === :export
            Core.eval(@__MODULE__, ex)
        elseif ex.head === :call && length(ex.args) == 2 && ex.args[1] === :include && ex.args[2] isa String
            wanted = pop!(parts, ex.args[2], nothing)
            isnothing(wanted) && continue
            path = joinpath(_STANDIN_SOURCE, ex.args[2])
            wanted === :all ? include(path) : _standin_include(path, wanted)
        end
    end
    isempty(parts) || error("$entry no longer includes $(join(sort!(collect(keys(parts))), ", ")), which the " *
        "stand-in loads. Adjust `_STANDIN_PARTS` in $(@__FILE__).")
end

_standin_load()

end
