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
    kernel::Union{PureKernel,BlackBoxKernel}
    inputs::Tuple{Vararg{Symbol}}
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
end
