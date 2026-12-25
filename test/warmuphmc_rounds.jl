# A round of a warm-up as a program of what the chain carries, and the comparison of two chains' carried values. The
# tests of the warm-ups' targets include this file in their own modules.
using ReactiveKernelMethods

# What the chain carries goes in and comes out. `data` are the names of the values that stay the same for a run.
function round_program(method, data=())
    sources = Tuple(q.name for q in method.method.graph.quantities if q.kernel === nothing)
    carried = warmuphmc_carried(method)
    valid = (carried..., data...)
    resolve_method(method.method; valid, outputs=carried, locals=Tuple(n for n in sources if n ∉ valid))
end
values_of(state, method) = map(n -> deepcopy(read!(state, n)), warmuphmc_carried(method))
destination(x::AbstractArray) = similar(x)
destination(x::Union{Tuple,NamedTuple}) = map(destination, x)
destination(_) = nothing

# Counts, keys and flags are equal. Two compilers may round the arithmetic between them differently.
agree(a::T, b::T) where {T<:AbstractFloat} = isequal(a, b) || isapprox(a, b; atol=sqrt(eps(T)), rtol=sqrt(eps(T)))
agree(a::AbstractArray{T}, b::AbstractArray{T}) where {T<:AbstractFloat} = size(a) == size(b) && all(agree.(a, b))
agree(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(agree, a, b))
agree(a::NamedTuple{N}, b::NamedTuple{N}) where {N} = agree(Tuple(a), Tuple(b))
agree(a, b) = typeof(a) == typeof(b) && isequal(a, b)
disagreeing(names, a, b) = [n for (n, x, y) in zip(names, a, b) if !agree(x, y)]

function refusal(f)
    try
        f()
    catch error
        error isa ArgumentError || rethrow()
        return error.msg
    end
    "no refusal"
end
