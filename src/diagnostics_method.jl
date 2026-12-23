# The diagnostics of saved draws as a method (`ess_rhat_method`): the state `ess_rhat_point` of diagnostics.jl with an
# update that changes nothing. Included after the files that compile a state and an update into a method.

# A look changes nothing. Its numbers are fields of the state, so the method computes them from the values of the
# call and stores nothing.
@kernel _look!(saved) = begin
end

"""
    ess_rhat_method(; draws, counted, n = size(draws, 2) ÷ length(counted))

The diagnostics of saved draws as a method: a `SamplerTransition` on the state [`ess_rhat_point`](@ref), with the
inputs `draws`, `counted` and `n` and the outputs `ess_bulk`, `ess_tail`, `rhat` and `finite`, which are the four
results of [`worst_ess_rhat`](@ref).

`draws` and `counted` are examples. The method is for their sizes and for the element type of `draws`, `Float64`
or `Float32`, and it keeps copies of them and `n` as the values of an input that a call leaves out.

With `Float32` draws the Julia forms compute in `Float64`, as [`worst_ess_rhat`](@ref) does, and give the result of
the same values as `Float64`. `jax_source` then emits a module for `Float32`, in which every float is single
precision and the results carry its rounding; `jax_source(look; float_type = Float64)` emits the module for
`Float64`. The module for `Float32` needs JAX's 64-bit mode on today, and its floats stay single precision there.
Without that mode JAX raises an `OverflowError` when it traces the module, at the check that ReactiveKernels writes
for the division by a run-time number in the autocovariances.

    look = ess_rhat_method(; draws, counted)
    run!(look; n = 100).rhat                                  # interpreted
    prepared = prepare_julia(look)
    transition!(prepared; draws = later, n = 250).ess_bulk    # compiled Julia
    jax_source(look)                                          # the same method as a JAX module
    cpp_source(look)                                          # and as portable C++

A look changes nothing: the method's update is empty and every output is a field of the state, computed from the
values of the call. `n` is a run-time number in every form.
"""
function ess_rhat_method(; draws::AbstractMatrix, counted::AbstractVector{Bool},
        n::Integer=size(draws, 2) ÷ max(length(counted), 1))
    T = eltype(draws)
    T === Float64 || T === Float32 ||
        throw(ArgumentError("draws holds $T values; the method is for Float64 or Float32 draws"))
    chains = length(counted)
    chains >= 1 || throw(ArgumentError("counted must have an entry for at least one chain"))
    size(draws, 2) % chains == 0 || throw(DimensionMismatch(
        "draws has $(size(draws, 2)) columns, which is not a whole number of columns for each of $chains chains"))
    capacity = size(draws, 2) ÷ chains
    0 <= n <= capacity || throw(ArgumentError("n is $n; a chain has $capacity columns"))
    inputs = (; draws=Matrix{T}(draws), counted=Vector{Bool}(counted), n=Int(n))
    compile_state_transition(ess_rhat_point, _look!, inputs;
        hints=(; got=(0.0, 0.0, 0.0, true)), outputs=(:ess_bulk, :ess_tail, :rhat, :finite))
end
