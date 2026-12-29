# What a method has when it is built from pieces and names arrays in
# `stored_outside` in the same call (src/kernel_extensions.jl,
# src/stored_outside.jl), and two more things that only hold where both are
# there: a state with an update among its inputs that an observer holds, and a
# quorum method that names what a batch holds in common beside the inputs an
# extension added. Nothing it uses beyond the builders is exported. It runs in
# the suite (runtests.jl) and alone:
#
#     julia --project=test test/stored_with_extensions.jl
module StoredWithExtensions
using LinearAlgebra: dot
using Test
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
const R = ReactiveKernelMethods

gaussian(q, control) = (-dot(q, q) / 2, -q)
warmup_target() = BlackBoxKernel(:value_and_gradient; native=NativeBinding(gaussian))
nuts_target() = BlackBoxKernel(:eval; native=NativeBinding(gaussian))

# An observer that takes none of the values the points pass.
@kernel leaf_count() = begin
    observe_initial!() = begin
        visited = 0
    end
    observe_leaf!() = begin
        visited += 1
    end
end
# The warm-up's step-size search must leave this name free for an observer.
@kernel error_count(search_limit) = begin
    observe_initial!() = begin
        exceeded = 0
    end
    observe_leaf!(; energy_error) = begin
        if abs(energy_error) > search_limit
            exceeded += 1
        end
    end
end
# A state that tells whoever holds it each count, by an update among its
# inputs. Given none, it calls nothing.
@kernel tells(seen; tell! = nothing) = begin
    count!() = begin
        seen += 1
        tell!(seen)
    end
end
# An observer that holds it and gives it no update. The count is a field of
# the observer's own.
@kernel leaf_tells() = begin
    calls = tells(told_seen)
    observe_initial!() = begin
        told_seen = 0
    end
    observe_leaf!() = begin
        count!(calls)
    end
end

# Whether each indexed write of `name` in a body stands inside a branch.
function indexed_writes(x, name, inside=false, found=Bool[])
    if x isa R.Sequence
        foreach(i -> indexed_writes(i, name, inside, found), x.instructions)
    elseif x isa R.Choose
        indexed_writes(x.yes, name, true, found)
        indexed_writes(x.no, name, true, found)
    elseif x isa R.Repeat
        indexed_writes(x.body, name, inside, found)
    elseif x isa R.While
        isnothing(x.test) || indexed_writes(x.test, name, inside, found)
        indexed_writes(x.body, name, inside, found)
    elseif x isa R.Transition && x.kernel isa R._ReplaceSlice && x.outputs == (name,)
        push!(found, inside)
    end
    found
end

@testset "a method from pieces stores a row and a draw after their branches, with an observer and without" begin
    # A ring of rows, so that the chain's recorder writes a row where it keeps a leaf.
    prototype = warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
        segment_evaluations=8, segment_length=8, halo=:ring)
    plain = warmuphmc_method(; value_and_gradient=warmup_target(), prototype)
    observed = warmuphmc_method(; value_and_gradient=warmup_target(), prototype, observers=(leaf_count,))
    @test haskey(observed.method.graph.index, :visited)
    # The text writes each of the three arrays in a branch. No write of them is left in one: the pieces
    # hand `stored_outside` on, and the stores move when the observer's text is built too.
    @testset "$array" for array in (:halo_positions, :halo_gradients, :draws)
        for method in (plain, observed)
            writes = indexed_writes(method.method.body, array)
            @test !isempty(writes)
            @test !any(writes)
        end
    end
    # An observer writes nothing that the chain reads, so the rows, the draws and every other value that
    # the plain chain carries are the same values after the same rounds.
    start = (; key=UInt64(11), position=[0.3, -0.2], inverse_mass=ones(2))
    a = warmuphmc_state(plain, prototype; start...)
    b = warmuphmc_state(observed, prototype; start...)
    for _ in 1:60
        R._run!(a, plain.method.body)
        R._run!(b, observed.method.body)
    end
    @test all(name -> isequal(read!(a, name), read!(b, name)), warmuphmc_carried(plain))
    # Each of the three arrays that are stored after their branches has been written.
    @test all(name -> any(!iszero, read!(b, name)), (:halo_positions, :halo_gradients, :draws))
    @test read!(b, :visited) > 0
end

@testset "a quorum method names what a batch holds in common beside the inputs an extension added" begin
    prototype = warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
        segment_evaluations=8, segment_length=8)
    method = warmuphmc_method(; value_and_gradient=warmup_target(), prototype, observers=(error_count,),
        inputs=(; search_limit=0.5))
    @test method.common == [:segment_evaluations]
    @test keys(method.inputs) == (:search_limit,)
    @test :search_limit in warmuphmc_carried(method)
    chains = [warmuphmc_state(method, prototype; key=UInt64(k), position=[0.3, -0.2], inverse_mass=ones(2))
        for k in (11, 12)]
    @test all(chain -> read!(chain, :search_limit) == 0.5, chains)
    # Two chains of one prototype are a batch.
    quorum_state(chains, method)
    # A chain that was built with another count is not of that batch, whatever an extension added.
    other = warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
        segment_evaluations=4, segment_length=8)
    odd = warmuphmc_state(method, other; key=UInt64(13), position=[0.3, -0.2], inverse_mass=ones(2))
    @test_throws "segment_evaluations" quorum_state([chains[1], odd], method)
    run!(first(chains), method.method)
    @test read!(first(chains), :search_limit) == 0.5
end

@testset "an observer holds a state that has an update among its inputs" begin
    args = (; key=UInt64(731), position=[0.3, -0.2], control=(), step_size=0.25, inverse_mass=ones(2), max_depth=6)
    method = reactive_nuts_method(; value_and_gradient=nuts_target(), observers=(leaf_tells,))
    state = reactive_nuts_state(method; args...)
    run!(state, method)
    n = read!(state, :n_states)
    @test n > 1
    # The held state was given no update, so its call of `tell!` does nothing, and it counts every leaf
    # in the observer's field.
    @test read!(state, :told_seen) == n
end

end # module
