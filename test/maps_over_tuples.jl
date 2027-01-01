# `map(f, xs)` in an update whose function calls no method. Over a tuple of known length the build writes the call out for each
# entry. So it knows the parts of the result, each with a size of its own, and JAX has no list to map over. Over an array the
# call stays a part of its equation. Each value below is that of the same lines in plain Julia, written down by hand.
module TestMapsOverTuples

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
isdefined(Main, :JAXOfCases) || Base.include(Main, joinpath(@__DIR__, "jax_of_cases.jl"))

@kernel member(x, w) = begin
    scaled = w .* x
    move!(; by) = (x = x .+ by)
end
# A text that is given the states as an argument. It does not say that the entries are states.
@kernel sum_of_fields!(members) = begin
    xs = map(m -> m.x, members)
    total = 0.0
    for (x,) in zip(xs)
        total += sum(x)
    end
    return total
end

@kernel mapped(records, arrays, lists, single, weights, v, a, ys, out) = begin
    members = map(member, ys, weights)
    frame(k) = (; k, made=map(r -> k .* r.x, records))
    fields!() = begin
        xs = map(r -> r.x, records)
        for (x,) in zip(xs)
            a += sum(x)
        end
    end
    # A function by its name.
    named!() = begin
        none = map(zero, arrays)
        for (n, x) in zip(none, arrays)
            a += sum(n) + length(n) * x[1]
        end
    end
    joined!() = (out = vcat(map(r -> vec(r.x), records)...))
    # A tuple with one part is no second name of the part.
    one_part!() = begin
        made = map(x -> 2 .* x, single)
        a += sum(made[1]) + 10 * length(made)
    end
    two!() = begin
        made = map((x, w) -> w .* x, arrays, weights)
        for (m,) in zip(made)
            a += sum(m)
        end
    end
    returned!() = begin
        held = frame(2.0)
        for (m,) in zip(held.made)
            a += held.k * sum(m)
        end
    end
    inside!() = (a += sum(first(map(x -> 2 .* x, arrays))))
    filled!() = (out .= vcat(map(x -> 2 .* x, arrays)...))
    added!() = (out .+= vcat(map(x -> 2 .* x, arrays)...))
    entry!() = (out[2] += sum(vcat(map(x -> 2 .* x, arrays)...)))
    of_states!() = begin
        move!(members[1]; by=1.0)
        a = sum_of_fields!(members)
    end
    # Over an array, and over the array of an entry inside a `map` over a tuple.
    array!() = (a += sum(map(x -> 2 * x, v)))
    both!() = begin
        sums = map(r -> sum(map(x -> x + r.k, r.x)), records)
        for (s,) in zip(sums)
            a += s
        end
    end
    lists!() = begin
        made = map(l -> map(x -> 2 .* x, l), lists)
        for (l,) in zip(made)
            for (x,) in zip(l)
                a += sum(x)
            end
        end
    end
end

const INPUTS = (; records=((; x=[1.0, 2.0], k=2.0), (; x=[5.0, 7.0, 8.0], k=3.0)), arrays=([1.0, 2.0], [5.0, 7.0, 8.0]),
    lists=(([1.0], [2.0, 0.0]), ([3.0],)), single=([1.0, 2.0],), weights=(2.0, 10.0), v=[1.0, 2.0, 3.0], a=1.0, ys=([1.0, 2.0], [4.0]), out=ones(5))
const CASES = (
    (:fields!, 24.0),                            # 1 + 3 + 20
    (:named!, 18.0),                             # 1 + 2 * 1 + 3 * 5
    (:joined!, [1.0, 2.0, 5.0, 7.0, 8.0]),
    (:one_part!, 17.0),                          # 1 + 2 * 3 + 10 * 1
    (:two!, 207.0),                              # 1 + 2 * 3 + 10 * 20
    (:returned!, 93.0),                          # 1 + 2 * 2 * 23
    (:inside!, 7.0),                             # 1 + 2 * 3
    (:filled!, [2.0, 4.0, 10.0, 14.0, 16.0]),
    (:added!, [3.0, 5.0, 11.0, 15.0, 17.0]),
    (:entry!, [1.0, 47.0, 1.0, 1.0, 1.0]),
    (:of_states!, 9.0),                          # (2 + 3) + 4
    (:array!, 13.0),                             # 1 + 2 * 6
    (:both!, 37.0),                              # 1 + (3 + 2 * 2) + (20 + 3 * 3)
    (:lists!, 13.0))                             # 1 + 2 * 6
result_of(method) = method in (:joined!, :filled!, :added!, :entry!) ? :out : :a
built(method) = compile_state_transition(mapped, method, INPUTS; outputs=(result_of(method),))

@testset "$method" for (method, expected) in CASES
    s = built(method)
    @test only(values(run!(s))) == expected
    @test only(values(transition!(prepare_julia(s)))) == expected
end
@testset "JAX" begin
    Main.JAXOfCases.test_jax((chop(string(method)) => (built(method), (expected,)) for (method, expected) in CASES)...)
end

end
