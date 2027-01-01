# `zeros(B)`, `ones(d, B)` and `fill(v, B)` in an update, where each size is a number of the text, `length(x)`, `size(x, k)`, a
# name that only such a size is given to, or a sum, difference or product of these. The build takes the axis from the array
# that the size is read of. The expected values are those of the same lines in plain Julia, written down by hand.
module TestArraysFromSizes

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
isdefined(Main, :JAXOfCases) || Base.include(Main, joinpath(@__DIR__, "jax_of_cases.jl"))

@kernel marked(y) = begin
    # A size that the caller hands on.
    counted!(; slots, n) = begin
        done = zeros(n)
        for k in eachindex(slots)
            done[k] = slots[k] * y[2, 1]
        end
        return done
    end
end

# Parts of different sizes, where each has its own `B`.
@kernel holder(v) = begin
    summed!() = begin
        d, B = 2, length(v)
        made, flags = zeros(d, B), fill(true, B)
        for k in eachindex(v)
            made[:, k] .= v[k]
        end
        return sum(made) + sum(flags)
    end
end

@kernel sized(slots, M, page, pair, out) = begin
    part = marked(M)
    wide = size(M, 2) + 1
    holders = map(holder, pair)
    direct!() = begin
        done = zeros(length(slots))
        for k in eachindex(slots)
            done[k] = 2 * slots[k]
        end
        out = done .+ 1
    end
    # Two names of one line, a matrix, and numbers and truth values that are repeated.
    named!() = begin
        d, B = size(M, 1), length(slots)
        done, flags, twos = zeros(d, B), fill(true, B), fill(2.0, B)
        for k in eachindex(slots)
            done[:, k] = M[:, 1] .* slots[k]
            flags[k] = slots[k] > 1
        end
        out = done[2, :] .* flags .+ twos
    end
    # Sizes made from sizes, through a second name.
    computed!() = begin
        d, B = size(M, 1), length(slots)
        n = 2 * d + B
        both = ones(n - 1, d)
        out = [sum(both), sum(ones(n)), sum(zeros(d, 0))]
    end
    # A field of a record, an array of this update, and whole numbers.
    fields!() = begin
        held = page.index
        made = zeros(length(held))
        count = fill(0, length(made))
        count[1] = 7
        out = 0.5 .* [sum(count), length(count), length(made)]
    end
    # All sizes of an array, several in a tuple, and a part of a list.
    together!() = begin
        like, two, of_part = ones(size(M)), ones((2, length(slots))), ones(length(pair[2]))
        out = [sum(like), sum(two), sum(of_part)]
    end
    rounds!() = begin
        for (p, h) in zip(pair, holders)
            B = length(p)
            out = out .+ summed!(h) .+ sum(ones(3, B))
        end
    end
    # A name that an equation of the state gives, and a size handed to a method.
    handed!() = begin
        out = vcat(zeros(wide), counted!(part; slots, n=length(slots)))
    end
    # One size for two axes.
    square!() = begin
        d, B = size(M, 1), length(slots)
        both = zeros(d, d, B)
        both[:, :, 1] = M
        out = [sum(both), sum(ones(d, d)), sum(fill(0.5, 2 * d, d))]
    end
    # Each way through the branch leaves an array of the one shape.
    branched!() = begin
        B = length(slots)
        made = zeros(B)
        if slots[1] > 2
            made = ones(B)
        end
        out = made .+ 1
    end
    # A number of the run is no size that the build knows, and nor is a name that is given one as well.
    given!(; n) = begin
        made = zeros(n)
        out = sum(made) .+ out
    end
    counting!() = begin
        n = length(slots)
        for k in eachindex(slots)
            n = n + 1
        end
        made = zeros(n)
        out = sum(made) .+ out
    end
    either!() = begin
        n = length(slots)
        if slots[1] > 2
            n = size(M, 1)
        end
        made = zeros(n)
        out = sum(made) .+ out
    end
end

const INPUTS = (; slots=[3, 1, 2], M=[1.0 2.0; 3.0 4.0], page=(; index=[4, 5]), pair=([1.0], [2.0, 3.0]), out=zeros(3))
built(method; inputs=INPUTS, keywords...) =
    compile_state_transition(sized, method, inputs; outputs=(:out,), keywords...)
# slots = [3, 1, 2], M = [1 2; 3 4]: `done[2, :] = [9, 3, 6]`; n = 7, and the entries are 6 * 2 and 7.
const CASES = (
    (:direct!, [7.0, 3.0, 5.0]),
    (:named!, [11.0, 2.0, 8.0]),
    (:computed!, [12.0, 7.0, 0.0]),
    (:fields!, [3.5, 1.0, 1.0]),
    (:together!, [4.0, 6.0, 2.0]),
    # 2 * 1 + 1 + 3 and 2 * 5 + 2 + 6.
    (:rounds!, [24.0]),
    (:handed!, [0.0, 0.0, 0.0, 9.0, 3.0, 6.0]),
    (:square!, [10.0, 4.0, 4.0]),
    (:branched!, [2.0, 2.0, 2.0]),
)

@testset "an array made from sizes" begin
    for (method, expected) in CASES
        # `out` keeps its shape: the ones of this method are longer.
        inputs = (; INPUTS..., out=zeros(length(expected)))
        s = built(method; inputs)
        @test run!(s).out == expected
        @test transition!(prepare_julia(s)).out == expected
    end
    Main.JAXOfCases.test_jax((string(method)[1:end-1] =>
        (built(method; inputs=(; INPUTS..., out=zeros(length(expected)))), (expected,)) for (method, expected) in CASES)...)
end

@testset "a number that `constants` gives" begin
    s = built(:given!; constants=(; n=2))
    @test run!(s).out == transition!(prepare_julia(s)).out == zeros(3)
end

@testset "another size at the next build" begin
    inputs = (; INPUTS..., slots=[3, 1, 2, 5], out=zeros(4))
    @test run!(built(:named!; inputs)).out == [11.0, 2.0, 8.0, 17.0]
    @test transition!(prepare_julia(built(:named!; inputs))).out == [11.0, 2.0, 8.0, 17.0]
end

# The build decides a condition on the size of such an array, and the method has no other arm. JAX cannot read an entry of
# an array without one, also not in an arm that never runs.
@kernel decided(w, point, out) = begin
    with_first(v, x) = begin
        y = x
        if length(v) > 0
            y = x .+ v[1]
        end
        return y
    end
    none!() = (v = zeros(0); out = with_first(v, w))
    one!() = (v = ones(1); out = with_first(v, w))
    sized!() = (v = zeros(length(point)); out = with_first(v, w))
    named!() = (d = length(point); v = fill(2.0, d); out = with_first(v, w))
    columns!() = begin
        v = zeros(2, 0)
        out = w
        if size(v, 2) > 0
            out = w .+ v[1, 1]
        end
    end
    # Both lines give `v` the same size.
    either!() = begin
        v = zeros(1)
        if w[1] > 0
            v = ones(1)
        end
        out = with_first(v, w)
    end
end
@testset "a condition on the size of an array made from sizes" begin
    cases = ((:none!, [1.0, 2.0]), (:one!, [2.0, 3.0]), (:sized!, [1.0, 2.0]), (:named!, [1.0, 2.0]), (:columns!, [1.0, 2.0]),
        (:either!, [2.0, 3.0]))
    build(method) = compile_state_transition(decided, method, (; w=[1.0, 2.0], point=Float64[], out=zeros(2)); outputs=(:out,))
    for (method, expected) in cases
        s = build(method)
        @test run!(s).out == transition!(prepare_julia(s)).out == expected
    end
    Main.JAXOfCases.test_jax((string(method)[1:end-1] => (build(method), (expected,)) for (method, expected) in cases)...)
end

@testset "a size that the build does not know" begin
    for (method, inputs) in ((:given!, (; INPUTS..., n=2)), (:counting!, INPUTS), (:either!, INPUTS))
        @test_throws r"knows no shape for the result of `made = zeros\(n\)`" built(method; inputs)
    end
end

end
