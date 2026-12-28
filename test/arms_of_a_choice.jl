using Test, ReactiveKernelMethods

# A matrix of one row and a transposed vector have the same type of entries and the same axes. Julia calculates in different
# ways with the two: with `A = [1.0 2.0]` and `w = [1.0, 2.0]`, `A * w` is `[5.0]` and `transpose(w) * w` is `5.0`. A method
# has one shape for a value. So a choice between the two is refused, whatever reads it, and also where `hints` or an
# earlier line gives its result a shape. Every text below stands with each of the two in the first arm.
module ArmsOfAChoice
using LinearAlgebra: dot
using ReactiveKernelMethods: @kernel
const choose = Base.ifelse
unread(xs...) = first(xs)

# The lines of an update, the examples in `hints`, and the choice as the refusal shows it.
texts(a, b) = (
    a_product = (:(p = ifelse(u > 0, $a, $b) * w; x = sum(p)), (;), "ifelse(u > 0, $a, $b)"),
    with_a_hint = (:(p = ifelse(u > 0, $a, $b) * w; x = sum(p)), (; p=[0.0]), "ifelse(u > 0, $a, $b)"),
    after_a_line = (:(p = A * w; p = ifelse(u > 0, $a, $b) * w; x = sum(p)), (;), "ifelse(u > 0, $a, $b)"),
    in_a_ternary = (:(p = (u > 0 ? $a : $b) * w; x = sum(p)), (; p=[0.0]), "u > 0 ? $a : $b"),
    by_another_name = (:(r = choose(u > 0, $a, $b); p = r * w; x = p == 5.0 ? 1.0 : 2.0), (;), "choose(u > 0, $a, $b)"),
    in_one_line = (:(x = ifelse(u > 0, $a, $b) * w == 5.0 ? 1.0 : 2.0), (;), "ifelse(u > 0, $a, $b)"),
    in_a_sum = (:(r = ifelse(u > 0, $a, $b); x = sum(r)), (;), "ifelse(u > 0, $a, $b)"),
    of_a_name = (:(r = zero(A); r = u > 0 ? $a : $b; x = sum(r)), (;), "u > 0 ? $a : $b"),
    in_a_let = (:(x = let v = 2 .* w; sum(ifelse(u > 0, $a, $b) * v) end), (;), "ifelse(u > 0, $a, $b)"))
const REFUSED = [(name, order, text...) for (order, arms) in (("the matrix first", (:A, :(transpose(w)))),
    ("the vector first", (:(transpose(w)), :A))) for (name, text) in pairs(texts(arms...))]

# The transposed vector has a name.
named(first) = :(t = transpose(w); r = $(first ? :(ifelse(u > 0, t, A)) : :(ifelse(u > 0, A, t))); x = sum(r))

# The choice stands in the equations of a kernel that the line calls, and in one of the state.
@kernel picked(u, w, A) = begin
    r = u > 0 ? A : transpose(w)
    value = sum(r)
end
@kernel picked_product(u, w, A) = begin
    r = ifelse(u > 0, transpose(w), A)
    value = r * w
end
@kernel of_the_state(x, u, w, A) = begin
    r = ifelse(u > 0, A, transpose(w))
    go!() = (x = sum(r))
end
# The build decides this choice.
@kernel decided(x, w, A, flag) = begin
    go!() = begin
        r = flag ? A : transpose(w)
        x = sum(r)
    end
end
# The block around the text gives the function its name.
const of_a_block = let pick = Base.ifelse
    @kernel of_a_block(x, u, w, A) = begin
        go!() = (x = sum(pick(u > 0, A, transpose(w))))
    end
end

# What is built: two arms of one kind, and the texts that the refusal and the changelog name in place of a refused one.
const BUILT = (
    of_matrices = :(p = ifelse(u > 0, A, 2 .* A) * w; x = sum(p)),
    of_vectors = :(p = ifelse(u > 0, transpose(w), transpose(2 .* w)) * w; x = p),
    with_a_matrix_as_input = :(p = ifelse(u > 0, A, B) * w; x = sum(p)),
    sums_in_the_arms = :(x = u > 0 ? sum(A) : sum(w)),
    products_in_the_arms = :(p = u > 0 ? sum(A * w) : dot(w, w); x = p == 5.0 ? 1.0 : 2.0))
state(name, lines) = Core.eval(@__MODULE__, :(@kernel $name(x, u, w, A, B) = begin
    go!() = $lines
end))
in_julia(lines) = Core.eval(@__MODULE__, :((x, u, w, A, B) -> ($lines; x)))
end

@testset "the arms of a choice" begin
    C = ArmsOfAChoice
    inputs(u) = (; x=0.0, u, w=[1.0, 2.0], A=[1.0 2.0], B=[3.0 4.0])
    build(s, given; more...) = Base.invokelatest(compile_state_transition, s, :go!, given; outputs=(:x,), more...)
    without_b(u) = Base.structdiff(inputs(u), (; B=0))
    apart(choice) = "One arm of `$choice` is a matrix and the other a transposed vector. "
    @testset "$name, $order" for (name, order, lines, hints, choice) in C.REFUSED
        # Julia has a value for each arm.
        @test all(u -> Base.invokelatest(C.in_julia(lines), inputs(u)...) isa Float64, (1.0, -1.0))
        @test_throws apart(choice) build(C.state(:refused, lines), inputs(1.0); hints)
    end
    @testset "a transposed vector under a name, first: $first" for first in (true, false)
        @test_throws apart(first ? "ifelse(u > 0, t, A)" : "ifelse(u > 0, A, t)") build(C.state(:refused, C.named(first)), inputs(1.0))
    end
    @testset "a choice in a kernel" begin
        called(lines) = Core.eval(C, :(@kernel calls(x, u, w, A, B) = begin
            go!() = $lines
        end))
        @test_throws apart("u > 0 ? A : transpose(w)") build(called(:(x = picked(u, w, A))), inputs(1.0))
        @test_throws apart("ifelse(u > 0, transpose(w), A)") build(called(:(p = picked_product(u, w, A); x = sum(p))), inputs(1.0);
            hints=(; p=[0.0]))
        @test_throws apart("ifelse(u > 0, A, transpose(w))") build(C.of_the_state, without_b(1.0))
        # The refusal shows the function, since the text has a name for it that is gone with the block.
        @test_throws "is a matrix and the other a transposed vector. " build(C.of_a_block, without_b(1.0))
    end
    # The choices that the walk over a text finds, with the values that it has for the names.
    @testset "found: $x" for (x, found) in (
            (:(last(ifelse(u > 0, (u, A), (u, transpose(w))))), [:(ifelse(u > 0, (u, A), (u, transpose(w))))]),
            (:(u > 0 ? (; k=u, r=transpose(w)) : (; k=u, r=A)), [:(u > 0 ? (; k=u, r=transpose(w)) : (; k=u, r=A))]),
            (:(unread(A, ifelse(u > 0, A, w')) > 0 && u > 0), [:(ifelse(u > 0, A, w'))]),
            (:(unread(A) * sum(ifelse(u > 0, A, w'))), [:(ifelse(u > 0, A, w'))]),
            (:(ifelse(u > 0, A, w') * w == 5.0 ? 1.0 : 2.0), [:(ifelse(u > 0, A, w'))]),
            (:(ifelse(u > 0, A, 2 .* A) * w), []), (:(ifelse(u > 0, w', transpose(w)) * w), []), (:(u > 0 ? 1.0 : A), []),
            (:(ifelse.(u > 0, A, w')), []))
        arms = Any[]
        names = Dict{Symbol,Any}(:u => 1.0, :w => [1.0, 2.0], :A => [1.0 2.0], ReactiveKernelMethods._SECOND_PASS => true,
            ReactiveKernelMethods._ARMS_APART => arms)
        ReactiveKernelMethods._layout_expr(x, names, C)
        @test arms == found
    end
    # Both arms are transposed vectors, so the name holds one, whatever its example says.
    @testset "a name with an example that is given a transposed vector by each arm" begin
        lines = :(r = u > 0 ? transpose(w) : transpose(2 .* w); p = r * w; x = sum(p))
        @test_throws "`r` is given a transposed vector. A name keeps one as a matrix of one row, and Julia gives `p = r * w` another" (
            build(C.state(:refused, lines), inputs(1.0); hints=(; r=[1.0 2.0])))
    end
    @testset "built: $name, u = $u" for (name, lines) in pairs(C.BUILT), u in (1.0, -1.0)
        value = Base.invokelatest(C.in_julia(lines), inputs(u)...)
        s = build(C.state(:built, lines), inputs(u))
        @test (only(values(run!(s))), only(values(transition!(prepare_julia(s))))) == (value, value)
    end
    # The build decides this choice, so only one arm is there.
    @testset "built: a choice by a name of `constants`, $flag" for flag in (true, false)
        s = build(C.decided, (; x=0.0, w=[1.0, 2.0], A=[1.0 2.0]); constants=(; flag))
        @test (only(values(run!(s))), only(values(transition!(prepare_julia(s))))) == (3.0, 3.0)
    end
end
