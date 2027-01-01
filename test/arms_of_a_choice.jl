using Test, ReactiveKernelMethods
import ReactiveKernelsJAX

# A matrix of one row and a transposed vector have the same type of entries and the same axes. Julia calculates in different
# ways with the two: with `A = [1.0 2.0]` and `w = [1.0, 2.0]`, `A * w` is `[5.0]` and `transpose(w) * w` is `5.0`. A method
# has one shape for a value. So a choice between the two is refused, whatever reads it, and also where `hints` or an
# earlier line gives its result a shape. Every text below stands with each of the two in the first arm.
module ArmsOfAChoice
using LinearAlgebra: dot
import ReactiveKernels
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
    in_a_let = (:(x = let v = 2 .* w; sum(ifelse(u > 0, $a, $b) * v) end), (;), "ifelse(u > 0, $a, $b)"),
    # The build follows no name of `(m, n)`, and the choice reads none.
    behind_a_pair = (:(r = let (m, n) = (u, u); ifelse(u > 0, $a, $b) end; p = r * w; x = p == 5.0 ? 1.0 : 2.0),
        (; r=[1.0 2.0]), "ifelse(u > 0, $a, $b)"),
    in_a_condition = (:(x = (let t = ifelse(u > 0, $a, $b); sum(t) > 0 end) ? 1.0 : 2.0), (;), "ifelse(u > 0, $a, $b)"),
    handed_on = (:(r = ifelse(u > 0, identity($a), identity($b)); p = r * w; x = p == 5.0 ? 1.0 : 2.0), (; r=[1.0 2.0]),
        "ifelse(u > 0, identity($a), identity($b))"))
const REFUSED = [(name, order, text...) for (order, arms) in (("the matrix first", (:A, :(transpose(w)))),
    ("the vector first", (:(transpose(w)), :A))) for (name, text) in pairs(texts(arms...))]

# The transposed vector has a name.
named(first) = :(t = transpose(w); r = $(first ? :(ifelse(u > 0, t, A)) : :(ifelse(u > 0, A, t))); x = sum(r))

# The choice stands in the equations of a kernel that the line calls, in one of the state, and in a text where the block
# around it gives the function its name.
const ORDERS = (matrix_first=(:A, :(transpose(w))), vector_first=(:(transpose(w)), :A))
for (order, (a, b)) in pairs(ORDERS)
    @eval @kernel $(Symbol(:picked_, order))(u, w, A) = begin
        r = u > 0 ? $a : $b
        value = sum(r)
    end
    @eval @kernel $(Symbol(:picked_product_, order))(u, w, A) = begin
        r = ifelse(u > 0, $a, $b)
        value = r * w
    end
    # The build has no shape for `sort(w)`, which stands beside the transposed vector or in the condition.
    of_a_pair, of_two = (map(arm -> arm === :A ? :A : row, (a, b)) for row in (:(pair[1]), :t))
    @eval @kernel $(Symbol(:picked_of_a_pair_, order))(u, w, A) = begin
        pair = (transpose(w), sort(w))
        r = ifelse(u > 0, $(of_a_pair...))
        value = r * w
    end
    @eval @kernel $(Symbol(:picked_of_two_, order))(u, w, A) = begin
        t, z = transpose(w), sort(w)
        r = ifelse(u > 0, $(of_two...))
        value = r * w
        return value
    end
    @eval @kernel $(Symbol(:picked_by_an_entry_, order))(u, w, A) = begin
        z = sort(w)
        r = ifelse(z[1] > 0, $a, $b)
        value = r * w
    end
    @eval @kernel $(Symbol(:of_the_state_, order))(x, u, w, A) = begin
        r = ifelse(u > 0, $a, $b)
        go!() = (x = sum(r))
    end
    @eval const $(Symbol(:of_a_block_, order)) = let pick = Base.ifelse
        @kernel of_a_block(x, u, w, A) = begin
            go!() = (x = sum(pick(u > 0, $a, $b)))
        end
    end
end
# The build decides this choice.
@kernel decided(x, w, A, flag) = begin
    go!() = begin
        r = flag ? A : transpose(w)
        x = sum(r)
    end
end

# What is built: two arms of one kind, and the texts that the refusal and the changelog name in place of a refused one.
ReactiveKernels.@kernel function twice_or_not(u, A)
    result = u > 0 ? A : 2 .* A
    return result
end
const BUILT = (
    of_matrices = :(p = ifelse(u > 0, A, 2 .* A) * w; x = sum(p)),
    of_vectors = :(p = ifelse(u > 0, transpose(w), transpose(2 .* w)) * w; x = p),
    with_a_matrix_as_input = :(p = ifelse(u > 0, A, B) * w; x = sum(p)),
    of_matrices_under_a_name = :(r = u > 0 ? A : 2 .* A; p = r * w; x = sum(p)),
    of_vectors_under_a_name = :(r = u > 0 ? transpose(w) : transpose(2 .* w); x = sum(r)),
    of_matrices_in_a_kernel = :(x = sum(twice_or_not(u, A) * w)),
    a_vector_of_a_transposed_one = :(w = u > 0 ? vec(transpose(w)) : 2 .* w; x = sum(w)),
    sums_in_the_arms = :(x = u > 0 ? sum(A) : sum(w)),
    products_in_the_arms = :(p = u > 0 ? sum(A * w) : dot(w, w); x = p == 5.0 ? 1.0 : 2.0))
# Functions of an author, for whose results the build has no shape. Julia infers one type for the results of the first three.
doubled(w) = 2 .* w
turned(w) = transpose(w)
row_of(w) = reshape(w, 1, :)
either(u, w, A) = u > 0 ? transpose(w) : A
opaque(w) = Base.inferencebarrier(transpose(w))
opaque_row(w) = Base.inferencebarrier(reshape(copy(w), 1, :))
@kernel row_kernel(w) = begin
    t = sort(w)
    r = reshape(t, 1, :)
end
@kernel turned_kernel(w) = begin
    t = sort(w)
    r = transpose(t)
end
const A_ROW, A_VECTOR = (; r=[1.0 2.0]), (; r=[1.0, 2.0])
# The lines, what gives `r` a shape beside them, and words of the refusal. Up to 0.1.102 each of these was built. Compiled Julia
# then read a matrix where Julia has the transposed vector. With a vector in the other arm `size(r, 1)` was that of the vector.
const UNSIZED = (
    a_choice = ("r = u > 0 ? A : transpose(doubled(w)); x = r * w == 10.0 ? 1.0 : 2.0", A_ROW,
        "One arm of `u > 0 ? A : transpose(doubled(w))` is a matrix and the other a transposed vector"),
    the_other_order = ("r = ifelse(u > 0, transpose(doubled(w)), A); x = r * w == 10.0 ? 1.0 : 2.0", A_ROW,
        "One arm of `ifelse(u > 0, transpose(doubled(w)), A)` is a matrix and the other a transposed vector"),
    turned_by_a_function = ("r = u > 0 ? A : turned(w); x = r * w == 5.0 ? 1.0 : 2.0", A_ROW, "One arm of `u > 0 ? A : turned(w)`"),
    after_a_line = ("r = zero(A); r = u > 0 ? A : transpose(sort(w)); x = r * w == 5.0 ? 1.0 : 2.0", (;),
        "One arm of `u > 0 ? A : transpose(sort(w))`"),
    beside_a_vector = ("r = u > 0 ? w : transpose(doubled(w)); x = size(r, 1) == 1 ? 1.0 : 2.0", A_VECTOR,
        "One arm of `u > 0 ? w : transpose(doubled(w))` is a vector and the other a transposed vector"),
    a_row_beside_a_vector = ("r = u > 0 ? w : row_of(w); x = size(r, 1) == 1 ? 1.0 : 2.0", A_VECTOR,
        "One arm of `u > 0 ? w : row_of(w)` is a vector and the other a matrix"),
    no_choice = ("r = zero(A); r = transpose(doubled(w)); x = r * w == 10.0 ? 1.0 : 2.0", (;), "`r` is given a transposed vector. "),
    in_an_if = ("r = zero(A); if u > 0; r = A; else; r = turned(w); end; x = r * w == 5.0 ? 1.0 : 2.0", (;),
        "`r` is given a transposed vector. "),
    from_a_kernel = ("r = turned_kernel(w); x = r * w == 5.0 ? 1.0 : 2.0", A_ROW, "`r` is given a transposed vector. "),
    below_a_name = ("r = let t = doubled(w); u > 0 ? A : transpose(t) end; x = r * w == 10.0 ? 1.0 : 2.0", A_ROW,
        "`r` can be given a transposed vector or a matrix of one row, and the types do not tell which. "),
    a_function_with_two = ("r = either(u, w, A); x = r * w == 5.0 ? 1.0 : 2.0", A_ROW, "`r` can be given a transposed vector or a matrix"),
    beside_a_part_without_a_shape = ("r = (doubled(w), transpose(w)); p = last(r) * w; x = p == 5.0 ? 1.0 : 2.0",
        (; r=([1.0, 2.0], [1.0 2.0]), p=5.0), "`r` is given a transposed vector. "),
    without_a_type = ("r = opaque(w); x = r * w == 5.0 ? 1.0 : 2.0", A_ROW, "`r` can be given a transposed vector or a matrix"),
    # The line reads a transposed vector first, for which it is the same.
    beside_a_known_one = ("t = transpose(w); r = opaque(w); x = sum(t * w) + (r * w == 5.0 ? 1.0 : 2.0)", A_ROW,
        "`r` can be given a transposed vector or a matrix"))
# Lines that read the transposed vector `r = transpose(w)` and have one shape for it and for a matrix of one row, while their
# answer depends on the kind, and words of the refusal. Up to 0.1.102 the first gave another value in compiled Julia.
const COMPARED = (
    a_number = ("x = r * w == 5.0 ? 1.0 : 2.0", "so `r * w == 5.0` can have another answer"),
    two_vectors = ("x = isequal(transpose(r), w) ? 1.0 : 2.0", "so `isequal(transpose(r), w)` can have another answer"),
    a_chain = ("x = 3.0 < r * w < 7.0 ? 1.0 : 2.0", "so `3.0 < r * w < 7.0` can have another answer"),
    # Only the second pair of the chain sees the shape.
    late_in_a_chain = ("x = u + 4.0 == 5.0 == r * w ? 1.0 : 2.0", "so `u + 4.0 == 5.0 == r * w` can have another answer"),
    late_in_an_ordered_chain = ("x = u < 3.0 < r * w ? 1.0 : 2.0", "so `u < 3.0 < r * w` can have another answer"),
    among_numbers = ("x = r * w in (5.0, 6.0) ? 1.0 : 2.0", "so `r * w in (5.0, 6.0)` can have another answer"),
    among_the_entries_of_a_vector = ("x = r * w in w ? 1.0 : 2.0", "so `r * w in w` can have another answer"),
    before_a_number = ("x = cmp(r * w, 5.0) == 0 ? 1.0 : 2.0", "so `cmp(r * w, 5.0)` can have another answer"),
    entries_with_each_other = ("x = allequal((r * w, 5.0)) ? 1.0 : 2.0", "so `allequal((r * w, 5.0))` can have another answer"),
    one_of_the_entries = ("x = 5.0 in (r * w, u) ? 1.0 : 2.0", "Julia gives `(r * w, u)` another shape"),
    in_a_let = ("x = let q = r * w; q == 5.0 ? 1.0 : 2.0 end", "Julia gives `q` another shape"),
    in_a_kernel = ("x = comparing_kernel(r, w)", "so `q == 5.0` can have another answer"),
    in_the_second_call_of_a_kernel = ("x = comparing_kernel(A, w) + comparing_kernel(r, w)", "so `q == 5.0` can have another answer"),
    in_an_if = ("if r * w == 5.0; x = 1.0; else; x = 2.0; end", "`r` is given a transposed vector. "))
@kernel comparing_kernel(r, w) = begin
    q = r * w
    y = q == 5.0 ? 1.0 : 2.0
end
const COMPARED_ALIKE = (
    two_products = "x = r * w == r * (2 .* w) ? 1.0 : 2.0",
    in_order = "x = r * w < r * (2 .* w) ? 1.0 : 2.0",
    a_matrix = "x = r == A ? 1.0 : 2.0",
    # The pairs of a chain have operands of other kinds.
    a_chain = "x = u == r == A ? 1.0 : 2.0",
    a_number_among_the_entries = "x = 5.0 in r * w ? 1.0 : 2.0",
    numbers_among_the_entries = "x = any(in(r * w), (5.0, 6.0)) ? 1.0 : 2.0",
    a_set_of_the_entries = "x = issubset(r * w, (5.0, 6.0)) ? 1.0 : 2.0",
    among_matrices = "x = r in (B, A) ? 1.0 : 2.0",
    a_sum = "x = sum(r * w) == 5.0 ? 1.0 : 2.0",
    a_length = "x = 1.0 * length(r * w)",
    an_outer_product = "x = sum(transpose(r) * r)",
    entries = "x = all((r .* A) .> 0.0) ? 1.0 : 2.0")
# Texts of the same functions that agree with Julia, among them those that the refusals name.
const BUILT_UNSIZED = (
    two_vectors = ("r = u > 0 ? w : doubled(w); x = sum(r)", A_VECTOR),
    two_matrices = ("r = u > 0 ? A : row_of(w); x = sum(r * w)", A_ROW),
    a_kernel_with_a_matrix = ("r = u > 0 ? A : row_kernel(w); x = sum(r * w)", A_ROW),
    a_vector_of_a_transposed_one = ("r = u > 0 ? w : vec(transpose(doubled(w))); x = sum(r)", A_VECTOR),
    read_alike = ("r = zero(A); r = transpose(doubled(w)); x = sum(r .* A)", (;)),
    read_alike_without_a_type = ("r = opaque(w); x = sum(r)", A_ROW),
    in_the_line_that_reads_it = ("x = opaque(w) * w", (;)),
    a_vector_transposed_later = ("r = vec(opaque(w)); x = transpose(r) * w", A_VECTOR),
    a_filled_matrix = ("r = zero(A); r .= opaque(w); x = sum(r * w)", (;)),
    a_matrix_filled_with_one = ("r = zero(A); r .= opaque_row(w); x = sum(r * w)", (;)))
# Functions whose branches return different number types, past Julia's union-splitting limit. Julia infers `Any` for them, so
# the build cannot tell what they give, while ReactiveKernelsJAX promotes the numeric arms to `Float64`. Up to 0.1.102 the
# JAX module kept the transposed vector like a vector: `x = sum(r .* w)` was 10.0 there, where Julia has 18.0.
const _FACTOR_F64 = 2.0
const _FACTOR_F32 = 2.0f0
const _FACTOR_I64 = Int64(2)
const _FACTOR_I32 = Int32(2)
const _FACTOR_I16 = Int16(2)
picked_factor(n) = n == 1 ? _FACTOR_F64 : n == 2 ? _FACTOR_F32 : n == 3 ? _FACTOR_I64 : n == 4 ? _FACTOR_I32 : _FACTOR_I16
turned_by_a_union(w) = transpose(picked_factor(length(w) > 0 ? 1 : 5) .* w)
scaled_by_a_union(w) = picked_factor(length(w) > 0 ? 1 : 5) .* w
record_by_a_union(w) = (; a=turned_by_a_union(w), b=1.0)
right_record_by_a_union(w) = (; a=scaled_by_a_union(w), b=1.0)
two_by_a_union(w) = (turned_by_a_union(w), 1.0)
const A_RECORD = (; p=(; a=[1.0, 2.0], b=1.0))
# The lines, the examples, the inputs declared data, and words of the refusal by `jax_source`.
const UNTYPED = (
    a_choice = ("r = u > 0 ? w : turned_by_a_union(w); x = sum(r .* w)", A_VECTOR, (),
        "`r` has the example of a vector, and `u > 0 ? w : turned_by_a_union(w)` can give arrays with different numbers of axes. "),
    its_size = ("r = u > 0 ? turned_by_a_union(w) : w; x = 1.0 * size(r, 1)", A_VECTOR, (),
        "and `u > 0 ? turned_by_a_union(w) : w` can give arrays"),
    beside_data = ("r = u > 0 ? w : turned_by_a_union(w); x = sum(r .* w)", A_VECTOR, (:w,), "can give arrays with different"),
    no_choice = ("r = turned_by_a_union(w); x = sum(r .* w)", A_VECTOR, (),
        "`r` has the example of a vector, and `turned_by_a_union(w)` gives a matrix or a transposed vector. "),
    in_an_if = ("r = zero(w); if u > 0; r = w; else; r = turned_by_a_union(w); end; x = sum(r .* w)", (;), (),
        "gives a matrix or a transposed vector. "),
    in_a_record = ("p = record_by_a_union(w); x = sum(p.a .* w)", A_RECORD, (),
        "`p.a` has the example of a vector, and `record_by_a_union(w)` gives a matrix or a transposed vector. "),
    two_records = ("p = u > 0 ? right_record_by_a_union(w) : record_by_a_union(w); x = sum(p.a .* w)", A_RECORD, (),
        "`p.a` has the example of a vector, and `u > 0 ? right_record_by_a_union(w) : record_by_a_union(w)` can give records"),
    in_a_tuple = ("t = u > 0 ? (w, 1.0) : two_by_a_union(w); x = sum(first(t) .* w)", (; t=([1.0, 2.0], 1.0)), (),
        "`t[1]` has the example of a vector, and `u > 0 ? (w, 1.0) : two_by_a_union(w)` can give arrays"),
    two_names = ("r, q = two_by_a_union(w); x = sum(r .* w) + q", (; r=[1.0, 2.0], q=1.0), (), "`r` has the example of a vector, and "),
    a_vector_for_a_matrix = ("r = scaled_by_a_union(w); x = sum(r .* w)", A_ROW, (),
        "`r` has the example of a matrix, and `scaled_by_a_union(w)` gives a vector. "))
# The ways out that the refusals name, and functions without a type that give the shape of the example. JAX has Julia's value.
const UNTYPED_RIGHT = (
    a_vector = ("r = u > 0 ? w : scaled_by_a_union(w); x = sum(r .* w)", A_VECTOR, ()),
    beside_data = ("r = u > 0 ? w : scaled_by_a_union(w); x = sum(r .* w)", A_VECTOR, (:w,)),
    vec_in_the_arm = ("r = u > 0 ? w : vec(turned_by_a_union(w)); x = sum(r .* w)", A_VECTOR, ()),
    vec_alone = ("r = vec(turned_by_a_union(w)); x = sum(r .* w)", A_VECTOR, ()),
    two_right_records = ("p = u > 0 ? right_record_by_a_union(w) : right_record_by_a_union(2 .* w); x = sum(p.a .* w)", A_RECORD, ()),
    an_example_with_its_axes = ("r = turned_by_a_union(w); x = sum(r .* w)", A_ROW, ()),
    an_earlier_line = ("r = zero(A); r = turned_by_a_union(w); x = sum(r .* w)", (;), ()))
# A global without `const`: Julia reads it at each call, and the JAX module of a method has no input for it.
factor = 2.0
offset = 1.0
by_a_global(w) = factor .* w
by_two_globals(w) = factor .* w .+ offset
# The lines, the inputs declared data, and the start of the refusal by `jax_source`.
const GLOBALS = (
    one = ("r = by_a_global(w); x = sum(r .* w)", (), "the global `factor` is not `const`. "),
    in_an_arm = ("r = u > 0 ? w : by_a_global(w); x = sum(r .* w)", (), "the global `factor` is not `const`. "),
    on_data = ("r = by_a_global(w); x = u * sum(r .* w)", (:w,), "the global `factor` is not `const`. "),
    two = ("r = by_two_globals(w); x = sum(r .* w)", (), "the globals `factor` and `offset` are not `const`. "))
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
    # The author can bind `input_w` while the equation needs two ports for `w`.
    lines = :(x = let input_w = 2 .* w; sum(ifelse(sum(input_w) > 0, A, transpose(w))) end)
    @test_throws apart("ifelse(sum(input_w) > 0, A, transpose(w))") build(C.state(:refused, lines), inputs(1.0))
    # A name with a shape from an earlier line or from outside takes the value of the choice. The JAX module gave a vector for
    # each arm, and compiled Julia stopped at the transposed vector.
    @testset "beside a vector: $choice" for (choice, other) in (("u > 0 ? w' : v", "a transposed vector"), ("u > 0 ? v : w'", "a transposed vector"),
            ("ifelse(u > 0, w', v)", "a transposed vector"), ("ifelse(u > 0, v, w')", "a transposed vector"), ("u > 0 ? v : A", "a matrix"))
        told = "One arm of `$choice` is a vector and the other $other. A method has one shape for a value. Give both arms one shape"
        for lines in ("v = 2 .* w; w = $choice; x = sum(w)", "v = 2 .* w; x = sum($choice)", "v = zero(w); v = $choice; x = v[1]")
            @test_throws told build(C.state(:refused, Meta.parse("begin; $lines; end")), inputs(1.0))
        end
    end
    @testset "a transposed vector under a name, first: $first" for first in (true, false)
        @test_throws apart(first ? "ifelse(u > 0, t, A)" : "ifelse(u > 0, A, t)") build(C.state(:refused, C.named(first)), inputs(1.0))
    end
    @testset "a choice in a kernel, $order" for (order, (a, b)) in pairs(C.ORDERS)
        of(name) = Symbol(name, order)
        called(lines) = Core.eval(C, :(@kernel calls(x, u, w, A, B) = begin
            go!() = $lines
        end))
        @test_throws apart("u > 0 ? $a : $b") build(called(:(x = $(of(:picked_))(u, w, A))), inputs(1.0))
        @test_throws apart("ifelse(u > 0, $a, $b)") build(called(:(p = $(of(:picked_product_))(u, w, A); x = sum(p))), inputs(1.0);
            hints=(; p=[0.0]))
        @testset "$name" for (name, condition, row) in ((:picked_of_a_pair_, "u > 0", "pair[1]"), (:picked_of_two_, "u > 0", "t"),
                (:picked_by_an_entry_, "z[1] > 0", "transpose(w)"))
            arms = join((arm === :A ? "A" : row for arm in (a, b)), ", ")
            @test_throws apart("ifelse($condition, $arms)") build(called(:(p = $(of(name))(u, w, A); x = sum(p))), inputs(1.0);
                hints=(; p=[0.0]))
        end
        @test_throws apart("ifelse(u > 0, $a, $b)") build(getfield(C, of(:of_the_state_)), without_b(1.0))
        # The refusal shows the function, since the text has a name for it that is gone with the block.
        @test_throws "is a matrix and the other a transposed vector. " build(getfield(C, of(:of_a_block_)), without_b(1.0))
    end
    # The choices that the walk over a text finds, with the values that it has for the names.
    @testset "found: $x" for (x, found) in (
            (:(last(ifelse(u > 0, (u, A), (u, transpose(w))))), [:(ifelse(u > 0, (u, A), (u, transpose(w))))]),
            (:(u > 0 ? (; k=u, r=transpose(w)) : (; k=u, r=A)), [:(u > 0 ? (; k=u, r=transpose(w)) : (; k=u, r=A))]),
            (:(unread(A, ifelse(u > 0, A, w')) > 0 && u > 0), [:(ifelse(u > 0, A, w'))]),
            (:(unread(A) * sum(ifelse(u > 0, A, w'))), [:(ifelse(u > 0, A, w'))]),
            (:(ifelse(u > 0, A, w') * w == 5.0 ? 1.0 : 2.0), [:(ifelse(u > 0, A, w'))]),
            (:(ifelse(u > 0, A, 2 .* A) * w), []), (:(ifelse(u > 0, w', transpose(w)) * w), []), (:(u > 0 ? 1.0 : A), []),
            (:(u > 0 ? w' : w), [:(u > 0 ? w' : w)]), (:(sum(ifelse(u > 0, w, A))), [:(ifelse(u > 0, w, A))]),
            (:(u > 0 ? (w, u) : (w', u)), [:(u > 0 ? (w, u) : (w', u))]), (:(u > 0 ? w : vec(w')), []),
            (:(ifelse.(u > 0, A, w')), []),
            (:(ifelse(u > 0, A, transpose(identity(w)))), [:(ifelse(u > 0, A, transpose(identity(w))))]),
            # An `elseif` is a choice of its own.
            (:(if u > 1; A; elseif u > 0; w'; else; A; end), [:(u > 0 ? w' : A)]),
            # The names of a `let`: those that the choice does not read, one with a value, and ones that hide those outside.
            (:(let (m, n) = (u, u); ifelse(u > 0, A, w') end), [:(ifelse(u > 0, A, w'))]),
            (:((let t = ifelse(u > 0, A, w'); sum(t) > 0 end) ? 1.0 : 2.0), [:(ifelse(u > 0, A, w'))]),
            (:(let t = w'; ifelse(u > 0, A, t) end), [:(ifelse(u > 0, A, t))]),
            (:(let A = w'; ifelse(u > 0, A, transpose(w)) end), []),
            (:(let (A, n) = (w', u); ifelse(u > 0, A, w') end), []),
            # The names of a function and of a generator.
            (:(sum(v -> v * sum(ifelse(v > 0, A, w')), w)), [:(ifelse(v > 0, A, w'))]),
            (:(sum(v * sum(ifelse(v > 0, A, w')) for v in w)), [:(ifelse(v > 0, A, w'))]),
            (:(let f(A) = ifelse(u > 0, A, w'); f(2.0) end), []),
            # What is refused in one part, or has no value there, hides no other choice.
            (:(size(A, 2) == 1 ? sum(A * A) : sum(ifelse(u > 0, A, w'))), [:(ifelse(u > 0, A, w'))]),
            (:(u > 0 ? 1.0 : (u, u)[3]), []))
        arms = Any[]
        names = Dict{Symbol,Any}(:u => 1.0, :w => [1.0, 2.0], :A => [1.0 2.0], ReactiveKernelMethods._SECOND_PASS => true,
            ReactiveKernelMethods._ARMS_APART => arms)
        ReactiveKernelMethods._find_apart!(x, names, C)
        @test first.(arms) == found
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
    @testset "an arm or a line without a shape: $name" for (name, (text, hints, told)) in pairs(C.UNSIZED)
        lines = Meta.parse("begin; $text; end")
        @test all(u -> Base.invokelatest(C.in_julia(lines), inputs(u)...) isa Float64, (1.0, -1.0))
        @test_throws told build(C.state(:refused, lines), inputs(1.0); hints)
    end
    @testset "a comparison that sees the shape: $name" for (name, (text, told)) in pairs(C.COMPARED)
        lines = Meta.parse("begin; r = transpose(w); $text; end")
        @test Base.invokelatest(C.in_julia(lines), inputs(1.0)...) isa Float64
        @test_throws told build(C.state(:refused, lines), inputs(1.0))
    end
    @testset "a comparison that does not: $name" for (name, text) in pairs(C.COMPARED_ALIKE)
        lines = Meta.parse("begin; r = transpose(w); $text; end")
        value = Base.invokelatest(C.in_julia(lines), inputs(1.0)...)
        s = build(C.state(:built, lines), inputs(1.0))
        @test (only(values(run!(s))), only(values(transition!(prepare_julia(s))))) == (value, value)
    end
    @testset "built without a shape: $name, u = $u" for (name, (text, hints)) in pairs(C.BUILT_UNSIZED), u in (1.0, -1.0)
        lines = Meta.parse("begin; $text; end")
        value = Base.invokelatest(C.in_julia(lines), inputs(u)...)
        s = build(C.state(:built, lines), inputs(u); hints)
        @test (only(values(run!(s))), only(values(transition!(prepare_julia(s))))) == (value, value)
    end
    @testset "refused by jax_source: $name" for (name, (text, hints, data, told)) in pairs(C.UNTYPED)
        s = build(C.state(:built, Meta.parse("begin; $text; end")), inputs(-1.0); hints)
        @test_throws told jax_source(s; data)
    end
    @testset "a global without `const`: $name" for (name, (text, data, told)) in pairs(C.GLOBALS)
        lines = Meta.parse("begin; $text; end")
        s = build(C.state(:built, lines), inputs(-1.0); hints=C.A_VECTOR)
        value = Base.invokelatest(C.in_julia(lines), inputs(-1.0)...)
        @test (only(values(run!(s))), only(values(transition!(prepare_julia(s))))) == (value, value)
        @test_throws told jax_source(s; data)
    end
    # The kernel of both lines is one, and only the second name has another shape.
    s = build(C.state(:built, :(r = turned_by_a_union(w); q = turned_by_a_union(w); x = sum(r .* w) + sum(q .* w))), inputs(1.0);
        hints=(; r=[1.0 2.0], q=[1.0, 2.0]))
    @test_throws "`q` has the example of a vector" jax_source(s)
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to compare the texts without a type in JAX"
    else
        mktempdir() do dir
            for (name, (text, hints, data)) in pairs(C.UNTYPED_RIGHT), u in (1.0, -1.0)
                lines = Meta.parse("begin; $text; end")
                value = Base.invokelatest(C.in_julia(lines), inputs(u)...)
                s = build(C.state(:built, lines), inputs(u); hints)
                write(joinpath(dir, "$(name)_$(u > 0 ? "first" : "second").py"), jax_source(s; data))
                write(joinpath(dir, "$(name)_$(u > 0 ? "first" : "second").txt"), "$u $value")
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__, "arms_of_a_choice.py")) $dir`; stdout, stderr))
        end
    end
    # The build decides this choice, so only one arm is there.
    @testset "built: a choice by a name of `constants`, $flag" for flag in (true, false)
        s = build(C.decided, (; x=0.0, w=[1.0, 2.0], A=[1.0 2.0]); constants=(; flag))
        @test (only(values(run!(s))), only(values(transition!(prepare_julia(s))))) == (3.0, 3.0)
    end
end
