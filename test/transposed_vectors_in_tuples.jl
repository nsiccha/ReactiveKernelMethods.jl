# A transposed vector as a part of a tuple, as in `r, rest = (w', v), v`. Julia reads it as a matrix of one row, and its product
# with a vector is a number. Each method has Julia's value in the interpreter, in compiled Julia and in JAX, or is refused
# when it is built, and never reads the part as a plain vector.
module TestTransposedVectorsInTuples

using Test, ReactiveKernelMethods, ReactiveKernelsJAX
isdefined(Main, :JAXOfCases) || Base.include(Main, joinpath(@__DIR__, "jax_of_cases.jl"))

module Texts
using ReactiveKernelMethods: @kernel
state(lines) = Core.eval(@__MODULE__, :(@kernel in_a_tuple(x, u, w, v, A) = begin
    go!() = begin
        $lines
    end
end))
in_julia(lines) = Core.eval(@__MODULE__, :((x, u, w, v, A) -> ($lines; x)))
end

lines(text) = Meta.parse("begin; $text; end")
inputs(u) = (; x=0.0, u, w=[1.0, 2.0], v=[3.0, 4.0], A=[1.0 2.0])
build(text, u) = Base.invokelatest(compile_state_transition, Base.invokelatest(Texts.state, lines(text)), :go!, inputs(u); outputs=(:x,))
in_julia(text, u) = Base.invokelatest(Texts.in_julia(lines(text)), inputs(u)...)
in_both(s) = (only(values(run!(s))), only(values(transition!(prepare_julia(s)))))

const STARTS = (a_transposed_vector="r, rest = (w', v), v", a_choice="r, rest = (u > 0 ? transpose(w) : transpose(2 .* w), v), v")
# With `w` in place of `w'` each of the first three has another value.
const READ = (entries="x = sum(r[1] .* w)", a_size="x = 1.0 * size(r[1], 1)", turned_back="x = sum(transpose(r[1]) .* w)",
    a_product="x = sum(r[1] * w)", under_a_name="a, b = r; x = sum(a .* w)")
# Each of these sees that the product is a number in Julia, where a matrix of one row gives a vector.
const SEEN = (a_number="x = r[1] * w", compared="x = r[1] * w == 5.0 ? 1.0 : 2.0", a_chain="x = u < 3.0 < r[1] * w ? 1.0 : 2.0",
    among_numbers="x = r[1] * w in (5.0, 6.0) ? 1.0 : 2.0")

@testset "$start, $name" for (start, first_line) in pairs(STARTS), (name, text) in pairs(READ)
    for u in (1.0, -1.0)
        value = in_julia("$first_line; $text", u)
        @test in_both(build("$first_line; $text", u)) == (value, value)
    end
end
@testset "$start, refused: $name" for (start, first_line) in pairs(STARTS), (name, text) in pairs(SEEN)
    @test in_julia("$first_line; $text", 1.0) isa Float64
    @test_throws "`r` is given a transposed vector. " build("$first_line; $text", 1.0)
end
# The name holds a tuple with a vector, and a later line gives it one with a transposed vector. Compiled Julia stops there when it
# runs. Up to 0.1.105 the JAX module read a plain vector, and `x = sum(r[1] .* w)` was 5.0, where Julia has 9.0.
const LATER = (
    a_tuple=("r = (w, v); r = (w', v); x = sum(r[1] .* w)", "`r[1]`"),
    its_second_part=("r = (v, w); r = (v, w'); x = sum(r[2] .* w)", "`r[2]`"),
    a_tuple_inside=("r = ((w, v), v); r = ((w', v), v); x = sum(r[1][1] .* w)", "`r[1][1]`"),
    a_named_tuple=("r = (; a=w, b=v); r = (; a=w', b=v); x = sum(r.a .* w)", "`r_a`"),
    a_tuple_in_a_named_one=("r = (; a=(w, v), b=v); r = (; a=(w', v), b=v); x = sum(r.a[1] .* w)", "`r_a[1]`"),
    in_an_arm=("r = (w, v); if u > 0; r = (w', v); end; x = sum(r[1] .* w)", "`r[1]`"))
@testset "a vector first and a transposed vector later: $name" for (name, (text, told)) in pairs(LATER)
    s = build(text, 1.0)
    @test only(values(run!(s))) == in_julia(text, 1.0) == 9.0
    @test_throws "Julia transition result axes" transition!(prepare_julia(s))
    @test_throws "$told has the example of a vector, and " jax_source(s)
    @test_throws " gives a matrix or a transposed vector. JAX keeps a transposed vector like a vector" jax_source(s)
end

Main.JAXOfCases.test_jax((Symbol(start, :_, name, u > 0 ? :_first : :_second) =>
    (build("$first_line; $text", u), (in_julia("$first_line; $text", u),))
    for (start, first_line) in pairs(STARTS) for (name, text) in pairs(READ) for u in (1.0, -1.0))...)

end
