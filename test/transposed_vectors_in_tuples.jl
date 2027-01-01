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

# A tuple with one part. Up to 0.1.105 `r = (w,)` gave `r` the value `w`, so `r[1]` was the first entry of `w`.
const ONE_PART = (entries="r = (w,); x = sum(r[1] .* v)", an_entry="r = (w,); x = r[1][2]", its_length="r = (w,); x = 1.0 * length(r)",
    a_matrix="r = (A,); x = sum(r[1] * w)", computed="r = (2 .* w,); x = sum(r[1] .* v)", given_again="r = (w,); r = (v,); x = sum(r[1] .* w)",
    inside="r = ((w,),); x = sum(r[1][1] .* v)", a_number="r = (u,); x = r[1] + length(r)",
    copied="r = (w,); q = r; x = sum(q[1] .* v)", beside="r, q = (w,), v; x = sum(r[1] .* q)", behind="r, q = v, (w,); x = sum(q[1] .* r)",
    both="r, q = (w,), (v,); x = sum(r[1] .* q[1])", two_beside="r, q = (w, v), v; x = sum(r[1] .* r[2]) + sum(q)",
    inside_beside="r, q = ((w,), v), v; x = sum(r[1][1] .* q)", in_a_named_tuple="r = (; a=(w,), b=v); x = sum(r.a[1] .* r.b)",
    a_transposed_vector="r = (w',); x = sum(r[1] .* v)", in_an_arm="r = (w,); if u > 0; r = (v,); end; x = sum(r[1] .* w)",
    one_name_each="(r, q) = (w, v); x = sum(r .* q)")
@testset "one part: $name" for (name, text) in pairs(ONE_PART), u in (1.0, -1.0)
    value = in_julia(text, u)
    @test in_both(build(text, u)) == (value, value)
end
Main.JAXOfCases.test_jax((name => (build(text, 1.0), (in_julia(text, 1.0),)) for (name, text) in pairs(ONE_PART))...)
@testset "one part, a transposed vector: $name" for (name, text) in (later="r = (w,); r = (w',); x = sum(r[1] .* w)",
        inside="r = ((w,),); r = ((w',),); x = sum(r[1][1] .* w)") |> pairs
    s = build(text, 1.0)
    @test only(values(run!(s))) == in_julia(text, 1.0) == 9.0
    @test_throws (name === :later ? "`r[1]`" : "`r[1][1]`") * " has the example of a vector, and " jax_source(s)
end
@testset "one part, a number where Julia has one" begin
    @test_throws "`r` is given a transposed vector. " build("r = (w',); x = r[1] * w", 1.0)
end
# In the equations of a state, and as what a method returns.
module OnePart
using ReactiveKernelMethods: @kernel
@kernel held(x, u, w, v) = begin
    r = (2 .* w,)
    returned(p) = begin
        return (p,)
    end
    short(p) = (p,)
    last_line(p) = begin
        y = 2 .* p
        (y,)
    end
    in_arms(p) = begin
        if u > 0
            return (p,)
        end
        return (2 .* p,)
    end
    update!(p) = begin
        v .= p
        return (v,)
    end
    a_record(p) = begin
        return (a=p, b=v)
    end
    two_results(p) = begin
        return p, v
    end
    equation!() = begin
        x = sum(r[1]) + 10 * length(r)
    end
    returned!() = begin
        q = returned(w)
        x = sum(q[1]) + 10 * length(q)
    end
    at_once!() = begin
        x = returned(w)[1][2]
    end
    short!() = begin
        q = short(w)
        x = sum(q[1]) + 10 * length(q)
    end
    last_line!() = begin
        q = last_line(w)
        x = sum(q[1]) + 10 * length(q)
    end
    in_arms!() = begin
        q = in_arms(w)
        x = sum(q[1]) + 10 * length(q)
    end
    of_an_update!() = begin
        q = update!(w)
        x = sum(q[1]) + 10 * length(q)
    end
    a_record!() = begin
        q = a_record(w)
        x = sum(q.a) + 10 * sum(q.b)
    end
    two_results!() = begin
        a, b = two_results(w)
        x = sum(a) + 10 * sum(b)
    end
end
end
const RETURNED = (equation! = 16.0, returned! = 13.0, at_once! = 2.0, short! = 13.0, last_line! = 16.0, in_arms! = 13.0, of_an_update! = 13.0,
    a_record! = 73.0, two_results! = 73.0)
of_held(name) = compile_state_transition(OnePart.held, name, (; x=0.0, u=1.0, w=[1.0, 2.0], v=[3.0, 4.0]); outputs=(:x,))
@testset "one part, in a state's equation or returned: $name" for (name, value) in pairs(RETURNED)
    @test in_both(of_held(name)) == (value, value)
end
Main.JAXOfCases.test_jax((Symbol(chop(string(name))) => (of_held(name), (value,)) for (name, value) in pairs(RETURNED))...)

# The same in an update that is written outside the state, which the build reads once with the types of its inputs alone.
module Outside
using ReactiveKernelMethods: @kernel
@kernel place(x, w) = begin
    total = sum(w)
end
mutable struct Place
    x::Float64
    w::Vector{Float64}
end
update(lines) = Core.eval(@__MODULE__, :(@kernel outside!(t, v) = begin
    w = t.w
    $lines
end))
in_julia(lines) = Core.eval(@__MODULE__, :((t, v) -> (w = t.w; $lines; t.x)))
end
const OUTSIDE = (one_part="r = (w,); t.x = sum(r[1]) + 10 * length(r)", beside="r, q = (w,), v; t.x = sum(r[1] .* q)",
    behind="r, q = v, (w,); t.x = sum(q[1] .* r)", computed="r = (2 .* w,); t.x = sum(r[1])", of_the_state="r = (t.w,); t.x = sum(r[1])",
    inside="r = ((w,), v); t.x = sum(r[1][1] .* r[2])", copied="r = (w,); q = r; t.x = sum(q[1])", given_again="r = (w,); r = (v,); t.x = sum(r[1])",
    two_parts="r = (w, v); t.x = sum(r[1] .* r[2])", taken_apart="r = (w, v); a, b = r; t.x = sum(a .* b)",
    swapped="a, b = w, v; a, b = b, a; t.x = a[1] + 10 * b[1]")
outside(text) = Base.invokelatest(compile_state_transition, Outside.place, Base.invokelatest(Outside.update, lines(text)),
    (; x=0.0, w=[1.0, 2.0], v=[3.0, 4.0]); outputs=(:x,))
outside_in_julia(text) = Base.invokelatest(Outside.in_julia(lines(text)), Outside.Place(0.0, [1.0, 2.0]), [3.0, 4.0])
@testset "outside a state: $name" for (name, text) in pairs(OUTSIDE)
    value = outside_in_julia(text)
    @test in_both(outside(text)) == (value, value)
end
Main.JAXOfCases.test_jax((name => (outside(text), (outside_in_julia(text),)) for (name, text) in pairs(OUTSIDE))...)

Main.JAXOfCases.test_jax((Symbol(start, :_, name, u > 0 ? :_first : :_second) =>
    (build("$first_line; $text", u), (in_julia("$first_line; $text", u),))
    for (start, first_line) in pairs(STARTS) for (name, text) in pairs(READ) for u in (1.0, -1.0))...)

end
