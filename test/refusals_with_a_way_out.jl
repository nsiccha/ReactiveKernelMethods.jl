# Lines that earlier versions refused although they are right, and refusals that did not name their cause. Each text that builds
# has the value of the same lines in plain Julia. Each refusal names the field, the input or the line, and the way out that its
# words propose builds.
module TestRefusalsWithAWayOut

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
isdefined(Main, :JAXOfCases) || Base.include(Main, joinpath(@__DIR__, "jax_of_cases.jl"))

module Texts
using ReactiveKernelMethods: @kernel
scaled(x, y) = 2 * x + y
end
given(T=Float64) = (; x=T(0), v=T[1, 2, 3], w=T[4, 5, 6], p=[3, 1], out=zeros(T, 5))
# The method `go!` with the lines `text`, in a state with the equations `equations`.
function build(text; equations="", inputs=given(), names=keys(inputs), outputs=(:x,), more...)
    state = Core.eval(Texts, Meta.parse("@kernel s($(join(names, ", "))) = begin\n$equations\ngo!() = begin\n$text\nend\nend"))
    Base.invokelatest(compile_state_transition, state, :go!, inputs; outputs, more...)
end
function in_julia(text; equations="", inputs=given())
    sets = join(("$k = deepcopy(inputs.$k)" for k in keys(inputs)), "\n")
    Base.invokelatest(Core.eval(Texts, Meta.parse("inputs -> begin\n$sets\n$equations\n$text\nx\nend")), inputs)
end
in_each(s) = Base.invokelatest() do
    (only(values(run!(s))), only(values(transition!(prepare_julia(s)))),
        only(run_resolved(s.program, (s.inputs[n] for n in s.program.inputs)...)))
end
said(f) = try f(); "" catch e
    while e isa LoadError; e = e.error; end
    sprint(showerror, e)
end

# ---- Texts that build ----

const BUILT = (
    # A comprehension over `a:b`, where both ends are sizes.
    over_a_size="D = length(v); made = [2 * v[k] for k in 1:D]; x = sum(made .* w)",
    over_a_length="made = [v[k] * w[k] for k in 1:length(v)]; x = sum(made) + length(made)",
    with_a_function="D = length(v); made = [scaled(v[k], w[k]) for k in 1:D]; x = sum(made .* w)",
    from_the_second="D = length(v); made = [v[k] - v[k - 1] for k in 2:D]; x = sum(made) + 10 * length(made)",
    of_two_numbers="made = [v[k] for k in 2:3]; x = made[1] + 10 * made[2]",
    up_to_one_less="made = [v[k + 1] for k in 1:length(v)-1]; x = made[1] + 10 * made[2]",
    no_entry="D = length(v); made = [1.0 * k for k in 5:D]; x = sum(made) + length(made)",
    two_ranges="n, m = length(v), length(p); made = [v[i] * p[j] for i in 1:n, j in 1:m]; x = made[3, 1] + 10 * made[2, 2]",
    a_range_and_an_array="n = length(v); made = [v[i] * q for i in 1:n, q in p]; x = made[3, 1] + 10 * made[2, 2]",
    # `zip` over tuples of tuples, and of named tuples.
    zip_of_pairs="ps = ((v, w), (w, v)); for (a,) in zip(ps); x += sum(a[1]) * a[2][1]; end",
    zip_of_computed="ps = ((2 .* v, w), (w, v .+ 1)); for (a,) in zip(ps); x += sum(a[1]) * a[2][1]; end",
    zip_of_records="ps = ((; q=2 .* v, r=2.0), (; q=w, r=3.0)); for (a,) in zip(ps); x += a.r * sum(a.q); end",
    zip_of_sizes="ps = ((v, 1.0), (p, 2.0)); for (a,) in zip(ps); x += sum(a[1]) * a[2]; end",
    zip_of_slices="ps = ((2 .* v, v[1:2]), (w, v)); for (a,) in zip(ps); x += sum(a[1]) * length(a[2]); end",
    zip_of_rows="ps = ((w', v), (v', w)); for (a,) in zip(ps); x += sum(a[1] * a[2]); end",
    zip_of_matrices="ps = ((v * w', v), (w * v', w)); for (a,) in zip(ps); x += sum(a[1] * a[2]); end",
    zip_of_two="ps = ((v, w), (w, v)); qs = (w, v); for (a, y) in zip(ps, qs); x += sum(a[1] .* y); end",
    # `first` and `last` in an entry that is written.
    first_of_a_tuple="vs = (v, w); out[2] = sum(first(vs)); x = out[2]",
    last_of_a_tuple="vs = (v, w); out[2] = sum(last(vs)); x = out[2]",
    ends_of_an_array="out[2] = first(v) + 10 * last(v); x = out[2]",
    a_sum_of_first="out[2] = sum(first(v)); x = out[2]")
@testset "builds: $name, $T" for (name, text) in pairs(BUILT), T in (Float64, Float32)
    # These have numbers of two types for Float32, as Julia too.
    T === Float32 && occursin(r"\d\.\d", text) && continue
    inputs = given(T)
    expected = in_julia(text; inputs)
    @test in_each(build(text; inputs)) === (expected, expected, expected)
end

# A line with several names among the equations of a state.
const EQUATIONS = (
    one_part=("r, q = (w,), v", "x = sum(r[1] .* q)"), behind=("r, q = v, (w,)", "x = sum(q[1] .* r)"),
    two_parts=("r, q = (w, v), v", "x = sum(r[1] .* r[2]) + sum(q)"), names=("r, q = w, v", "x = sum(r .* q)"),
    computed=("r, q = 2 .* w, v .+ 1", "x = sum(r .* q)"), one_computed=("r, q = 2 .* w, v", "x = sum(r .* q)"),
    three=("r, q, n = ((w,), v), 2.0, length(v)", "x = sum(r[1][1]) * q + n"), a_record=("r, q = (; z=w), v", "x = sum(r.z .* q)"))
@testset "an equation with several names: $name" for (name, (equations, text)) in pairs(EQUATIONS)
    expected = in_julia(text; equations)
    @test in_each(build(text; equations)) === (expected, expected, expected)
end
@testset "an equation follows a write" begin
    # The names stand for the values of the state after the write, as with one line for each name.
    together, apart = (build("w = 2 .* w; x = sum(r[1] .* q)"; equations) for equations in ("r, q = (w,), v", "r = (w,); q = v"))
    @test in_each(together) === in_each(apart) === (64.0, 64.0, 64.0)
end

@testset "another size at the next build: $name" for name in (:over_a_size, :from_the_second, :no_entry, :two_ranges)
    inputs = (; given()..., v=[1.0, 2.0, 3.0, 4.0, 5.0, 7.0], w=[6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    expected = in_julia(BUILT[name]; inputs)
    @test in_each(build(BUILT[name]; inputs)) === (expected, expected, expected)
end

# One text for each thing that JAX prints in its own way. All of `BUILT` passed there on 2 January 2027.
@testset "JAX" begin
    Main.JAXOfCases.test_jax((string(name) => (build(BUILT[name]), (in_julia(BUILT[name]),)) for name in
        (:over_a_size, :from_the_second, :no_entry, :two_ranges, :zip_of_computed, :zip_of_records, :zip_of_slices,
            :zip_of_matrices, :last_of_a_tuple, :ends_of_an_array))...)
end

# ---- Refusals ----

fixed_table(path, value) = foldr((k, v) -> NamedTuple{(k,)}((v,)), path; init=value)
@testset "a write to a fixed field names it: $line" for (path, line) in (
        ((:fast,), "t.fast = false"), ((:inner, :fast), "t.inner.fast = false"), ((:low, :inner, :fast), "t.low.inner.fast = false"))
    inputs = (; x=1.0, t=fixed_table(path, true))
    words = said(() -> build("$line; x += 1.0"; inputs, constants=(; t=inputs.t)))
    @test occursin("`t.$(join(path, "."))` is true, fixed when the method is built, and takes a value of the run here", words)
end

@testset "a `Symbol` in an input of compiled Julia" begin
    text = "r.z = r.z + 1; x = r.how === :fast ? r.z : 0.0"
    s = build(text; inputs=(; x=0.0, r=(; z=1.0, how=:fast)), constants=(; r=(; how=:fast)))
    @test run!(s).x == 2.0
    words = said(() -> Base.invokelatest(prepare_julia, s))
    @test occursin("the input `r.how` is the `Symbol` :fast, and compiled Julia takes none as an input", words)
    @test occursin("as in `constants=(; r=(; how=:fast))`, and leave it out of the inputs", words)
    @test in_each(build(text; inputs=(; x=0.0, r=(; z=1.0)), constants=(; r=(; how=:fast)))) === (2.0, 2.0, 2.0)
    # Two levels down, and in a tuple, where `constants` is not written out.
    deep = build("x = r.a.z"; inputs=(; x=0.0, r=(; a=(; z=1.0, how=:fast))), constants=(; r=(; a=(; how=:fast))))
    @test occursin("`constants=(; r=(; a=(; how=:fast)))`", said(() -> Base.invokelatest(prepare_julia, deep)))
end

@testset "a range of entries on the left: $line" for (line, loop) in (
        ("out[4:5] .+= v[1:2]", "for k in 4:5; out[k] += v[k - 3]; end"), ("out[4:5] = v[1:2]", "for k in 4:5; out[k] = v[k - 3]; end"),
        ("out[2:3] .*= w[1:2]", "for k in 2:3; out[k] *= w[k - 1]; end"))
    range = match(r"\d:\d", line).match
    words = said(() -> build("$line; x = sum(out)"))
    @test occursin("`out[$range] = ...` writes a range of entries at once", words)
    @test occursin("as in `for k in $range; out[k] = ...; end`", words)
    expected = in_julia("$line; x = sum(out)")
    @test in_each(build("$loop; x = sum(out)")) === (expected, expected, expected)
end
@testset "a range of rows on the left" begin
    inputs = (; x=0.0, M=zeros(3, 2), w=[4.0, 5.0])
    @test occursin("as in `for k in 1:2; M[k, :] = ...; end`", said(() -> build("M[1:2, :] .= 3.0; x = sum(M)"; inputs)))
    @test in_each(build("for k in 1:2; M[k, :] = w; end; x = sum(M)"; inputs)) === (18.0, 18.0, 18.0)
end

@testset "a tuple written out in `zip`" begin
    words = said(() -> build("for (a, y) in zip((v, w), (w, v)); x += sum(a .* y); end"))
    @test occursin("`zip` takes names, so give `(v, w)` one before the loop, as in `xs = (v, w)`", words)
    @test occursin("so give `(w, v)` one", said(() -> build("vs = (v, w); for (a, y) in zip(vs, (w, v)); x += sum(a .* y); end")))
    @test in_each(build("vs = (v, w); ws = (w, v); for (a, y) in zip(vs, ws); x += sum(a .* y); end")) === (64.0, 64.0, 64.0)
end

@testset "a range under a name" begin
    words = said(() -> build("r = 1:2; x = sum(v[r])"))
    @test occursin("A name holds a number, an array, a tuple or a named tuple, and no range. Write the range where it is used", words)
    @test !occursin("zero(x)", words)
    @test in_each(build("x = sum(v[1:2])")) === (3.0, 3.0, 3.0)
end

@testset "an array of another size" begin
    words = said(() -> in_each(build("v = vcat(v, w); x = sum(v)")))
    @test occursin("a line gives an array of size (6,) to a name that holds one of size (3,)", words)
    @test in_each(build("both = vcat(v, w); x = sum(both)")) === (21.0, 21.0, 21.0)
end

@testset "two results under one name" begin
    equations = "pair!() = begin\nreturn v, w\nend"
    words = said(() -> build("q = pair!(); x = sum(q[2])"; equations))
    @test occursin("pair! returns 2 values, but the call assigns 1. Write one name on the left for each value, as in " *
        "`x1, x2 = pair!(...)`", words)
    @test in_each(build("x1, x2 = pair!(); x = sum(x2)"; equations)) === (15.0, 15.0, 15.0)
end

@testset "an equation that the build cannot take apart: $equations" for equations in ("r, q = (w,), r", "(r, u), q = (w, v), v")
    @test occursin("Give each name a line of its own", said(() -> build("x = sum(q[1])"; equations)))
end

# The run gives `n`, so the build cannot know how long this is.
@testset "a comprehension over a number of the run" begin
    @test_throws r"knows no shape for the result of `made = \[" build("made = [1.0 * k for k in 1:n]; x = sum(made)";
        inputs=(; x=0.0, n=2))
end

end
