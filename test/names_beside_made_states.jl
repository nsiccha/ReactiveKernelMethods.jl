# A state that an update makes, `c = counter(0, 0.0)`, and the entries of a list of states, `parts = map(member, ys, ws)`, keep
# their values under names such as `c_n` and `parts_1_y`. A text, an input or a call can have the same name for a value of its
# own. The two are apart, as in Julia, or the build refuses the text. Each case states Julia's value.
module TestNamesBesideMadeStates

using Test, ReactiveKernelMethods
isdefined(Main, :JAXOfCases) || Base.include(Main, joinpath(@__DIR__, "jax_of_cases.jl"))

const STATES = """
    @kernel counter(n, total) = begin
        mean = total / max(n, 1)
        add!(; x) = begin
            n += 1
            total += x
        end
    end
    @kernel member(y, w) = begin
        scale = 2 * w
        pull!(; by) = (y = y .+ by * scale)
    end
    """
function built(text, inputs)
    m = Module(:Names)
    Core.eval(m, :(using ReactiveKernelMethods: @kernel))
    Core.eval(m, Meta.parseall(STATES * text))
    Base.invokelatest(() -> compile_state_transition(getglobal(m, :it), :go!, inputs; outputs=(:out,)))
end

# `c` has n = 1 and total = 3 after `add!(c; x)`.
of_update(body; fields="", head="") = "@kernel it(out$fields) = begin\n$head\n go!(; x) = begin\n$body\n end\n end"
const MADE = "c = counter(0, 0.0)\n add!(c; x)\n"
# `parts[1].y` is 1 + 3 * 2 = 7 and `parts[2].y` is 2 + 3 * 10 = 32 after an update of each.
of_list(body; fields="", head="") = of_update(body; fields=", ys, ws$fields", head="parts = map(member, ys, ws)\n$head")
const PARTS = (; out=0.0, ys=(1.0, 2.0), ws=(1.0, 5.0), x=3.0)
const PULLED = "pull!(parts[1]; by=x)\n"
const CASES = (
    "a name below the line" => (of_update(MADE * "c_n = 7.0\n out = 10 * c.n + c_n"), (; out=0.0, x=3.0), 17.0),
    "a name above the line" => (of_update("c_n = 7.0\n" * MADE * "out = 10 * c.n + c_n"), (; out=0.0, x=3.0), 17.0),
    "a name between" => (of_update("c = counter(0, 0.0)\n c_total = 7.0\n add!(c; x)\n out = 10 * c.total + c_total"),
        (; out=0.0, x=3.0), 37.0),
    "an input of the call" => (replace(of_update(MADE * "c_n = c_n + 1\n out = 10 * c.n + c_n"), "; x)" => "; x, c_n)"; count=1),
        (; out=0.0, x=3.0, c_n=7.0), 18.0),
    "the input that the line reads" => (replace(of_update("c = counter(c_n, 0.0)\n add!(c; x)\n out = 10 * c.n + c_n"),
        "; x)" => "; x, c_n)"; count=1), (; out=0.0, x=3.0, c_n=7.0), 87.0),
    "a field that is written" => (of_update(MADE * "c_n += 1\n out = 10 * c.n + c_n"; fields=", c_n"),
        (; out=0.0, c_n=7.0, x=3.0), 18.0),
    "a field that is read" => (of_update(MADE * "out = 10 * c.n + c_n"; fields=", c_n"), (; out=0.0, c_n=7.0, x=3.0), 17.0),
    "an equation" => (of_update(MADE * "out = 10 * c.n + c_n"; fields=", w", head="c_n = 7 * w"), (; out=0.0, w=1.0, x=3.0), 17.0),
    "a name in a loop" => (of_update("c_n = 7.0\n for i in 1:2\n" * MADE * "c_n += c.n\n end\n out = c_n"), (; out=0.0, x=3.0), 9.0),
    "an entry, a name below the call" => (of_list(PULLED * "parts_1_y = 100.0\n out = parts[1].y + parts_1_y"), PARTS, 107.0),
    "an entry, a name above the call" => (of_list("parts_1_y = 100.0\n" * PULLED * "out = parts[1].y + parts_1_y"), PARTS, 107.0),
    "an entry, an input of the call" => (replace(of_list(PULLED * "out = parts[1].y + parts_1_y"), "; x)" => "; x, parts_1_y)"; count=1),
        (; PARTS..., parts_1_y=100.0), 107.0),
    "an entry, a field" => (of_list(PULLED * "out = parts[1].y + parts_1_y"; fields=", parts_1_y"), (; PARTS..., parts_1_y=100.0), 107.0),
    "an entry, an equation" => (of_list(PULLED * "out = parts[1].y + parts_1_y"; head="parts_1_y = 100 * ws[1]"), PARTS, 107.0),
    "an entry, a loop over the list" => (of_list("parts_2_y = 100.0\n for (part,) in zip(parts)\n pull!(part; by=x)\n end\n" *
        "out = parts[2].y + parts_2_y"), PARTS, 132.0))

@testset "$name" for (name, (text, inputs, expected)) in CASES
    s = built(text, inputs)
    @test Base.invokelatest(() -> run!(s).out) == expected
    @test Base.invokelatest(() -> transition!(prepare_julia(s)).out) == expected
end
@testset "JAX" begin
    Main.JAXOfCases.test_jax((replace(name, r"[ ,]+" => "_") => (built(text, inputs), (expected,))
        for (name, (text, inputs, expected)) in CASES)...)
end

# Here the build needs the name for a value that it computes, and says which one.
@testset "refused: $words" for (text, inputs, words) in (
        (of_update(MADE * "c_mean = 7.0\n out = c.mean + c_mean"), (; out=0.0, x=3.0),
            "`c_mean` is also the build's name for `c.mean`"),
        (of_list("parts_1_scale = 7.0\n" * PULLED * "out = parts[1].y + parts_1_scale"), PARTS,
            "`parts_1_scale` is also the build's name for `parts[1].scale`, so the method could not tell the two apart. " *
            "Write `parts[1].scale = ...`"),
        (of_list("parts_1 = 7.0\n" * PULLED * "out = parts[1].y + parts_1"), PARTS, "`parts_1` is the name of entry 1"))
    said = try
        built(text, inputs)
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin(words, said)
end

end
