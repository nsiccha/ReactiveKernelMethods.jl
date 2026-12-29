# In Julia the variable of a loop is a name of its own, also where a value outside has the same name. Each text below runs
# in plain Julia, by the interpreter and as compiled Julia, and its values were written down by hand.
module TestLoopVariables

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

scaled(; k=0) = 10.0 * k
const MANY = 5
const INPUTS = (; k=5, n=7.0, x=1.0, y=0.0, w=[1.0, 2.0, 4.0], r=(; k=0.5, b=2.0))
const STATES = Ref(0)
line(body) = replace(body, '\n' => "; ")
# A state with these inputs, the lines `more` and the update `go!`, whose lines are `body`.
function state_of(more, body)
    name = "loops_$(STATES[] += 1)"
    Core.eval(@__MODULE__, Meta.parse("@kernel $name($(join(keys(INPUTS), ", "))) = begin\n$more\ngo!() = begin\n$body\nend\nend"))
end
build(more, body, outputs) =
    Base.invokelatest(compile_state_transition, Base.invokelatest(state_of, more, body), :go!, INPUTS; outputs)
function in_julia(more, body, outputs)
    given = (Expr(:(=), n, deepcopy(v)) for (n, v) in pairs(INPUTS))
    lines = Meta.parse("begin\n$more\ngo!() = begin\n$body\nend\ngo!()\n($(join(outputs, ", ")),)\nend")
    Core.eval(@__MODULE__, Expr(:let, Expr(:block, given...), lines))
end
# Whether `expected`, values under their names, is what each of the three gives.
function test_values(body, expected; more="", julia=true)
    outputs = keys(expected)
    julia && @test in_julia(more, body, outputs) == values(expected)
    s = build(more, body, outputs)
    @test Tuple(values(run!(s))) == values(expected)
    @test Tuple(values(transition!(prepare_julia(s)))) == values(expected)
end

# The words with which the state is refused.
function refusal(more, body, outputs=(:x,))
    try
        build(more, body, outputs)
        ""
    catch err
        sprint(showerror, err)
    end
end

@testset "a loop leaves the state's value of its variable's name: $(line(body))" for (body, expected) in (
        "for k in 1:3\nx += w[k]\nend" => (; k=5, x=8.0),
        "for n in w\nx += n\nend" => (; n=7.0, x=8.0),
        "for (k, n) in enumerate(w)\nx += k * n\nend" => (; k=5, n=7.0, x=18.0),
        "for k in 1:2, j in 1:2\nx += k + j\nend" => (; k=5, x=13.0),
        "for k in 1:3\nif k > 1\nbreak\nend\nx += w[k]\nend" => (; k=5, x=2.0),
        "for k in 1:3\nk = 2 * k\nx += k\nend" => (; k=5, x=13.0),
        "for k in 1:2\nk += 1\nx += k\nend" => (; k=5, x=6.0),
        "for k in 1:2\nw[k] = 3 * k\nend" => (; k=5, w=[3.0, 6.0, 4.0]),
        # A loop without a round.
        "for k in 1:0\nx += k\nend" => (; k=5, x=1.0),
        # What stands after the loop reads the value outside.
        "for k in 1:2\nx += k\nend\nx += k" => (; k=5, x=9.0),
        "for k in 1:2\nx += k\nend\nfor k in 1:k\ny += 1\nend" => (; k=5, x=4.0, y=5.0),
        # A name that the update gave a value before the loop.
        "m = 2.0\nfor m in w\nx += m\nend\ny = m" => (; x=8.0, y=2.0))
    test_values(body, expected)
end

@testset "a range reads the names outside: $(line(body))" for (body, expected) in (
        "for k in 1:k-2\nx += k\nend" => (; k=5, x=7.0),
        # In a later range the variables before it are bound.
        "for k in 1:2, j in 1:k\nx += j\nend" => (; k=5, x=5.0),
        "for k in 1:2\nfor k in 3:4\nx += k\nend\nx += k\nend" => (; k=5, x=18.0),
        "for k in 1:2\nfor j in k:2\nx += j\nend\nend" => (; k=5, x=6.0))
    test_values(body, expected)
end

@testset "a name that is bound further in, and a label, stay as they are: $(line(body))" for (body, expected) in (
        "for k in 1:2\nx += sum(k * e for e in w)\nend" => (; k=5, x=22.0),
        "for k in 1:2\nx += sum(k for k in w)\nend" => (; k=5, x=15.0),
        "for k in 1:2\nx += let k = 5.0\nk\nend\nend" => (; k=5, x=11.0),
        "for k in 1:2\ny += sum(map(k -> 2 * k, w))\nx += k\nend" => (; k=5, x=4.0, y=28.0),
        "for k in 1:2\nx += scaled(; k)\nend" => (; k=5, x=31.0),
        "for k in 1:2\nx += scaled(; k=1)\nend" => (; k=5, x=21.0),
        "for k in 1:2\nx += r.k * k\nend" => (; k=5, x=2.5),
        "for k in 1:2\nq = (; k, b=1.0)\nx += q.k\nend" => (; k=5, x=4.0),
        "for k in 1:2\nx += getfield(r, :k)\nend" => (; k=5, x=2.0),
        "for k in 1:2\nlocal a = k\nx += a\nend\ny = 1.0 * k" => (; k=5, x=4.0, y=5.0))
    test_values(body, expected)
end

@testset "an equation reads the state's value, in the loop and after it" begin
    # Plain Julia has no equations: `twice` is 10 throughout.
    for body in ("for k in 1:3\nx += twice\nend", "for k in 1:3\nx += twice\nend\ny = twice")
        test_values(body, (; k=5, x=31.0, y=(occursin("y =", body) ? 10.0 : 0.0)); more="twice = 2.0 * k", julia=false)
    end
end

@testset "the argument of an update and of a method, and a name that another update assigns" begin
    adds = "add!(k) = begin\nfor k in 1:3\nx += w[k]\nend\ny = 1.0 * k\nend"
    test_values("add!(6)", (; k=5, x=8.0, y=6.0); more=adds)
    # The state's own value under the name of the argument.
    test_values("add!(k)", (; k=5, x=8.0, y=5.0); more=adds)
    test_values("x = summed()", (; k=5, x=7.0); more="summed() = begin\ns = 0.0\nfor k in 1:3\ns += w[k]\nend\nreturn s\nend")
    # Plain Julia would need `global` here. As fields of one state, both updates mean the same `seen`. It holds a `Float64`,
    # and the loop counts in integers: as one name the two were refused for their types.
    test_values("mark!()\nfor seen in 1:3\nx += seen\nend\ny = seen", (; x=7.0, y=9.0);
        more="mark!() = begin\nseen = 9.0\nend", julia=false)
end

@testset "an update and a method that the loop calls read the state's value" begin
    test_values("for k in 1:3\nbump!()\nend", (; k=5, x=16.0); more="bump!() = begin\nx += k\nend")
    test_values("for k in 1:3\nx += k * tripled()\nend", (; k=5, x=91.0); more="tripled() = 3 * k")
end

@testset "an update that the loop calls counts with the same name" begin
    # The state has no `i`. Each loop has one of its own.
    adds(range, line="y += i") = "add!() = begin\nfor i in $range\n$line\nend\nend"
    test_values("for i in w\nadd!()\nx += i\nend", (; x=8.0, y=21.0); more=adds("w"))
    test_values("for i in 1:3\nadd!()\nx += i\nend", (; x=7.0, y=9.0); more=adds("1:4", "i > 2 && break\ny += i"))
    # Integers in one loop and numbers of an array in the other.
    test_values("for i in 1:3\nadd!()\nx += i\nend", (; x=7.0, y=21.0); more=adds("w"))
    test_values("for i in w\nadd!()\nx += i\nend", (; x=8.0, y=9.0); more=adds("1:2"))
end

@testset "each loop of an update has a variable of its own: $(line(body))" for (body, expected) in (
        "for i in 1:3\nx += i\nend\nfor i in 1:2\ny += i\nend" => (; x=7.0, y=3.0),
        # Integers in one loop and numbers of an array in the other.
        "for i in 1:3\nx += i\nend\nfor i in w\ny += i\nend" => (; x=7.0, y=7.0),
        "for i in w\nx += i\nend\nfor i in 1:3\ny += i\nend" => (; x=8.0, y=6.0),
        "for i in 1:3\nfor j in 1:i\nx += j\nend\nend\nfor j in w\ny += j\nend" => (; x=11.0, y=7.0),
        "for i in w\nx += i\nend\ni = 2\ny += i" => (; x=8.0, y=2.0),
        "for (i, a) in enumerate(w)\nx += i * a\nend\nfor (a, i) in enumerate(w)\ny += i\nend" => (; x=18.0, y=7.0))
    test_values(body, expected)
end

@testset "a constant of the module has the name of the variable" begin
    # An update reads no value of its module, with a loop or without one, so the loop has nothing to hide.
    test_values("for MANY in 1:3\nx += MANY\nend", (; x=7.0))
    @test occursin("cannot infer sampler layout for MANY", refusal("", "x += MANY"))
    @test occursin("cannot infer sampler layout for MANY", refusal("bump!() = begin\nx += MANY\nend", "for MANY in 1:3\nbump!()\nend"))
end

@testset "a named tuple takes the variable: $(line(body))" for (body, expected) in (
        "for i in 1:2\nq = (; i, b=1.0)\nx += q.i\nend" => (; x=4.0),
        "for i in 1:2\nq = (; low=i, b=x)\nx += q.low + q.b\nend" => (; x=8.0),
        "for i in w\nq = (; low=i, b=1.0)\nx += q.low\nend" => (; x=8.0),
        "q = (; low=0, b=1.0)\nfor i in 1:3\nq = (; low=i, b=x)\nend\nx = 1.0 * q.low" => (; x=3.0))
    test_values(body, expected)
end

# An update that belongs to no state reads a state as `s.k`. Its loop can have the name of one of its own arguments, or of a
# name that it gave a value before.
@kernel add_up!(s, k) = begin
    m = 2
    for k in 1:3
        s.x += k
    end
    for m in 1:1
        s.x += m
    end
    s.y = 1.0 * (k + m)
end
@kernel called_on_a_point(k, point) = begin
    go!() = begin
        add_up!(point, 2 * k)
    end
end
@testset "an update that belongs to no state" begin
    point = (; x=1.0, y=0.0)
    s = compile_state_transition(called_on_a_point, :go!, (; k=5, point); outputs=(:k, :point))
    for out in (run!(s), transition!(prepare_julia(s)))
        @test (out.k, out.point.x, out.point.y) == (5, 8.0, 12.0)
    end
end

@kernel counts(k, total) = begin
    tally!() = begin
        for k in 1:3
            total += k
        end
    end
end
@kernel holds_counts(k, total) = begin
    counted = counts(k, total)
    go!() = begin
        tally!(counted)
    end
end
@testset "a held state whose loop counts with the name of its input" begin
    s = compile_state_transition(holds_counts, :go!, (; k=5, total=0.5); outputs=(:k, :total))
    @test values(run!(s)) == (5, 6.5)
    @test values(transition!(prepare_julia(s))) == (5, 6.5)
end

@testset "a refusal names the variable as its author wrote it" begin
    said = refusal("", "for k in 1:3\nx += not_defined(k)\nend")
    @test occursin("not_defined(k)", said)
    @test !occursin("loop_k", said)
end

# `scaled` is a function of this module, and `log` one of Julia's. In Julia the loop's value hides them, and is no function.
@testset "a variable that its loop calls: $(line(body))" for (body, name) in (
        "for n in w\nx += n(2.0)\nend" => "n",
        "for q in w\nx += q(2.0)\nend" => "q",
        "for scaled in w\nx += scaled(2.0)\nend" => "scaled",
        "for log in w\nx += log(2.0)\nend" => "log",
        "for scaled in w\nx += sum(scaled.(w))\nend" => "scaled",
        "for scaled in w\nx += sum(scaled(v) for v in w)\nend" => "scaled",
        "for (k, scaled) in enumerate(w)\nx += scaled(k)\nend" => "scaled")
    @test_throws MethodError in_julia("", body, (:x,))
    said = refusal("", body)
    @test occursin("`go!` calls `$name` in `x += ", said)
    @test occursin("and `$name` is the variable of a loop of `go!`", said)
    @test !occursin("loop_", said)
end
@testset "a function whose name a loop counts with elsewhere: $(line(body))" for (body, expected) in (
        "for scaled in w\nx += scaled\nend\ny = scaled(k=2)" => (; x=8.0, y=20.0),
        # The range of a loop is read outside of it.
        "for scaled in 1:Int(scaled(k=0.2))\nx += scaled\nend" => (; x=4.0))
    test_values(body, expected)
end

# In Julia nothing outside of a loop sees its variable, and `i` has no other value here.
@testset "a variable that is read outside of its loop: $(line(more)) $(line(body))" for (more, body) in (
        ("bump!() = begin\nx += i\nend", "for i in 1:3\nbump!()\nend"),
        ("bump!() = begin\nx += i\nend", "for i in w\nbump!()\nend"),
        ("tripled() = 3 * i", "for i in 1:3\nx += tripled()\nend"),
        ("row = w[i]", "for i in 1:3\nx += row\nend"),
        ("", "for i in 1:3\nx += i\nend\ny = 1.0 * i\nx += y"))
    said = refusal(more, body)
    @test occursin("In `go!` the name `i` belongs to a scope of its own", said)
    @test occursin("as in `f(i)`", said)
end
@testset "a variable of a loop as an output" begin
    said = refusal("", "for i in 1:3\nx += i\nend", (:x, :i))
    @test occursin("the state has no value `i` to give back as an output. In `go!` the name `i` belongs to a scope", said)
    @test occursin("as in `last = i`", said)
end
@testset "what to write instead" begin
    test_values("for i in 1:3\nbump!(i)\nend", (; x=8.0); more="bump!(j) = begin\nx += w[j]\nend")
    test_values("for i in 1:3\nx += tripled(i)\nend", (; x=19.0); more="tripled(j) = 3 * j")
    test_values("for i in 1:3\nat = i\nx += row\nend", (; x=8.0); more="row = w[at]", julia=false)
    test_values("last = 0\nfor i in 1:3\nlast = i\nend\ny = 1.0 * last", (; y=3.0))
end
# The variable has its value in each round, so nothing is computed before a call that takes it.
@testset "a call that takes the variable has no line of its own for it" begin
    for more in ("bump!(j) = begin\nx += w[j]\nend", "bump!(j) = begin\nx += 1.0\nend",
            "bump!(j) = begin\nadd!(j)\nend\nadd!(j) = begin\nx += w[j]\nend")
        @test !occursin("materialize", method_text(build(more, "for i in 1:3\nbump!(i)\nend", (:x,)).method))
    end
    # A value that an equation gives is still computed before the call.
    @test occursin("materialize", method_text(build("row = 2 * w[1]\nbump!(j) = begin\nx += j\nend", "bump!(row)", (:x,)).method))
    # After the loop there is no such value, also for an update that does not read its argument.
    @test_throws "unknown quantity i" build("bump!(j) = begin\nx += 1.0\nend", "for i in 1:3\nx += i\nend\nbump!(i)", (:x,))
end

# An observer's loops count with a name that the sampler assigns, with one that it reads, and with a field of the observer's own.
@kernel counts_leaves() = begin
    observe_initial!(; z) = begin
        counted = 0.0
        i = 7
    end
    observe_leaf!(; z, energy_error) = begin
        for num_doublings in 1:2
            counted += num_doublings
        end
        for step_size in z.position
            counted += 0.0 * step_size
        end
        for i in 1:2
            counted += i
        end
        i += 0
    end
end
gaussian(q, control) = (-sum(abs2, q) / 2, -q)
# The draw, the number of its points, and `more` of the observer.
function one_transition(observers, more)
    m = reactive_nuts_method(; value_and_gradient=BlackBoxKernel(:eval; native=NativeBinding(gaussian)), observers)
    q, outputs = [0.3, -0.2], (nuts_outputs(m)..., more...)
    logdensity, gradient = gaussian(q, ())
    given = reactive_nuts_prototypes(m; key=UInt64(731), position=q, control=(), step_size=0.25, inverse_mass=ones(2),
        max_depth=6, logdensity, gradient)
    inputs = nuts_inputs(m; outputs)
    after = NamedTuple{outputs}(run_resolved(resolve_method(m; valid=inputs, outputs), map(n -> given[n], inputs)...))
    after[(:position, :n_states, more...)]
end
@testset "an observer's loop leaves the names of the sampler" begin
    alone = Base.invokelatest(one_transition, (), ())
    watched = Base.invokelatest(one_transition, (counts_leaves,), (:counted, :i))
    @test watched.position == alone.position
    @test watched.n_states == alone.n_states
    # Each leaf adds 1 + 2 twice.
    @test watched.counted == 6.0 * alone.n_states
    @test watched.i == 7
end

end
