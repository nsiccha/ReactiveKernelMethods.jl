module TestNumberTypes

# A number that a method makes has the type of its prototype, in every way of running the method. Another type is
# refused: where the method is built if the type is known by then, and else at the call that made the number. The user
# ruled so for the version after 0.1.98. Before, each way did something else with an `Int` where the prototype is a
# `Float64`: the interpreter and compiled Julia went on with the `Int`, C++ and JAX converted some of them.

using Test, ReactiveKernelMethods
import ReactiveKernelMethods as R
using ReactiveKernelMethods: @kernel

# `other` gives an `Int` where `x` is not positive. Julia infers it. `hidden` does the same where inference cannot see it.
other(x) = x > 0 ? x : 0
hidden(x) = Base.inferencebarrier(other(x))
right(x) = x > 0 ? x : zero(x)
pair(x) = (x / 2, Base.inferencebarrier(x > 0 ? 1.0 : 1))
record(x) = (; half=x / 2, unit=Base.inferencebarrier(x > 0 ? 1.0 : 1))

@kernel bound(x, y) = begin
    one!() = begin
        c = f(x)
        y = c / 4
    end
    two!() = begin
        a, c = f(x)
        y = a + c
    end
    whole!() = begin
        r = f(x)
        y = r.half + r.unit
    end
end
one(f; hints=(; c=0.0)) = compile_state_transition(bound, :one!, (; x=1.0, y=0.0); outputs=(:y,), bindings=(; f), hints)
two(f) = compile_state_transition(bound, :two!, (; x=1.0, y=0.0); outputs=(:y,), bindings=(; f), hints=(; a=0.0, c=0.0))
whole(f) = compile_state_transition(bound, :whole!, (; x=1.0, y=0.0); outputs=(:y,), bindings=(; f),
    hints=(; r=(; half=0.0, unit=0.0)))

# The words of a refusal: the function, the name, both types and what to write instead.
function words(f)
    try
        f()
        ""
    catch err
        err isa ArgumentError ? err.msg : rethrow()
    end
end
says(text, parts...) = all(part -> occursin(part, text), parts)

# The ways to run a transition in Julia.
interpreted(s; x) = only(run!(s; x))
resolved(s; x) = only(run_resolved(s.program, values(merge(s.inputs, (; x)))...; prototypes=s.prototypes))
compiled(s; x) = only(transition!(prepare_julia(s); x))
const WAYS = (; interpreted, resolved, compiled)

@testset "the build refuses a function that can return another number type" begin
    @test says(words(() -> one(other)), "`f` can return an `Int64` for `c`", "the prototype of `c` is a `Float64`",
        "`0.0`", "`zero(x)`", "`Float64(f(...))`")
    # The same function with the zero of its argument is taken.
    s = one(right)
    for way in WAYS
        @test way(s; x=2.0) === 0.5
        @test way(s; x=-1.0) === 0.0
    end
end

@testset "a number of another type at the entry is refused by its name: $name" for (name, way) in pairs(WAYS)
    @test says(words(() -> way(one(right); x=2)), "`x`: expected a scalar of type Float64, got a value of type Int64")
end

# A function of the author's own module, which the text calls by its name. It is no binding: the call becomes a kernel, and
# compiled Julia can write such a call into the step itself.
@kernel by_name(x, y) = begin
    one!() = begin
        c = other(x)
        y = c / 4
    end
    two!() = begin
        c = hidden(x)
        y = c / 4
    end
    three!() = begin
        c = right(x)
        y = c / 4
    end
end
named(update; hints=(; c=0.0)) = compile_state_transition(by_name, update, (; x=1.0, y=0.0); outputs=(:y,), hints)
@testset "a function that the text calls by name is held to the example in `hints`" begin
    @test says(words(() -> named(:one!)), "The right side of `c = other(x)` can return an `Int64` for `c`",
        "`Float64(other(x))`")
    s, taken = named(:two!), named(:three!; hints=(;))
    for way in WAYS
        @test way(s; x=2.0) === 0.5
        @test says(words(() -> way(s; x=-1.0)), "The right side of `c = hidden(x)` returned an `Int64` for `c`")
        @test way(taken; x=-1.0) === 0.0
    end
end

@testset "a type that the build cannot know is refused at the call, by the $name" for (name, way) in pairs(WAYS)
    returned = ("`f` returned an `Int64` for", "is a `Float64`", "`Float64(f(...))`")
    s = one(hidden)
    @test way(s; x=2.0) === 0.5
    @test says(words(() -> way(s; x=-1.0)), returned..., "`c`")
    # One of several results, and a field of a record.
    s = two(pair)
    @test way(s; x=2.0) === 2.0
    @test says(words(() -> way(s; x=-1.0)), returned..., "`c`")
    s = whole(record)
    @test way(s; x=2.0) === 2.0
    @test says(words(() -> way(s; x=-1.0)), returned..., "`r.unit`")
end

# A method that is built by hand has no text whose types a build could compare.
const sources = MethodGraph(Quantity[Quantity(n) for n in (:x, :c, :n)])
by_hand(steps...; outputs=(:c,)) = R.ResolvedMethod(sources, (:x, :n), outputs, R.ResolvedSequence(steps...))
const examples = (; x=1.0, c=0.0, n=3)
const PREPARED = (;
    resolved=m -> run_resolved(m, 1.0, 3; prototypes=examples),
    compiled=m -> prepare_julia(m, examples),
    jax=m -> jax_source(m; prototypes=examples),
    procedure=m -> resolved_procedure(m, examples))
@testset "a constant and a copy of a method built by hand are refused before it runs: $name" for (name, way) in pairs(PREPARED)
    @test says(words(() -> way(by_hand(R.ResolvedConst(:c, 2)))), "sets `c` to the constant `2`", "`Int64`", "`Float64`", "Write `2.0`")
    @test says(words(() -> way(by_hand(R.ResolvedPublish((:c,), (:n,))))), "copies `n` to `c`", "`Int64`", "`Float64`")
    @test way(by_hand(R.ResolvedConst(:c, 2.0))) isa Any
    @test way(by_hand(R.ResolvedPublish((:c,), (:x,)))) isa Any
end

# What compiled Julia adds is a check around the function that the workspace holds, and only where Julia cannot tell the
# type. A driver's text and the workspace of any other method stay as they were.
@testset "compiled Julia checks only a result whose type it cannot infer" begin
    checked(s) = any(k -> k isa R._NumbersChecked, values(prepare_julia(s).workspace.kernels))
    @test checked(one(hidden))
    @test !checked(one(right))
    prepared = prepare_julia(one(right))
    destinations = (nothing,)
    call(p) = @allocated transition!(p; x=2.0)
    call(prepared)
    @test call(prepared) == 0
end

@testset "a run without prototypes has nothing to hold a number to" begin
    @test run_resolved(by_hand(R.ResolvedConst(:c, 2)), 1.0, 3) === (2,)
end

@testset "a JAX module checks what a function of Python returns" begin
    jax_python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(jax_python)
        @test_skip "set RK_JAX_PYTHON to run the modules"
    else
        mktempdir() do dir
            write(joinpath(dir, "single.py"), jax_source(one(hidden)))
            write(joinpath(dir, "several.py"), jax_source(two(pair)))
            write(joinpath(dir, "fields.py"), jax_source(whole(record)))
            write(joinpath(dir, "check.py"), """
import jax, jax.numpy as jnp
import single, several, fields
def run(module, f):
    return jax.jit(module.bind(f=f).transition)(1.0, 0.0)
def taken(module, f, expected):
    assert float(run(module, f)[0]) == expected
def refused(module, f, *parts):
    try:
        run(module, f)
    except TypeError as err:
        assert all(p in str(err) for p in parts), str(err)
    else:
        raise AssertionError(f'{module.__name__} took it')
# A plain Python number and a weakly typed value of the same kind count as the prototype's type.
taken(single, lambda x: 2.0, 0.5)
taken(single, lambda x: x, 0.25)
taken(single, lambda x: jnp.where(x > 0, 2.0, 0), 0.5)
refused(single, lambda x: 2, '`f`', '`c`', 'int', 'float64')
refused(single, lambda x: jnp.int32(2), '`f`', '`c`', 'int32', 'float64')
refused(single, lambda x: jnp.float32(2), '`f`', '`c`', 'float32', 'float64')
taken(several, lambda x: (x, 1.0), 2.0)
refused(several, lambda x: (x, 1), '`f`', '`c`')
taken(fields, lambda x: {'half': x, 'unit': 1.0}, 2.0)
refused(fields, lambda x: {'half': x, 'unit': 1}, '`f`', '`r.unit`')
print('the modules hold')
""")
            @test occursin("the modules hold", read(setenv(`$jax_python -I -c "import sys; sys.path.insert(0, '$dir'); import check"`,
                "JAX_PLATFORMS" => "cpu", "PATH" => ENV["PATH"], "HOME" => ENV["HOME"]), String))
        end
    end
end

end
