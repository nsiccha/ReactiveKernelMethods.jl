# `constants=(; bucket=(; fast=true))` fixes the field `fast` of the input `bucket` when the method is built, and the method has
# no other branch. A call that gives another value there is refused, and the words name the field and both values.
module TestFixedFieldsAtTheCall

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
import ReactiveKernels: Procedures

@kernel tabled(a, bucket, parts) = begin
    step!() = begin
        a += bucket.fast ? bucket.w : 10 * bucket.w
    end
    count!() = begin
        a += bucket.rounds * bucket.w
    end
    inner!() = begin
        a += bucket.inner.on ? bucket.w : 0.0
    end
    absent!() = begin
        a += isnothing(bucket.prior) ? bucket.w : 0.0
    end
    chosen!() = begin
        a += bucket.family === :normal ? bucket.w : 0.0
    end
    parts!() = begin
        for (part,) in zip(parts)
            a += part.wide ? part.w : 10 * part.w
        end
    end
    # No line reads `bucket`, so no answer of this method rests on it.
    apart!() = begin
        a += 1.0
    end
end

const BUCKET = (; fast=true, rounds=3, inner=(; on=true), prior=nothing, family=:normal, w=2.0)
const PARTS = ((; wide=true, w=1.0), (; wide=false, w=2.0))
function built(method, field)
    fixed = field === :parts ? (; parts=map(p -> (; p.wide), PARTS)) : (; bucket=BUCKET[(field,)])
    used = (; a=1.0, bucket=field === :parts ? (; w=2.0) : BUCKET[(field, :w)], parts=PARTS)
    compile_state_transition(tabled, method, used; outputs=(:a,), constants=fixed)
end
changed(field, value) = (; bucket=merge(BUCKET[(field, :w)], NamedTuple{(field,)}((value,))))

interpreted(s; given...) = only(values(run!(s; given...)))
compiled(s; given...) = only(values(transition!(prepare_julia(s); given...)))
resolved(s; given...) = only(run_resolved(s.program, (merge(s.inputs, (; given...))[n] for n in s.program.inputs)...))

# method, field, Julia's value of `a`, another value and how the refusal writes both
const CASES = (
    (:step!, :fast, 3.0, changed(:fast, false), ("bucket.fast", "true", "false")),
    (:count!, :rounds, 7.0, changed(:rounds, 4), ("bucket.rounds", "3", "4")),
    (:inner!, :inner, 3.0, changed(:inner, (; on=false)), ("bucket.inner.on", "true", "false")),
    (:absent!, :prior, 3.0, changed(:prior, 5.0), ("bucket.prior", "nothing", "5.0")),
    (:chosen!, :family, 3.0, changed(:family, :other), ("bucket.family", ":normal", ":other")),
    (:parts!, :parts, 22.0, (; parts=(PARTS[1], (; wide=true, w=2.0))), ("parts[2].wide", "false", "true")))

again(field) = field === :parts ? (; parts=map(p -> (; p.wide, w=2 * p.w), PARTS)) :
    (; bucket=merge(BUCKET[(field, :w)], (; w=4.0)))
said(f) = try f(); "" catch e; e isa ArgumentError ? sprint(showerror, e) : rethrow() end
@testset "$method, $run" for (method, field, expected, other, words) in CASES, run in (interpreted, compiled, resolved)
    s = built(method, field)
    @test run(s) == expected
    # The same value, in a record with another value of the run.
    @test run(s; again(field)...) == 2 * expected - 1
    refused = said(() -> run(s; other...))
    @test all(w -> occursin(w, refused), words)
end

# The procedure, from which C++, C and wasm are printed, says which value was fixed. A `Symbol` and `nothing` are in the type of
# its inputs.
@testset "$method, a procedure" for (method, field, expected, other, words) in CASES[[1, 2, 3, 6]]
    s = built(method, field)
    p = resolved_procedure(s).procedure
    run(; given...) = Procedures.interpret(p, (merge(s.inputs, (; given...))[n] for n in s.program.inputs)...)
    @test only(run()) == expected
    @test only(run(; again(field)...)) == 2 * expected - 1
    refused = said(() -> run(; other...))
    @test all(w -> occursin(w, refused), words[1:2])
end

# A field that the input does not have is fixed by `constants` alone, and no line has to read the input.
@testset "what else `constants` can hold" begin
    used = (; a=1.0, bucket=(; fast=true), parts=PARTS)
    s = compile_state_transition(tabled, :apart!, used; outputs=(:a,), constants=(; bucket=(; fast=true, rounds=3)))
    for run in (interpreted, compiled, resolved)
        @test run(s) == 2.0
        @test occursin("bucket.fast", said(() -> run(s; bucket=(; fast=false))))
    end
end

# JAX knows a value where the caller gives a number or an array. It does not know one that `jax.jit` traces.
@testset "JAX" begin
    command = get(ENV, "RK_JAX_PYTHON", "")
    python(x::Bool) = x ? "True" : "False"
    python(x::Real) = repr(x)
    python(::Nothing) = "None"
    python(x::Tuple) = "($(join(map(python, x), ", ")),)"
    python(x::NamedTuple) = "{$(join(("\"$k\": $(python(v))" for (k, v) in pairs(x)), ", "))}"
    if isempty(command)
        @test_skip "set RK_JAX_PYTHON to run these methods under JAX"
    else
        mktempdir() do dir
            open(joinpath(dir, "run.py"), "w") do io
                println(io, "import jax\njax.config.update(\"jax_enable_x64\", True)\n", """
                    def refused(f, given, words):
                        try:
                            f(*given)
                        except ValueError as e:
                            assert all(w in str(e) for w in words), str(e)
                            return
                        raise AssertionError("taken")
                    """)
                for (method, field, expected, other, words) in CASES
                    field === :family && continue       # a `Symbol` is no value of JAX
                    s, name = built(method, field), chop(string(method))
                    write(joinpath(dir, "$name.py"), jax_source(s))
                    inputs(given) = python(Tuple(merge(s.inputs, given)[n] for n in s.program.inputs))
                    spoken = (words[1], python.((field === :fast ? (true, false) : field === :rounds ? (3, 4) :
                        field === :inner ? (true, false) : field === :prior ? (nothing, 5.0) : (false, true)))...)
                    println(io, "import $name\nassert float($name.transition(*$(inputs((;))))[0]) == $expected")
                    println(io, "assert float(jax.jit($name.transition)(*$(inputs(again(field))))[0]) == $(2 * expected - 1)")
                    println(io, "refused($name.transition, $(inputs(other)), [$(join(repr.(spoken), ", "))])")
                end
            end
            @test success(pipeline(`$command $(joinpath(dir, "run.py"))`; stdout, stderr))
        end
    end
end

end
