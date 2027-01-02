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
    # Compiled Julia takes no record with a `Symbol` in it.
    method === :chosen! && run === compiled && continue
    s = built(method, field)
    @test run(s) == expected
    # The same value, in a record with another value of the run.
    @test run(s; again(field)...) == 2 * expected - 1
    refused = said(() -> run(s; other...))
    # Compiled Julia asks first whether each input has the types of the build, and a number for `nothing` has not.
    @test method === :absent! && run === compiled ? occursin("`bucket`: expected a scalar of type Nothing", refused) :
        all(w -> occursin(w, refused), words)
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

# The printed C++, compiled and called from C. A refused call returns the status 1, which has no message, and writes no output.
module FixedFieldsCpp
using ReactiveKernelMethods: cpp_source, cpp_header
import ReactiveKernels, ReactiveKernelsCpp
include("portable_c_host.jl")
function calls(s, name, given)
    decl, body = String[], IOBuffer()
    println(body, "static void check(void) {")
    for (k, more) in enumerate(given)
        println(body, "  { $(name)_inputs in = {0}; $(name)_outputs out = {0}; out.rk_result = -1.0;")
        assign!(body, decl, "in", NamedTuple(n => get(more, n, s.inputs[n]) for n in s.program.inputs))
        println(body, "  int status = $name(&in, &out); printf(\"call $k %d\", status); print_double(out.rk_result); printf(\"\\n\"); }")
    end
    println(body, "}")
    lines = output_lines(compile_and_run(cpp_source(s; name), cpp_header(s; name), host_program(decl, String(take!(body)), ["check"])))
    map(k -> (w = split(lines["call", "$k"]); (parse(Int, w[1]), parse(Float64, w[2]))), eachindex(given))
end
end
@testset "$method, compiled C++" for (method, field, expected, other) in CASES[[1, 2]]
    s = built(method, field)
    @test FixedFieldsCpp.calls(s, chop(string(method)), [(;), again(field), other]) ==
        [(0, expected), (0, 2 * expected - 1), (1, -1.0)]
end

# The method takes every input of its example, so a record that none of its steps reads is asked too.
@testset "a record that nothing reads" begin
    s = compile_state_transition(tabled, :apart!, (; a=1.0, bucket=(; fast=true), parts=PARTS); outputs=(:a,),
        constants=(; bucket=(; fast=true, rounds=3)))
    for run in (interpreted, compiled, resolved)
        @test run(s) == 2.0
        @test occursin("bucket.fast", said(() -> run(s; bucket=(; fast=false))))
    end
end

# A field that the example does not have is fixed by `constants` alone, and a call can give it all the same.
without_rounds() = compile_state_transition(tabled, :count!, (; a=1.0, bucket=(; w=2.0), parts=PARTS); outputs=(:a,),
    constants=(; bucket=(; rounds=3)))
@testset "a field that the example does not have" begin
    s = without_rounds()
    for run in (interpreted, compiled, resolved)
        @test run(s) == 7.0
        @test run(s; bucket=(; w=4.0)) == 13.0
        refused = said(() -> run(s; bucket=(; w=4.0, rounds=4)))
        @test run === compiled ? occursin("`bucket`: the tuple or record does not match its prototype", refused) :
            all(w -> occursin(w, refused), ("bucket.rounds", "3", "4"))
    end
    @test only(Procedures.interpret(resolved_procedure(s).procedure, (s.inputs[n] for n in s.program.inputs)...)) == 7.0
end

# The length of an array is an input, `n`, and the state has the array for the number of its example, 3. A call with a larger one
# is refused before it writes, and the words name both. `bucket` is a record, so the printed C function takes records too.
@kernel filled(a, bucket, n) = begin
    rows!() = begin
        rows = Vector{typeof(a)}(undef, n)
        for i in 1:n
            rows[i] = i * bucket.w
        end
        for i in 1:n
            row = rows[i]
            a += row
        end
    end
    powers!() = begin
        rows = Vector{typeof(a)}(undef, 2^n)
        for i in 1:2^n
            rows[i] = i * bucket.w
        end
        row = rows[2^n]
        a += row
    end
end
# method, `a` after a call with 2 and with 3, and what the refusal of 4 says
const FILLED = ((:rows!, 7.0, 13.0, ("`n` is 4", "4 entries in `rows`", "the array has 3")),
    (:powers!, 9.0, 17.0, ("`n` is 4", "2^4 entries in `rows`", "the array has 8")))
filled_state(method) = compile_state_transition(filled, method, (; a=1.0, bucket=(; w=2.0), n=3); outputs=(:a,))
without_room(f) = try f(); "" catch e; e isa DimensionMismatch ? sprint(showerror, e) : rethrow() end
@testset "$method, more entries than the array has, $run" for (method, two, three, words) in FILLED,
        run in (interpreted, compiled, resolved)
    s = filled_state(method)
    @test run(s; n=2) == two
    @test run(s; n=3) == three
    refused = without_room(() -> run(s; n=4))
    @test all(w -> occursin(w, refused), words)
end
@testset "$method, more entries than the array has, compiled C++" for (method, two, three) in FILLED
    @test FixedFieldsCpp.calls(filled_state(method), chop(string(method)), [(; n) for n in (2, 3, 4, 62)]) ==
        [(0, two), (0, three), (1, -1.0), (1, -1.0)]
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
                    # The module has the fixed value in Julia's spelling, and Python gives the other one.
                    spoken = (words[1:2]..., words[3] in ("true", "false") ? uppercasefirst(words[3]) : words[3])
                    println(io, "import $name\nassert float($name.transition(*$(inputs((;))))[0]) == $expected")
                    println(io, "assert float(jax.jit($name.transition)(*$(inputs(again(field))))[0]) == $(2 * expected - 1)")
                    println(io, "refused($name.transition, $(inputs(other)), [$(join(repr.(spoken), ", "))])")
                end
                s = without_rounds()
                write(joinpath(dir, "without.py"), jax_source(s))
                given(bucket) = python(Tuple(merge(s.inputs, (; bucket))[n] for n in s.program.inputs))
                println(io, "import without\nassert float(without.transition(*$(given((; w=4.0))))[0]) == 13.0")
                println(io, "refused(without.transition, $(given((; w=4.0, rounds=4))), ['bucket.rounds', '3', '4'])")
                # A record as a tuple, in the order of the example's fields.
                n = findfirst(==(:bucket), s.program.inputs)
                println(io, "assert float(without.transition(*[$(join((i == n ? "(4.0,)" : python(s.inputs[name])
                    for (i, name) in enumerate(s.program.inputs)), ", "))])[0]) == 13.0")
            end
            @test success(pipeline(`$command $(joinpath(dir, "run.py"))`; stdout, stderr))
        end
    end
end

end
