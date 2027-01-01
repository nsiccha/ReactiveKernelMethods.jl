# A call of a kernel given in `bindings` can hand it `nothing`, as a call of a kernel of the module can: written out, by a
# name that the build knows to be `nothing`, or by a name of `constants`. No value of the run holds `nothing`, so it is
# written into the kernel of the call. Each value below is that of the same lines in plain Julia, written down by hand.
module TestNothingForBoundKernels

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
import ReactiveKernels, ReactiveKernelsJAX, Enzyme
import DifferentiationInterface: AutoEnzyme

ReactiveKernels.@kernel summed(x, shift, unit) = begin
    result = sum(x) + (isnothing(shift) ? 0.0 : 10 * sum(shift)) + (isnothing(unit) ? 100.0 : unit)
end
ReactiveKernels.@kernel pair(x, shift) = begin
    low = isnothing(shift) ? 2 .* x : x .- shift
    high = sum(x)
    return low, high
end

@kernel calls(part, x, w, how) = begin
    literal() = begin
        y = f(x, nothing, w)
        return y
    end
    first_and_last(a) = begin
        y = f(a, nothing, nothing)
        return y
    end
    # What the build knows of a name decides it, as it decides a branch.
    by_name() = begin
        shift = isnothing(part) ? nothing : x
        y = f(x, shift, w)
        return y
    end
    by_input() = begin
        y = f(x, part, w)
        return y
    end
    by_constant() = begin
        y = f(x, how, w)
        return y
    end
    in_expression() = begin
        y = 2 * f(x, nothing, w) + 1
        return y
    end
    each_round(n) = begin
        y = 0.0
        for k in 1:n
            z = f(k .* x, nothing, w)
            y += z
        end
        return y
    end
    record() = begin
        r = g(x, nothing)
        y = sum(r.low) + r.high
        return y
    end
    one_result() = begin
        y = g(x, nothing)
        return y
    end
    places() = begin
        low, high = g(x, nothing)
        y = sum(low) + high
        return y
    end
end
@kernel equation(x, w) = begin
    y = f(x, nothing, w)
    read() = begin
        out = y + 1
        return out
    end
end
@kernel arithmetic(part, x) = begin
    added() = begin
        shift = isnothing(part) ? nothing : x
        y = x .+ shift
        return y
    end
end

const X = [1.0, 2.0, 3.0]
const INPUTS = (; part=nothing, x=X, w=7.0)
# A choice has a shape where both of its arms have one, and `sum(nothing)` has none: the result needs an example, in a call
# of a kernel of the module too.
const HINTS = (; f=0.0, g=(; low=X, high=0.0))
# `pair` as the module has it gives its results by their places. Bound with names it gives a record, and a binding can
# also take one result of the two.
const NAMED = PureKernel(pair; have=(:x, :shift), want=(; low=:low, high=:high))
const HIGH = PureKernel(pair; have=(:x, :shift), want=:high)
built(method, inputs=(;); bindings=(; f=summed, g=NAMED), hints=HINTS) = compile_state_transition(calls, method,
    (; INPUTS..., inputs...); bindings, constants=(; how=nothing), outputs=(:y,), hints)
both(s) = (only(run!(s)), only(transition!(prepare_julia(s))))

const CASES = (                                    # the method, its inputs, the value, and what `g` is
    (:literal, (;), 13.0, NAMED),                  # 6 + 7
    (:first_and_last, (; a=[4.0, 5.0]), 109.0, NAMED),
    (:by_name, (;), 13.0, NAMED),
    (:by_input, (;), 13.0, NAMED),
    (:by_constant, (;), 13.0, NAMED),
    (:in_expression, (;), 27.0, NAMED),
    (:each_round, (; n=3), 57.0, NAMED),           # 36 + 21
    (:record, (;), 18.0, NAMED),                   # 12 + 6
    (:places, (;), 18.0, NAMED),
    (:places, (;), 18.0, pair),
    (:one_result, (;), 6.0, HIGH))
hints_of(g) = g === HIGH ? (; HINTS..., g=0.0) : HINTS
@testset "a bound kernel takes `nothing`: $method, $(nameof(typeof(g)))" for (method, inputs, value, g) in CASES
    @test both(built(method, inputs; bindings=(; f=summed, g), hints=hints_of(g))) == (value, value)
end

@testset "the JAX modules" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the JAX modules"
    else
        mktempdir() do dir
            written = map(enumerate(CASES)) do (i, (method, inputs, value, g))
                given = (; x=X, w=7.0, inputs...)
                s = compile_state_transition(calls, method, given; bindings=(; f=summed, g),
                    constants=(; part=nothing, how=nothing), outputs=(:y,), hints=hints_of(g))
                write(joinpath(dir, "case_$i.py"), jax_source(s))
                "\"case_$i\": [{" * join(("\"$k\": $v" for (k, v) in pairs(given)), ", ") * "}, $value]"
            end
            write(joinpath(dir, "cases.json"), "{" * join(written, ", ") * "}")
            @test success(pipeline(`$python $(joinpath(@__DIR__, "nothing_for_bound_kernels.py")) $dir`; stdout, stderr))
        end
    end
end

@testset "a value of the run in the same place" begin
    s = compile_state_transition(calls, :by_input, (; part=[0.5, 0.5], x=X, w=7.0);
        bindings=(; f=summed, g=NAMED), constants=(; how=nothing), outputs=(:y,))
    @test both(s) == (23.0, 23.0)
end

@testset "in an equation of the state" begin
    s = compile_state_transition(equation, :read, (; x=X, w=7.0); bindings=(; f=summed), outputs=(:out,),
        hints=(; f=0.0))
    @test both(s) == (14.0, 14.0)
end

@testset "a mapped kernel" begin
    one = PureKernel(summed; have=(:x, :shift, :unit), want=:result)
    s = compile_state_transition(calls, :first_and_last, (; INPUTS..., a=[1.0 2.0; 3.0 4.0]);
        bindings=(; f=MappedKernel(one; mapped=(true, false, false)), g=NAMED), constants=(; how=nothing),
        hints=(; f=zeros(2)), outputs=(:y,))
    @test both(s) == ([104.0, 106.0], [104.0, 106.0])
end

@testset "a function" begin
    plain(x, shift, w) = sum(x) + (isnothing(shift) ? 0.0 : sum(shift)) + w
    @test both(built(:literal; bindings=(; f=plain, g=NAMED), hints=(; f=0.0))) == (13.0, 13.0)
end

# A derivative through the call, in the array and in the number beside the `nothing`.
@testset "a derivative" begin
    k = resolved_kernel(built(:literal))
    slope = ReactiveKernels.ad_value_and_gradient_kernel(k, AutoEnzyme(); active=(:x, :w), want=:result)
    value, slopes = slope((getfield(INPUTS, n) for n in getfield(k, :have_names))...)
    @test value == 13.0 && slopes.x == ones(3) && slopes.w == 1.0
end

@testset "no allocations in compiled Julia" begin
    s = prepare_julia(built(:literal))
    bytes(s) = (transition!(s); @allocated transition!(s))
    @test bytes(s) == 0
end

@testset "refused: `nothing` in arithmetic" begin
    said = try
        compile_state_transition(arithmetic, :added, (; part=nothing, x=X); outputs=(:y,))
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("`if !isnothing(...)`", said)
end

end
