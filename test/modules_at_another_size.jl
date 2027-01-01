# A JAX module that was printed for one size, called with another one. What the build made from the sizes of its example, as the
# arm of a choice by a size, must be Julia's for the call too, or the module refuses the call.
module TestModulesAtAnotherSize

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
import ReactiveKernels

ReactiveKernels.@kernel function scale_by_columns(V)
    weight = size(V, 2) == 0 ? ones(size(V, 1)) : vec(sum(V; dims=2))
end
@kernel by_size(out, V, x) = begin
    # The arms of the first two have one size each, and those of the third have two.
    chosen!() = (out = sum(size(V, 2) == 0 ? x : 2 .* x))
    choice_of_sums!() = begin
        w = size(V, 2) == 0 ? ones(size(V, 1)) : vec(sum(V; dims=2))
        out = sum(w .* x)
    end
    two_sizes!() = begin
        w = size(V, 2) == 0 ? zeros(1) : V[1, :]
        out = sum(w .+ 1)
    end
    in_a_kernel!() = begin
        w = scale_by_columns(V)
        out = sum(w .* x)
    end
    branch!() = begin
        if size(V, 2) == 0
            w = x
        else
            w = 3 .* x
        end
        out = sum(w)
    end
    square!() = begin
        d = length(x)
        out = sum(zeros(d, d) .+ x)
    end
    tail!() = begin
        d = size(V, 2)
        out = sum(x[d+1:end])
    end
    repeated!() = (out = sum(repeat(x, size(V, 2) + 1)))
    empty!() = begin
        v = zeros(size(V, 2))
        out = sum(x)
        if length(v) > 0
            out = out + 10 + v[1]
        end
    end
end

const AT = ((; x=[1.0, 2.0], V=zeros(2, 0)), (; x=[1.0, 2.0], V=[3.0; 4.0;;]), (; x=[1.0, 2.0], V=[3.0 5.0; 4.0 6.0]),
    (; x=[1.0, 2.0, 4.0], V=[3.0; 4.0; 5.0;;]))
julia(::Val{:chosen!}, V, x) = sum(size(V, 2) == 0 ? x : 2 .* x)
julia(::Val{:choice_of_sums!}, V, x) = sum((size(V, 2) == 0 ? ones(size(V, 1)) : vec(sum(V; dims=2))) .* x)
julia(::Val{:two_sizes!}, V, x) = sum((size(V, 2) == 0 ? zeros(1) : V[1, :]) .+ 1)
julia(::Val{:in_a_kernel!}, V, x) = julia(Val(:choice_of_sums!), V, x)
julia(::Val{:branch!}, V, x) = size(V, 2) == 0 ? sum(x) : 3 * sum(x)
julia(::Val{:square!}, V, x) = sum(zeros(length(x), length(x)) .+ x)
julia(::Val{:tail!}, V, x) = sum(x[size(V, 2)+1:end])
julia(::Val{:repeated!}, V, x) = sum(repeat(x, size(V, 2) + 1))
julia(::Val{:empty!}, V, x) = sum(x) + (size(V, 2) > 0 ? 10 : 0)
const METHODS = (:chosen!, :choice_of_sums!, :two_sizes!, :in_a_kernel!, :branch!, :square!, :tail!, :repeated!, :empty!)
built(method, at) = compile_state_transition(by_size, method, (; out=0.0, at...); outputs=(:out,))

@testset "$method" for method in METHODS, at in AT
    s = built(method, at)
    expected = julia(Val(method), at.V, at.x)
    @test run!(s).out ≈ expected
    @test transition!(prepare_julia(s)).out ≈ expected
end

python(x::Real) = repr(x)
python(x::AbstractArray) = isempty(x) ? "np.zeros($(size(x)))" :
    "np.array([$(join(map(python, ndims(x) == 1 ? x : eachslice(x; dims=1)), ", "))])"
@testset "JAX" begin
    command = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(command)
        @test_skip "set RK_JAX_PYTHON to run these methods under JAX"
    else
        mktempdir() do dir
            open(joinpath(dir, "run.py"), "w") do io
                println(io, """
                    import jax, importlib, numpy as np
                    jax.config.update("jax_enable_x64", True)
                    wrong = []
                    def call(name, built, given, inputs, expected):
                        try:
                            actual = float(jax.jit(importlib.import_module(name).transition)(*inputs)[0])
                        except Exception as e:
                            said = type(e).__name__ + ": " + str(e).splitlines()[0][:150]
                            print(f"{name:22} built {built} given {given}  refused, {said}")
                            if built == given: wrong.append((name, built, given, said))
                            return
                        right = abs(actual - expected) < 1e-12
                        print(f"{name:22} built {built} given {given}  {'right' if right else 'WRONG'} {actual} {expected}")
                        if not right: wrong.append((name, built, given, actual, expected))
                    """)
                for method in METHODS, (i, at) in enumerate(AT)
                    s, name = built(method, at), "$(chop(string(method)))_$i"
                    write(joinpath(dir, "$name.py"), jax_source(s))
                    for (j, other) in enumerate(AT)
                        inputs = join((python(merge((; out=0.0), other)[n]) for n in s.program.inputs), ", ")
                        println(io, "call(\"$name\", $i, $j, ($inputs,), $(julia(Val(method), other.V, other.x)))")
                    end
                end
                println(io, "assert not wrong, wrong")
            end
            @test success(pipeline(`$command $(joinpath(dir, "run.py"))`; stdout, stderr))
        end
    end
end

end
