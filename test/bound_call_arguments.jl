using Test, ReactiveKernelMethods
import ReactiveKernelsJAX

module BoundCallArguments
using ReactiveKernelMethods: @kernel

@kernel direct(x, step, f) = begin
    value = f(x + step)
end
@kernel named(x, step, f) = begin
    trial = x + step
    value = f(trial)
end
@kernel ordered(x, step, f) = begin
    value = f(step, x + step, x, x, 2.0)
end
@kernel repeated(x, step, f) = begin
    value = f(step, x, x)
end
function indexed(column)
    @kernel state(x, rows, step, f) = begin
        value = f(x, rows[column], rows[4], rows[5], step)
    end
    state
end
@kernel aliased(x, step, f) = begin
    position = x
    value = f(position + step)
end
@kernel qualified(x, step, f) = begin
    value = f(Base.abs2(x) + step)
end
@kernel joint(x, step, f) = begin
    value, other = f(x + step)
end
@kernel nested(x, step, f, g) = begin
    value = f(g(x + step), x)
end
@kernel literal(x, step, f) = begin
    value = f(3.0)
end
@kernel nullary(x, step, f) = begin
    value = f()
end
@kernel tuple_argument(x, step, f) = begin
    value = f((x, step))
end
@kernel vector_argument(x, step, f) = begin
    value = f(x .+ step)
end
@kernel reduction_argument(x, step, f) = begin
    value = f(sum(abs2, x) + step)
end
@kernel square(x) = begin
    value = x * x
end
@kernel keep!(s) = begin
    s.step = s.value
end
@kernel twice!(s) = begin
    s.step = s.value
    s.step = s.value
end
function captured(offset)
    @kernel state(x, step, f) = begin
        value = f(x + step + offset)
    end
    state
end
const OFFSET = 2.0
@kernel global_argument(x, step, f) = begin
    value = f(x + step + OFFSET)
end
end

@testset "Bound calls retain Julia argument expressions" begin
    B = BoundCallArguments
    for (state, f, expected) in (
            (B.direct, abs2, 72.25), (B.named, abs2, 72.25),
            (B.direct, max, 8.5), (B.named, max, 8.5),
            (B.ordered, (a,b,c,d,e) -> 100a + 10b + c + d + e, 888.0),
            (B.repeated, (a,b,c) -> 100a + 10b + c, 805.5),
            (B.aliased, abs2, 72.25),
            (B.qualified, abs2, 68.0625),
            (B.literal, abs2, 9.0), (B.nullary, () -> 7.0, 7.0),
            (B.tuple_argument, x -> x[1] + x[2], 8.5),
            (B.captured(2.0), abs2, 110.25),
            (B.captured(3.0), abs2, 132.25),
            (B.global_argument, abs2, 110.25))
        calls = Ref(0)
        counted(args...) = (calls[] += 1; f(args...))
        method = compile_state_transition(state, B.keep!, (;x=0.5, step=8.0);
            bindings=(f=counted,), hints=(value=0.0,), outputs=(:step,))
        native = prepare_julia(method)
        @test !isempty(jax_source(method))
        @test calls[] == 0
        @test run!(method) == (;step=expected)
        @test calls[] == 1
        @test transition!(native) == (;step=expected)
        @test calls[] == 2
    end
    # A chart pullback takes several arguments from one tuple. Capture the
    # first index so dropping the source's captures would also fail here.
    encode(a,b,c,d,e) = 10000a + 1000b + 100c + 10d + e
    indexed = compile_state_transition(B.indexed(3), B.keep!,
        (;x=1.0, rows=(0.0, 0.0, 2.0, 3.0, 4.0), step=5.0);
        bindings=(f=encode,), outputs=(:step,))
    @test run!(indexed) == transition!(prepare_julia(indexed)) == (;step=12345.0)
    @test !isempty(jax_source(indexed))
    # A bound graph infers its output from the computed argument's layout.
    pure = compile_state_transition(B.direct, B.keep!, (;x=0.5, step=8.0);
        bindings=(f=B.square,), outputs=(:step,))
    @test run!(pure) == transition!(prepare_julia(pure)) == (;step=72.25)
    nested = compile_state_transition(B.nested, B.keep!, (;x=0.5, step=8.0);
        bindings=(f=+, g=B.square), outputs=(:step,))
    @test run!(nested) == transition!(prepare_julia(nested)) == (;step=72.75)
    vector = compile_state_transition(B.vector_argument, B.keep!, (;x=[0.5,1.5], step=8.0);
        bindings=(f=sum,), hints=(value=0.0,), outputs=(:step,))
    @test run!(vector) == transition!(prepare_julia(vector)) == (;step=18.0)
    reduction = compile_state_transition(B.reduction_argument, B.keep!, (;x=[0.5,1.5], step=8.0);
        bindings=(f=abs2,), outputs=(:step,))
    @test run!(reduction) == transition!(prepare_julia(reduction)) == (;step=110.25)
    @test !isempty(jax_source(reduction))
    # A write invalidates the argument expression as well as the bound result.
    twice = compile_state_transition(B.direct, B.twice!, (;x=0.5, step=8.0);
        bindings=(f=abs2,), outputs=(:step,))
    @test run!(twice) == transition!(prepare_julia(twice)) == (;step=72.75^2)
    calls = Ref(0)
    pair(x) = (calls[] += 1; (x^2, -x))
    joint = compile_state_transition(B.joint, B.keep!, (;x=0.5, step=8.0);
        bindings=(f=pair,), hints=(value=0.0, other=0.0), outputs=(:step,))
    @test calls[] == 0
    @test run!(joint) == transition!(prepare_julia(joint)) == (;step=72.25)
    @test calls[] == 2

    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to execute bound-call arguments in JAX"
    else
        mktempdir() do dir
            for (name, state, bindings) in (
                    ("direct", B.direct, (f=abs2,)),
                    ("ordered", B.ordered, (f=+,)),
                    ("nested", B.nested, (f=+, g=B.square)),
                    ("captured", B.captured(2.0), (f=abs2,)),
                    ("pure", B.direct, (f=B.square,)))
                method = compile_state_transition(state, B.keep!, (;x=0.5,step=8.0);
                    bindings, hints=(value=0.0,), outputs=(:step,))
                write(joinpath(dir, name * ".py"), jax_source(method))
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__,"bound_call_arguments.py")) $dir`;stdout,stderr))
        end
    end
end
