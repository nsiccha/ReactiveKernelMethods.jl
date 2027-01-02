using Test, ReactiveKernelMethods
import ReactiveKernels, ReactiveKernelsCpp, ReactiveKernelsJAX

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
@kernel keep_s!(st) = begin
    st.s = st.value
end
function boxed_mul()
    c = 2.0
    @kernel state(s, told) = begin
        value = told(2 * c, s)
    end
    state, v -> (c = v)
end
function boxed_branch()
    c = 2.0
    @kernel state(s, told) = begin
        value = told(c > 0 ? s : -s, s)
    end
    state, v -> (c = v)
end
function boxed_ifelse()
    c = 2.0
    @kernel state(s, told) = begin
        value = told(ifelse(c > 0, s, -s), s)
    end
    state, v -> (c = v)
end
function boxed_typed()
    local c::Float64 = 2.0
    @kernel state(s, told) = begin
        value = told(c > 0 ? s : -s, s)
    end
    state, v -> (c = v)
end
function boxed_before_build()
    c = 2.0
    @kernel state(s, told) = begin
        value = told(c > 0 ? s : -s, s)
    end
    c = -1.0
    state, v -> (c = v)
end
function boxed_plain()
    c = 2.0
    @kernel state(s) = begin
        value = 2 * c + s
    end
    state, v -> (c = v)
end
function boxed_unassigned()
    local c
    @kernel state(s, told) = begin
        value = told(c > 0 ? s : -s, s)
    end
    state, v -> (c = v)
end
# The argument with an equation of its own, for which `hints` can have an example. A procedure takes an equation whose
# result has one concrete type, which this one has through the declared type of the variable.
function boxed_named()
    local c::Float64 = 2.0
    @kernel state(s, told) = begin
        a = 2 * c
        value = told(a, s)
    end
    state, v -> (c = v)
end
# An equation that no result needs reads the variable.
function boxed_unused()
    c = 2.0
    @kernel state(s, told) = begin
        unused = 2 * c
        value = told(s, s)
    end
    state, v -> (c = v)
end
# A kernel in the place of the function that the method is given.
@kernel told_kernel(a, b) = begin
    sum = a + b
end
function boxed_snapshot_name()
    c = 2.0
    c_now = c
    @kernel state(s, told) = begin
        value = told(2 * c_now, s)
    end
    c = 10.0
    state, v -> (c = v)
end
function boxed_snapshot_branch()
    c = 2.0
    c_now = c
    @kernel state(s, told) = begin
        value = told(c_now > 0 ? s : -s, s)
    end
    c = -1.0
    state, v -> (c = v)
end
function boxed_size_plain()
    n = 2
    @kernel state(s) = begin
        v = zeros(n)
        value = sum(v) + s
    end
    state, k -> (n = k)
end
function boxed_index_plain()
    idx = 1
    @kernel state(s, rows) = begin
        v = rows[idx]
        value = sum(v) + s
    end
    state, k -> (idx = k)
end
function boxed_shadowed_input()
    c = 2.0
    @kernel state(s, c, told) = begin
        value = told(2 * c, s)
    end
    c = 10.0
    state, v -> (c = v)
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

@testset "Reassigned captures around a kernel" begin
    B = BoundCallArguments
    told_fn = (a, b) -> a + b
    # An argument of a bound call reads such a variable when the method runs, as the equation does. Each case has the value
    # of the variable at the build and one after it, and what the argument is then. `calls` counts the calls of `told`.
    calls = Ref(0)
    told = (a, b) -> (calls[] += 1; told_fn(a, b))
    turned(c, s) = c > 0 ? s : -s
    for (mk, built, later, argument, hints) in (
            (B.boxed_branch, 2.0, -1.0, turned, (; value=0.0)),
            (B.boxed_typed, 2.0, -1.0, turned, (; value=0.0)),
            (B.boxed_before_build, -1.0, 2.0, turned, (; value=0.0)),
            (B.boxed_named, 2.0, 10.0, (c, s) -> 2c, (; a=0.0, value=0.0)))
        state, assign! = mk()
        method = compile_state_transition(state, B.keep_s!, (; s=1.5); bindings=(; told), hints, outputs=(:s,))
        native = prepare_julia(method)
        procedure = resolved_procedure(method).procedure
        routes = (() -> run!(method; s=1.5).s, () -> transition!(native; s=1.5).s,
            () -> ReactiveKernels.Procedures.interpret(procedure, 1.5; externals=(; told)))
        for route in routes
            calls[] = 0
            @test route() === argument(built, 1.5) + 1.5
            @test calls[] == 1
        end
        for c in (later, built)
            assign!(c)
            for route in routes
                @test route() === argument(c, 1.5) + 1.5
            end
        end
        # A printed program could only hold the value of now, so none is written, and the refusal names the variable.
        err = try
            jax_source(method)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("reads `c`, which gets more than one value around the kernel", err.msg)
        @test occursin("the JAX module could only hold the value that it has now", err.msg)
        @test occursin("`c_now = c`", err.msg)
    end
    # A variable without a value stops the run that reads it, and the method runs once it has one.
    state, assign! = B.boxed_unassigned()
    method = compile_state_transition(state, B.keep_s!, (; s=1.5);
        bindings=(; told), hints=(; value=0.0), outputs=(:s,))
    native = prepare_julia(method)
    @test_throws UndefVarError run!(method; s=1.5)
    @test_throws UndefVarError transition!(native; s=1.5)
    assign!(-3.0)
    @test run!(method; s=1.5) == transition!(native; s=1.5) == (; s=0.0)
    # Such a variable gives no shape, and `ifelse` has none without that of its condition, where `c > 0 ? s : -s` has the
    # shape of its arms. An argument has no name for `hints`, so the refusal says how it gets one.
    for (mk, own) in ((B.boxed_mul, "a = 2c"), (B.boxed_ifelse, "a = ifelse(c > 0, s, -s)"))
        refusal = try
            compile_state_transition(first(mk()), B.keep_s!, (; s=1.0);
                bindings=(; told), hints=(; value=0.0), outputs=(:s,))
            nothing
        catch e
            e
        end
        @test refusal isa ArgumentError
        @test occursin("It reads `c`, which gets more than one value around the kernel", refusal.msg)
        @test occursin("as in `$own`", refusal.msg)
        @test occursin("`hints=(; a=0.0)`", refusal.msg)
        @test occursin("`c_now = c`", refusal.msg)
    end
    # An equation that no result needs stops no printer.
    unused = compile_state_transition(first(B.boxed_unused()), B.keep_s!, (; s=1.5);
        bindings=(; told), hints=(; value=0.0), outputs=(:s,))
    @test occursin("def transition", jax_source(unused))
    # C++ takes a kernel in the place of `told`.
    portable = compile_state_transition(first(B.boxed_branch()), B.keep_s!, (; s=1.5);
        bindings=(; told=B.told_kernel), outputs=(:s,))
    for emit in (cpp_source, cpp_header)
        err = try
            emit(portable)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("reads `c`, which gets more than one value around the kernel", err.msg)
        @test occursin("the C++ function could only hold", err.msg)
    end

    # A plain equation without a bound call does the same.
    plain_state, set_c! = B.boxed_plain()
    plain = compile_state_transition(plain_state, B.keep_s!, (; s=1.0);
        hints=(; value=0.0), outputs=(:s,))
    plain_native = prepare_julia(plain)
    @test run!(plain; s=1.0) == (; s=5.0)
    @test transition!(plain_native; s=1.0) == (; s=5.0)
    set_c!(10.0)
    @test run!(plain; s=1.0) == (; s=21.0)
    @test transition!(plain_native; s=1.0) == (; s=21.0)

    # Binding a non-reassigned snapshot (`c_now = c`) before the kernel builds
    # and runs through the interpreter, compiled Julia, resolved procedure, and JAX.
    snap_state, _ = B.boxed_snapshot_name()
    snap = compile_state_transition(snap_state, B.keep_s!, (; s=1.0);
        bindings=(; told=told_fn), hints=(; value=0.0), outputs=(:s,))
    @test run!(snap; s=1.0) == (; s=5.0)
    @test transition!(prepare_julia(snap); s=1.0) == (; s=5.0)
    @test ReactiveKernels.Procedures.interpret(resolved_procedure(snap).procedure, 1.0;
        externals=(; told=told_fn)) == 5.0
    @test !isempty(jax_source(snap))

    snap_branch_state, _ = B.boxed_snapshot_branch()
    snap_branch = compile_state_transition(snap_branch_state, B.keep_s!, (; s=1.0);
        bindings=(; told=told_fn), hints=(; value=0.0), outputs=(:s,))
    @test run!(snap_branch; s=1.0) == (; s=2.0)
    @test transition!(prepare_julia(snap_branch); s=1.0) == (; s=2.0)
    @test !isempty(jax_source(snap_branch))

    # A recipe input of the same name as a boxed outer local is not refused.
    shadow_state, _ = B.boxed_shadowed_input()
    shadow = compile_state_transition(shadow_state, B.keep_s!, (; s=1.0, c=3.0);
        bindings=(; told=told_fn), hints=(; value=0.0), outputs=(:s,))
    @test run!(shadow; s=1.0, c=3.0) == (; s=7.0)

    # Plain equations using a boxed local as an array size or heterogeneous tuple
    # index must not fix their layout to its build-time value.
    size_state, _ = B.boxed_size_plain()
    @test_throws ArgumentError compile_state_transition(size_state, B.keep_s!, (; s=1.0);
        outputs=(:s,))
    index_state, _ = B.boxed_index_plain()
    @test_throws ArgumentError compile_state_transition(index_state, B.keep_s!,
        (; s=1.0, rows=(zeros(2), zeros(3))); outputs=(:s,))
end
