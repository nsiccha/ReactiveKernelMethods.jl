# `if only_saves_work(c) ... end` in a method: the author's word that the
# statements change no result where `c` is false. What the front end accepts,
# what the scheduled program holds, and what each target does with it. The
# claims that the package's own texts make are checked in `claims_samplers.jl`.
using Test
using ReactiveKernelMethods
import ReactiveKernelsJAX
import ReactiveKernels

module OnlySavesWork
using ReactiveKernelMethods: @kernel, only_saves_work
@kernel sums(a, b, n) = begin
    # `b * n` is zero where `n` is, so the statement only saves work.
    holds!() = begin
        if only_saves_work(n > 0)
            a += b * n
        end
    end
    # A false claim: where `n` is zero the statement adds `b`.
    fails!() = begin
        if only_saves_work(n > 0)
            a += b
        end
    end
    # The statement of `holds!` under an ordinary `if`.
    plain!() = begin
        if n > 0
            a += b * n
        end
    end
    # The name written with its module.
    qualified!() = begin
        if ReactiveKernelMethods.only_saves_work(n > 0)
            a += b * n
        end
    end
    # The condition is a field, and an ordinary `if` tests the same field.
    field!() = begin
        positive = n > 0
        if only_saves_work(positive)
            a += b * n
        end
        if positive
            a += 1
        end
    end
end
# `doubled` is computed by a kernel that no target sees into, as a model is.
@kernel modelled(a, b, n) = begin
    doubled = model(b)
    # The guarded statement is the only reader of `doubled`, so the call of
    # the model stands under the guard.
    guarded!() = begin
        if only_saves_work(n > 0)
            a += doubled * n
        end
    end
    nested!() = begin
        if only_saves_work(n > 0)
            if only_saves_work(n > 1)
                a += doubled * n * (n - 1)
            end
        end
    end
    plain!() = begin
        if n > 0
            a += doubled * n
        end
    end
end
# At the first join x is current on just one path. The scheduler copies
# the later conditional reads into both arms, then copies the last one again.
@kernel copied(a, b, c, n, m, take) = begin
    x = model(b)
    y = other(c)
    guarded!() = begin
        if only_saves_work(n != 0)
            a += (x + y) * n
        end
        if only_saves_work(m != 0)
            a += x * m
        end
        if take
            a += x
        end
    end
end
# The guarded statement calls no kernel and reads no value of the model. It
# writes what the model's value depends on: run at every pass, it would make
# `doubled` stale at every pass, and each next read would call the model.
@kernel moved(a, b, n) = begin
    doubled = model(b)
    guarded!() = begin
        for i in 1:3
            a += doubled
            if only_saves_work(n > 0)
                b += n          # `b + 0` where `n` is zero: no result changes
            end
        end
    end
    plain!() = begin
        for i in 1:3
            a += doubled
            if n > 0
                b += n
            end
        end
    end
end
end

module ClosedGuardModel
using ReactiveKernels: @kernel
@kernel twice(x) = begin
    result = 2x
end
@kernel triple(x) = begin
    result = 3x
end
end

@testset "only_saves_work" begin
    R, S = ReactiveKernelMethods, OnlySavesWork
    build(update, n) = compile_state_transition(S.sums, update, (; a=1.0, b=0.5, n); outputs=(:a,))
    entry(s) = Tuple(s.inputs[k] for k in s.program.inputs)
    model_binding = (; model=PureKernel(ClosedGuardModel.twice; have=(:x,), want=:result))
    kernel_branches(s; kwargs...) = count("jax.lax.cond(",
        string(ReactiveKernels.jax_source(resolved_kernel(s; kwargs...); want=:result)))
    guards(s) = [q.name for q in s.method.graph.quantities if R._is_guard(q.name)]
    function branches(s)
        found = 0
        R._each_instruction(i -> i isa R.ResolvedIf && (found += 1), s.program.body)
        found
    end

    @testset "the form" begin
        @test only_saves_work(true) && !only_saves_work(false)      # in ordinary Julia it is its argument
        # One binding of the name: ReactiveKernels', which this package exports too.
        @test only_saves_work === ReactiveKernels.only_saves_work
        refused(x) = try
            R._check_guards(x)
            ""
        catch e
            sprint(showerror, e)
        end
        @test refused(:(if only_saves_work(h > 0); a = f(a); end)) == ""
        @test refused(:(while go; if only_saves_work(h > 0); if only_saves_work(k); a = 1; end; end; end)) == ""
        # A macro in front leaves it a statement, and so does the end of an arm whose `if` nothing reads.
        @test refused(:(@inbounds if only_saves_work(h > 0); a = 1; end)) == ""
        @test refused(:(if c; b = 1; if only_saves_work(h > 0); a = 1; end; else; b = 2; end)) == ""
        @test refused(:(for i in 1:n; let k = i; if only_saves_work(h > 0); a = k; end; end; end)) == ""
        for (text, what) in (
                :(if only_saves_work(h > 0); a = 1; else; a = 2; end) => "with an `else`",
                :(if c; a = 1; elseif only_saves_work(h > 0); a = 2; end) => "outside the condition of an `if`",
                :(a = only_saves_work(h > 0)) => "outside the condition of an `if`",
                :(only_saves_work(h > 0) && (a = 1)) => "outside the condition of an `if`",
                :(while only_saves_work(go); a = 1; end) => "outside the condition of an `if`",
                :(if only_saves_work(h > 0); return a; end) => "`return`, `break` or `continue` under",
                :(y = if only_saves_work(h > 0); a = 1; end) => "the value of an `if only_saves_work(c) ... end`",
                :(f(if only_saves_work(h > 0); a = 1; end)) => "the value of an `if only_saves_work(c) ... end`",
                # The value of a block is its last expression, and that of an `if` the value of its arms.
                :(y = begin; b = 1; if only_saves_work(h > 0); a = 1; end; end) => "the value of an `if only_saves_work(c) ... end`",
                :(y = if c; if only_saves_work(h > 0); a = 1; end; else; b; end) => "the value of an `if only_saves_work(c) ... end`",
                :(y = @inbounds if only_saves_work(h > 0); a = 1; end) => "the value of an `if only_saves_work(c) ... end`",
                :(if only_saves_work(h > 0, c); a = 1; end) => "with other than one condition")
            message = refused(text)
            @test occursin(what, message)
            # Every refusal names the form and the function that tests the claim.
            @test occursin("if only_saves_work(c) ... end", message) && occursin("check_only_saves_work", message)
        end
        # A text is read by name, so no routine can have the name of the mark.
        @test_throws r"`only_saves_work` as the name of a routine.*give the routine another name" macroexpand(S,
            :(@kernel named(a, n) = begin
                only_saves_work(c) = c
                step!() = begin
                    a += n
                end
            end))
    end

    @testset "the program shows the guard, and the checker holds its one reader" begin
        s = build(:holds!, 3)
        guard = only(guards(s))
        @test guard === Symbol("#only_saves_work1")
        @test isempty(guards(build(:plain!, 3)))
        @test check_program(s.program) === s.program
        line = only(l for l in split(program_text(s.program), '\n') if occursin("only_saves_work:", l))
        @test startswith(strip(line), "if ") && occursin("runs `then` always", line)
        @test occursin("only_saves_work:", method_text(s.method))
        # A condition that is a field gets a quantity of its own all the same,
        # and the ordinary `if` on that field stays an ordinary branch.
        f = build(:field!, 3)
        @test length(guards(f)) == 1 && R._count_guards(f.program) == 1 && branches(f) == 2
        @test R._count_guards(R._run_guarded(f.program)) == 0 && check_program(R._run_guarded(f.program)) isa R.ResolvedMethod
        # Anything else that reads the condition of a guard is a fault: a
        # target that runs the guarded statements always drops its equation.
        read_twice = R.ResolvedSequence(R.ResolvedInstruction[s.program.body.instructions;
            R.ResolvedPublish((:a,), (guard,))])
        broken = R.ResolvedMethod(s.program.graph, s.program.inputs, s.program.outputs, read_twice)
        @test :guard_read in [p.rule for p in R._program_problems(broken)]
        @test_throws ProgramCheckError check_program(broken)
        # A caller that asks for the condition itself gets it: its equation stays.
        asked = R.ResolvedMethod(s.program.graph, s.program.inputs, (s.program.outputs..., guard), s.program.body)
        @test R._count_guards(R._run_guarded(asked)) == 0
        @test run_resolved(R._run_guarded(asked), entry(s)...) == (2.5, true)
    end

    @testset "what each target does, and the check of the claim" begin
        # update, n, the value where the guard is tested, the value where its statements run always
        for (update, n, tested, always) in ((:holds!, 0, 1.0, 1.0), (:holds!, 3, 2.5, 2.5),
                (:fails!, 0, 1.0, 1.5), (:fails!, 3, 1.5, 1.5), (:field!, 0, 1.0, 1.0), (:field!, 3, 3.5, 3.5),
                (:qualified!, 0, 1.0, 1.0), (:qualified!, 3, 2.5, 2.5))
            s = build(update, n)
            @test run!(s).a == tested                           # the interpreter tests the guard,
            @test transition!(prepare_julia(s)).a == tested     # and so does compiled Julia
            @test only(run_resolved(R._run_guarded(s.program), entry(s)...)) == always
            @test check_only_saves_work(s.program, entry(s)...) ==
                (; guards=1, skipped=Int(n == 0), differ=tested == always ? Symbol[] : [:a])
        end
        # Emitted JAX has no branch for a guard and one for an ordinary `if`.
        @test count("jax.lax.cond(", jax_source(build(:holds!, 3))) == 0
        @test count("jax.lax.cond(", jax_source(build(:plain!, 3))) == 1
        @test !occursin("only_saves_work", jax_source(build(:holds!, 3)))
        # A false claim distinguishes the two paths. The closed kernel keeps
        # the test for native execution and the mark for its JAX printer.
        for n in (0, 3)
            s = build(:fails!, n)
            result = ReactiveKernels.prepare(resolved_kernel(s); want=:result)(entry(s)...)
            @test (result isa NamedTuple ? only(values(result)) : result) == (n == 0 ? 1.0 : 1.5)
            @test kernel_branches(s) == 0
            # A procedure can be cut. It still gets the first arm alone.
            @test !any(i -> i isa ReactiveKernels.Procedures.If, resolved_procedure(s).procedure.body)
        end
        @test kernel_branches(build(:plain!, 3)) == 1
        @test kernel_branches(build(:field!, 3)) == 1
        # A program without a guard is not run.
        @test check_only_saves_work(build(:plain!, 0).program) == (; guards=0, skipped=0, differ=Symbol[])
    end

    @testset "a guard around a call of the model stays a branch that every target tests" begin
        calls = Ref(0)
        model = BlackBoxKernel(:model; native=NativeBinding(x -> (calls[] += 1; 2x)))
        modelled(update, n) = compile_state_transition(S.modelled, update, (; a=1.0, b=0.5, n);
            outputs=(:a,), bindings=(; model), hints=(; doubled=1.0))
        called(f) = (calls[] = 0; f(); calls[])
        s = modelled(:guarded!, 0)
        always = R._run_guarded(s.program)                  # what emitted JAX and the open procedure get
        @test R._count_guards(s.program) == 1 == R._count_guards(always)
        @test check_program(always) === always              # the guard's condition is still computed for its branch
        @test R._count_guards(R._run_guarded(s.program; every=true)) == 0
        @test called(() -> @test run!(s).a == 1.0) == 0
        @test called(() -> @test transition!(prepare_julia(s)).a == 1.0) == 0
        @test called(() -> @test only(run_resolved(always, entry(s)...)) == 1.0) == 0
        # The check of the claim runs the statements always all the same: the claim is the author's.
        @test called(() -> @test check_only_saves_work(s.program, entry(s)...) == (; guards=1, skipped=1, differ=Symbol[])) == 1
        line = only(l for l in split(program_text(s.program), '\n') if occursin("only_saves_work:", l))
        @test occursin("every target tests it", line)
        @test occursin("only_saves_work: skipping `then` only saves work", method_text(s.method))   # a method says the claim only
        # Emitted JAX has the branch of an ordinary `if` there.
        branches_of(update) = count("jax.lax.cond(", jax_source(modelled(update, 3)))
        @test branches_of(:guarded!) == branches_of(:plain!) > 0
        # Closing the model over a pure kernel must keep the test, including
        # both tests when the call is nested under a second guard.
        @test kernel_branches(s; bindings=model_binding) == 1
        @test kernel_branches(modelled(:nested!, 0); bindings=model_binding) == 2
        # The module of a method (`jax_source(method)`) computes a quantity where it is
        # read, so there the read of `doubled` is the call. It follows the same two rules.
        lazy(s) = count("jax.lax.cond(", jax_source(s.method))
        @test lazy(build(:holds!, 3)) < lazy(build(:plain!, 3))
        @test lazy(modelled(:guarded!, 3)) == lazy(modelled(:plain!, 3))
        t = modelled(:guarded!, 3)
        @test called(() -> @test transition!(prepare_julia(t)).a == 4.0) == 1
    end

    @testset "a copied conditional read cannot hide a second model call" begin
        P = ReactiveKernels.Procedures
        s = compile_state_transition(S.copied, :guarded!, (; a=1, b=2, c=3, n=0, m=1, take=true);
            outputs=(:a,), bindings=(; model=BlackBoxKernel(:model; native=NativeBinding(x -> 2x)),
                other=BlackBoxKernel(:other; native=NativeBinding(x -> 3x))), hints=(; x=0, y=0))
        bindings = (; model_binding..., other=PureKernel(ClosedGuardModel.triple; have=(:x,), want=:result))
        # Raw counts are two against two. Unfolding the second guard leaves
        # only one call of model in the false arm and makes the first test necessary.
        outer = only(i for i in s.program.body.instructions if R._guards(i))
        @test R._stays_tested(s.program.graph, outer)
        closed = R._resolved_procedure(:resolved_kernel, s.program, s.prototypes;
            bindings, outputs=s.outputs, output_names=(:a,), name=:method_kernel, hints=false, open=false)
        branch = only(i for i in closed.procedure.body if i isa P.If && i.condition === closed.names[outer.condition])
        @test isnothing(branch.mark)
        # JAX must evaluate other(c) only under this particular predicate.
        computes_y(i) = i isa P.Call && closed.names[:y] in i.outputs
        @test any(computes_y, branch.yes)
        @test !any(computes_y, branch.no)
        @test !any(computes_y, closed.procedure.body)
        result = ReactiveKernels.prepare(resolved_kernel(s; bindings); want=:result)(entry(s)...)
        @test (result isa NamedTuple ? only(values(result)) : result) == 9
    end

    @testset "so does a guard whose statements make the model's value stale" begin
        calls = Ref(0)
        model = BlackBoxKernel(:model; native=NativeBinding(x -> (calls[] += 1; 2x)))
        moved(update, n) = compile_state_transition(S.moved, update, (; a=1.0, b=0.5, n);
            outputs=(:a, :b), bindings=(; model), hints=(; doubled=1.0))
        called(f) = (calls[] = 0; f(); calls[])
        # Where `n` is zero `b` stays, so the three reads of `doubled` are one call of the model.
        s = moved(:guarded!, 0)
        always = R._run_guarded(s.program)                  # what emitted JAX and the open procedure get
        @test R._count_guards(s.program) > 0 && R._count_guards(always) == R._count_guards(s.program)
        # A record copy gives the flag of its destination the flag of its source, which may be
        # false. Onto the flag of a value of the model that counts as a call, as clearing it does.
        graph = s.program.graph
        current = Symbol("#current#", graph.index[:doubled], "#doubled")
        @test R._flag_quantity(graph.quantities, current) === :doubled
        @test R._opaque_calls(graph, R.ResolvedPublish((current,), (current,))) == 1
        @test R._opaque_calls(graph, R.ResolvedConst(current, false)) == 1
        @test R._opaque_calls(graph, R.ResolvedConst(current, true)) == 0
        @test R._opaque_calls(graph, R.ResolvedPublish((:a,), (:b,))) == 0
        @test called(() -> @test values(run!(s)) == (4.0, 0.5)) == 1
        @test called(() -> @test values(transition!(prepare_julia(s))) == (4.0, 0.5)) == 1
        @test called(() -> @test run_resolved(always, entry(s)...) == (4.0, 0.5)) == 1
        # Run always, the statement costs a call at every pass. The check of the claim does that.
        @test called(() -> @test run_resolved(R._run_guarded(s.program; every=true), entry(s)...) == (4.0, 0.5)) == 3
        @test check_only_saves_work(s.program, entry(s)...).differ == Symbol[]
        @test check_only_saves_work(s.program, entry(s)...).skipped == 3
        # The text has one marked line for each guard, and each says that.
        marked = [l for l in split(program_text(s.program), '\n') if occursin("only_saves_work:", l)]
        @test length(marked) == R._count_guards(s.program)
        @test all(l -> occursin("every target tests it", l), marked)
        # Where `n` is positive the model is called at every pass, on every target.
        t = moved(:guarded!, 2)
        @test called(() -> @test values(run!(t)) == (16.0, 6.5)) == 3
        @test called(() -> @test run_resolved(R._run_guarded(t.program), entry(t)...) == (16.0, 6.5)) == 3
        # Emitted JAX, and the module of a method, have the branches of an ordinary `if` there.
        @test kernel_branches(s; bindings=model_binding) ==
            kernel_branches(moved(:plain!, 0); bindings=model_binding) > 0
        @test count("jax.lax.cond(", jax_source(moved(:guarded!, 2))) == count("jax.lax.cond(", jax_source(moved(:plain!, 2))) > 0
        @test count("jax.lax.cond(", jax_source(t.method)) == count("jax.lax.cond(", jax_source(moved(:plain!, 2).method)) > 0
    end
end
