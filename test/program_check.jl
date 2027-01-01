# The kernels of this file are opaque and it has no `@kernel`, so that it runs in the stand-in too
# (`test/standin/run.jl`). What the checker says of a pure kernel's results is in `test/resolved_procedure.jl`.
using Test
using Random: Xoshiro
using ReactiveKernelMethods

include("program_form_fixture.jl")

@testset "checker of scheduled programs" begin
    R = ReactiveKernelMethods
    # Every list of faults that this file reads is also the list of the rule
    # before 0.1.94, which kept paths apart by every Boolean they fix and every
    # quantity that is current (`all_facts`): following as one the paths that
    # nothing can tell apart any more loses no fault and adds none.
    function problems(program; kw...)
        found = R._program_problems(program; kw...)
        @test found == R._program_problems(program; all_facts=true, kw...)
        found
    end
    rules(program; kw...) = sort!(unique!(Symbol[p.rule for p in problems(program; kw...)]))
    problem(program, rule; kw...) = only(p for p in problems(program; kw...) if p.rule === rule)

    @testset "the program with every kind of instruction passes" begin
        program = program_form_fixture()
        @test check_program(program) === program
        @test check_program(program; readonly=(:n, :go)) === program
        @test isempty(problems(program))
    end

    # Each mutation below is refused, and the fault names the quantity and the instruction.
    @testset "an instruction is dropped" begin
        # Without the last `compute double`, the copy reads a stale value after a positive count.
        broken = program_form_fixture(finish=R.ResolvedSequence())
        p = problem(broken, :read_unavailable)
        @test p.quantity === :double
        @test p.at == "program[7].then[1]"
        @test p.instruction == "copy (x, spare) = (double, x)"
        @test occursin("`double`", p.message) && occursin("stale", p.message)
        # The loop still says that it gives `double` to the code after it.
        @test problem(broken, :merged_not_written).quantity === :double
        err = try
            check_program(broken)
        catch caught
            caught
        end
        @test err isa ProgramCheckError
        @test err.problems == problems(broken)
        text = sprint(showerror, err)
        @test occursin("2 faults", text)
        @test occursin("at program[7].then[1], `copy (x, spare) = (double, x)`: copies `double`", text)
    end

    @testset "a fault names a quantity as the printed form does" begin
        # As the compiler names the local `total` of an update method `step!`.
        total = Symbol("#step!_3_total")
        graph = MethodGraph([Quantity(:x), Quantity(total), Quantity(:double, (total,), program_form_kernel(:twice, x -> 2x))])
        broken = R.ResolvedMethod(graph, (:x,), (:double,), R.ResolvedSequence(R.ResolvedCompute(:double)))
        @test occursin("compute double = twice(total)", program_text(broken))
        p = problem(broken, :read_unavailable)
        @test p.quantity === total
        @test p.instruction == "compute double = twice(total)"
        @test occursin("reads `total`, which is not available", p.message)
    end

    @testset "two instructions are swapped" begin
        # The loop adds to `total` before `set total = 0` has run.
        broken = program_form_fixture(order=(:reserve, :repeat, :start, :double, :peel, :while, :if))
        @test rules(broken) == [:read_unavailable]
        p = problem(broken, :read_unavailable)
        @test (p.quantity, p.at, p.instruction) == (:total, "program[2].body[1]", "update total = add(total, i)")
        @test occursin("it has no value there", p.message)
    end

    @testset "a branch is removed" begin
        # With `go` false, nothing gives `spare` a value.
        broken = program_form_fixture(no=R.ResolvedSequence())
        @test rules(broken) == [:output_unavailable]
        p = problem(broken, :output_unavailable)
        @test (p.quantity, p.at) == (:spare, "the end of the program")
        @test occursin("only a reserved layout", p.message)
    end

    @testset "a condition or a count is tested before it is produced" begin
        broken = program_form_fixture(test=R.ResolvedSequence())
        p = problem(broken, :condition_unavailable)
        @test (p.quantity, p.at, p.instruction) == (:more, "program[6]", "while more")
        @test problem(broken, :carried_not_written).quantity === :more
        broken = program_form_fixture(inputs=(:x, :go))
        p = problem(broken, :count_unavailable)
        @test (p.quantity, p.at, p.instruction) == (:n, "program[4]", "repeat n times, i = 1, 2, ...")
        # `go` is tested by the last instruction.
        broken = program_form_fixture(inputs=(:x, :n))
        p = problem(broken, :condition_unavailable)
        @test (p.quantity, p.at, p.instruction) == (:go, "program[7]", "if go")
    end

    @testset "a name the graph does not have, and a stored quantity that is computed" begin
        broken = program_form_fixture(double=R.ResolvedCompute(:nope))
        @test rules(broken) == [:unknown_quantity]
        p = problem(broken, :unknown_quantity)
        @test (p.quantity, p.at) == (:nope, "program[3]")
        @test rules(program_form_fixture(outputs=(:total, :nope))) == [:unknown_quantity]
        @test rules(program_form_fixture(inputs=(:x, :n, :go, :nope))) == [:unknown_quantity]
        broken = program_form_fixture(double=R.ResolvedCompute(:x))
        p = problem(broken, :no_equation)
        @test (p.quantity, p.at) == (:x, "program[3]")
    end

    @testset "a placeholder" begin
        # `total` has no value yet where `spare` takes its layout from it.
        broken = program_form_fixture(reserve=R.ResolvedPlaceholder(:spare, :total))
        @test rules(broken) == [:like_unavailable]
        p = problem(broken, :like_unavailable)
        @test (p.quantity, p.at, p.instruction) == (:total, "program[1]", "reserve spare like total")
        # After the branch, `spare` holds a value that emitted code would replace.
        broken = program_form_fixture(order=(:start, :double, :repeat, :peel, :while, :if, :reserve))
        @test rules(broken) == [:output_unavailable, :reserve_overwrites]
        @test problem(broken, :reserve_overwrites).quantity === :spare
    end

    @testset "an input declared read-only" begin
        program = program_form_fixture()
        found = [p for p in problems(program; readonly=(:x,)) if p.rule === :writes_readonly]
        @test Set(p.at for p in found) == Set(["program[5].first[1]", "program[5].body[1]", "program[7].then[1]"])
        @test all(p -> p.quantity === :x, found)
        @test_throws ProgramCheckError check_program(program; readonly=(:x,))
        # Only an input can be declared read-only.
        @test :readonly_not_input in rules(program; readonly=(:total,))
    end

    @testset "an instruction of the wrong shape" begin
        slice = R.ResolvedCall((:spare,), R._ReadSlice{1}(1), (:x, :n, :go))
        @test :malformed in rules(program_form_fixture(no=R.ResolvedSequence(slice)))
        uneven = R.ResolvedPublish((:x, :spare), (:x,))
        @test :malformed in rules(program_form_fixture(no=R.ResolvedSequence(uneven)))
    end

    @testset "a slice is one array: one quantity takes it, and two do not" begin
        slice(places) = R.ResolvedSequence(R.ResolvedCall(places, R._ReadSlice{1}(1), (:x, :n)))
        @test isempty(rules(program_form_fixture(no=slice((:spare,)))))
        @test :malformed in rules(program_form_fixture(no=slice((:x, :spare))))
    end

    @testset "a value that only some paths set is read where a flag says it is there" begin
        graph = MethodGraph(Quantity.([:go, :done, :value, :out]))
        function program(; set_value=true)
            taken = R.ResolvedInstruction[R.ResolvedConst(:done, true)]
            set_value && push!(taken, R.ResolvedConst(:value, 1))
            R.ResolvedMethod(graph, (:go,), (:out,), R.ResolvedSequence(
                R.ResolvedConst(:done, false),
                R.ResolvedIf(:go, R.ResolvedSequence(taken), R.ResolvedSequence(), (:done, :value)),
                R.ResolvedIf(:done, R.ResolvedSequence(R.ResolvedPublish((:out,), (:value,))),
                    R.ResolvedSequence(R.ResolvedConst(:out, 0)), (:out,))))
        end
        # `value` exists exactly where `done` is true, and only that arm reads it.
        @test isempty(problems(program()))
        @test run_resolved(program(), true) == (1,)
        @test run_resolved(program(), false) == (0,)
        broken = program(set_value=false)
        p = problem(broken, :read_unavailable)
        @test (p.quantity, p.at, p.instruction) == (:value, "program[3].then[1]", "copy out = value")
        @test :merged_not_written in rules(broken)
    end

    @testset "paths that nothing can tell apart any more are followed as one" begin
        # Twelve branches in a row. Each fixes its condition in both arms and
        # sets a value in one of them. Nothing tests a condition again and
        # nothing reads a value, so one group of paths is left after each
        # branch. The rule before 0.1.94 followed two groups after the first
        # branch, four after the second and eight after the third.
        go(k) = Symbol(:go, k)
        value(k) = Symbol(:value, k)
        graph = MethodGraph(Quantity.([[go(k) for k in 1:12]; [value(k) for k in 1:12]; :out]))
        branch(k) = R.ResolvedIf(go(k), R.ResolvedSequence(R.ResolvedConst(value(k), 1)), R.ResolvedSequence(), (value(k),))
        program(last) = R.ResolvedMethod(graph, Tuple(go(k) for k in 1:12), (:out,),
            R.ResolvedSequence(map(branch, 1:12)..., last))
        plain = program(R.ResolvedConst(:out, 0))
        @test check_program(plain; limit=4) === plain
        @test_throws "check_program stopped at program[3]" R._program_problems(plain; limit=4, all_facts=true)
        @test isempty(problems(plain))
        # A value that is read after the branches keeps its two paths apart up
        # to the read, and reading it where its branch did not set it is found.
        reads = program(R.ResolvedPublish((:out,), (value(5),)))
        p = only(R._program_problems(reads; limit=4))
        @test (p.rule, p.quantity, p.at) == (:read_unavailable, value(5), "program[13]")
        @test problems(reads) == [p]
        # Where the same condition is tested again, its arm has the value.
        again(k) = R.ResolvedIf(go(5), R.ResolvedSequence(R.ResolvedPublish((:out,), (value(k),))),
            R.ResolvedSequence(R.ResolvedConst(:out, 0)), (:out,))
        guarded = program(again(5))
        @test check_program(guarded; limit=4) === guarded
        # Another branch's value is not there on every path into that arm.
        p = only(R._program_problems(program(again(6)); limit=4))
        @test (p.rule, p.quantity, p.at) == (:read_unavailable, value(6), "program[13].then[1]")
        @test problems(program(again(6))) == [p]
        # The limit still stops the check where that many groups can be told
        # apart: four values are read at the end.
        four = R.ResolvedMethod(graph, Tuple(go(k) for k in 1:12), (value(1), value(2), value(3), value(4)),
            R.ResolvedSequence(map(branch, 1:12)...))
        @test_throws "check_program stopped at program[3]" check_program(four; limit=4)
    end

    @testset "strict: a quantity that is current is computed again" begin
        @test check_program(program_form_fixture(); strict=true) isa R.ResolvedMethod
        twice = program_form_fixture(order=(:reserve, :start, :double, :double, :repeat, :peel, :while, :if))
        @test check_program(twice) === twice
        found = only(problems(twice; strict=true))
        @test (found.rule, found.quantity, found.at) == (:computes_current, :double, "program[4]")
        @test found.instruction == "compute double = twice(x)"
        @test_throws ProgramCheckError check_program(twice; strict=true)
    end

    @testset "what the scheduler makes of a method, with run-time cache flags" begin
        kernel = program_form_kernel
        computed = Ref(0)
        graph = MethodGraph([Quantity(:x), Quantity(:n), Quantity(:i), Quantity(:change), Quantity(:read),
            Quantity(:a, (:x,), kernel(:a, x -> x + 1)),
            Quantity(:b, (:a,), kernel(:b, a -> (computed[] += 1; 2a)))])
        inputs = (:x, :n, :i, :change)
        # A trip that reads `b` first and may then change `x`, with `b` read
        # after the loop: whether `b` is current at the head of a trip depends
        # on `change`. Up to 0.1.95 the scheduler kept a flag for it. Every
        # path from the head reads `b` before `x` changes, so `b` is now
        # computed before the loop and at the end of a trip that changed `x`:
        # no flag, and `b` is computed as often as `run!` computes it.
        early = MethodSpec(graph, Repeat(:n,
            Sequence(Materialize(:b), Choose(:change, SetValue(:x, 3.0), Sequence())); index=:i))
        unflagged = resolve_method(early; valid=inputs, outputs=(:b,), cache_mode=:auto)
        @test isempty(unflagged.cache_flags)
        @test check_program(unflagged; strict=true) === unflagged
        for (n, change, value, evaluations) in ((2, true, 8.0, 3), (2, false, 4.0, 1), (0, true, 4.0, 1))
            computed[] = 0
            @test run_resolved(unflagged, 1.0, n, 0, change) == (value,)
            @test (n, change, computed[]) == (n, change, evaluations)
            state = MethodState(graph, Any[nothing for _ in graph.quantities], falses(length(graph.quantities)))
            assign!(state, inputs, (1.0, n, 0, change))
            computed[] = 0
            run!(state, early)
            @test read!(state, :b) == value
            @test (n, change, computed[]) == (n, change, evaluations)
        end
        # A trip that reads `b` in one arm of a branch only is left to a flag:
        # a path from the head of a trip can change `x` before it has read
        # `b`, so no place before the loop or at the end of a trip computes
        # `b` without a computation that the method does not make.
        asked = (inputs..., :read)
        method = MethodSpec(graph, Repeat(:n, Sequence(Choose(:read, Materialize(:b), Sequence()),
            Choose(:change, SetValue(:x, 3.0), Sequence())); index=:i))
        program = resolve_method(method; valid=asked, outputs=(:b,), cache_mode=:auto)
        flags = Dict(quantity => flag for (flag, quantity) in R._program_flags(program))
        @test haskey(flags, :b)
        @test check_program(program) === program
        @test check_program(program; strict=true) === program
        @test run_resolved(program, 1.0, 2, 0, true, true) == (8.0,)
        @test run_resolved(program, 1.0, 2, 0, false, true) == (4.0,)
        @test run_resolved(program, 1.0, 2, 0, true, false) == (8.0,)
        text = program_text(program)
        @test occursin("cache flags: ", text)
        for (quantity, flag) in flags
            @test occursin("$flag (true while $quantity is current)", text)
        end
        # A flag whose name does not say what it guards is an error, not a guess.
        renamed = R.ResolvedMethod(program.graph, program.inputs, program.outputs, program.body, (:mystery,))
        @test_throws "does not name the quantity it guards" program_text(renamed)
        @test_throws "does not name the quantity it guards" check_program(renamed)
        # Leave the flag of `b` true where `x` changes: the next trip skips the
        # recomputation, and the program returns the old value.
        forgetful = R.ResolvedMethod(program.graph, program.inputs, program.outputs,
            program_form_without(program.body) do step, guards
                :change in guards && step isa R.ResolvedConst && step.destination === flags[:b]
            end, program.cache_flags)
        @test run_resolved(forgetful, 1.0, 2, 0, true, true) == (4.0,)
        found = problems(forgetful)
        @test any(q -> q.rule === :flag_without_value && q.quantity === :b, found)
        @test_throws ProgramCheckError check_program(forgetful)
        # Leave the flag of `b` false where `b` is computed: the next trip
        # computes it again, and the result is still right. The plain check
        # sees only that the branch no longer writes what it merges; the
        # strict check names the repeated computation.
        unmarked = R.ResolvedMethod(program.graph, program.inputs, program.outputs,
            program_form_without(program.body) do step, guards
                :n in guards && step isa R.ResolvedConst && step.destination === flags[:b] && step.value === true
            end, program.cache_flags)
        @test run_resolved(unmarked, 1.0, 2, 0, false, true) == (4.0,)
        @test rules(unmarked) == [:merged_not_written]
        @test any(q -> q.rule === :computes_current && q.quantity === :b, problems(unmarked; strict=true))
        # A method that needs no flag, and the same fault without one.
        plain = resolve_method(MethodSpec(graph, Sequence(Choose(:change, SetValue(:x, 3.0), Materialize(:b)), Materialize(:b)));
            valid=inputs, outputs=(:b,), cache_mode=:auto)
        @test isempty(plain.cache_flags)
        @test check_program(plain) === plain
        stale = R.ResolvedMethod(graph, inputs, (:b,), R.ResolvedSequence(
            R.ResolvedCompute(:a), R.ResolvedCompute(:b), R.ResolvedConst(:x, 3.0)))
        found = only(problems(stale))
        @test (found.rule, found.quantity, found.at) == (:output_unavailable, :b, "the end of the program")
        @test occursin("stale", found.message)
    end

    # `a` is current on some paths only, so the copy of it to `a2` takes the two cache flags along. The scheduler
    # then leaves out the half of a copy that nothing needs. What is left is right as long as nothing reads `a2`
    # where its source was not current.
    @testset "a copy of a field of which one half is left out" begin
        kernel = program_form_kernel
        computed = Ref(0)
        one_more = kernel(:one_more, x -> (computed[] += 1; x + 1))
        graph = MethodGraph([Quantity(:x), Quantity(:x2), Quantity(:n), Quantity(:change),
            Quantity(:a, (:x,), one_more), Quantity(:a2, (:x2,), one_more)])
        inputs = (:x, :x2, :n, :change)
        sometimes(quantity) = Repeat(:n, Choose(:change, Materialize(quantity), Sequence()))
        function scheduled(steps, outputs)
            method = MethodSpec(graph, Sequence(steps...))
            program = resolve_method(method; valid=inputs, outputs, cache_mode=:auto)
            for n in 0:2, change in (false, true)
                state = MethodState(graph, Any[nothing for _ in graph.quantities], falses(length(graph.quantities)))
                assign!(state, inputs, (1, 5, n, change))
                computed[] = 0
                run!(state, method)
                expected = map(name -> read!(state, name), outputs)
                evaluations = computed[]
                computed[] = 0
                @test (n, change, run_resolved(program, 1, 5, n, change)) == (n, change, expected)
                @test (n, change, computed[]) == (n, change, evaluations)
            end
            program, Dict(quantity => flag for (flag, quantity) in R._program_flags(program))
        end
        copies(program, at) = R._program_body(program).instructions[at]
        changed(program, outputs, change) = R.ResolvedMethod(program.graph, program.inputs, outputs,
            R.ResolvedSequence(R.ResolvedInstruction[change(step) for step in program.body.instructions]), program.cache_flags)

        # Nothing reads the value of `a2`, so only its flag is copied. Where the flag is true, `a2` has no value.
        program, flags = scheduled((sometimes(:a), R.CopyFields((:a2,), (:a,)), Materialize(:a2)), (:x,))
        @test copies(program, 3) == R.ResolvedPublish((flags[:a2],), (flags[:a],))
        @test check_program(program) === program
        @test check_program(program; strict=true) === program
        # The same instructions do not give `a2` to a caller.
        asked = changed(program, (:a2,), identity)
        @test rules(asked) == [:flag_without_value, :output_unavailable]
        @test problem(asked, :flag_without_value).at == "program[4]"

        # The flag of `a2` is written again before a branch tests it, so only the value is copied, on every path.
        program, flags = scheduled((sometimes(:a), R.CopyFields((:a2,), (:a,)), SetValue(:x2, 3), sometimes(:a2)), (:a2,))
        @test copies(program, 4) == R.ResolvedPublish((:a2,), (:a,))
        @test check_program(program) === program
        @test check_program(program; strict=true) === program
        # A flag that says that the copy is current makes the loop leave `a2` as it is.
        trusted = changed(program, (:a2,), step -> step == R.ResolvedConst(flags[:a2], false) ?
            R.ResolvedConst(flags[:a2], true) : step)
        @test :flag_without_value in rules(trusted)
        @test problem(trusted, :output_unavailable).quantity === :a2
        # `x2` has no cache flag to say that it is stale, so it cannot take `a`.
        stored = changed(program, (:a2,), step -> step == R.ResolvedPublish((:a2,), (:a,)) ?
            R.ResolvedPublish((:x2,), (:a,)) : step)
        @test problem(stored, :read_unavailable).quantity === :a
        @test problem(stored, :read_unavailable).at == "program[4]"
    end

    @testset "a method that assigns a quantity to itself" begin
        kernel = program_form_kernel
        graph = MethodGraph([Quantity(:x), Quantity(:n), Quantity(:i),
            Quantity(:a, (:x,), kernel(:a, x -> x + 1))])
        # The scheduler leaves `copy x = x` out and keeps its effect: `a` is
        # computed on every trip, and the program does not say why.
        method = MethodSpec(graph, Repeat(:n, Sequence(Assign(:x, :x), Materialize(:a)); index=:i))
        program = resolve_method(method; valid=(:x, :n, :i), outputs=(:a,), cache_mode=:auto)
        @test !occursin("copy x = x", program_text(program))
        @test check_program(program) === program
        @test any(q -> q.rule === :computes_current && q.quantity === :a, problems(program; strict=true))
    end

    @testset "what the scheduler makes of forty random methods" begin
        kernel = program_form_kernel
        graph = MethodGraph([Quantity(:x), Quantity(:n), Quantity(:i), Quantity(:change),
            Quantity(:a, (:x,), kernel(:a, x -> x + 1)),
            Quantity(:b, (:a,), kernel(:b, a -> 2a))])
        rng = Xoshiro(0x70726f6772616d)
        names = (:x, :a, :b)
        function instruction(depth)
            kind = rand(rng, 1:(depth > 0 ? 6 : 3))
            kind == 1 && return SetValue(rand(rng, names), Float64(rand(rng, -4:4)))
            kind == 2 && return Materialize(rand(rng, names))
            if kind == 3
                # Never a quantity to itself: see the test above.
                to = rand(rng, names)
                return Assign(to, rand(rng, filter(!=(to), names)))
            end
            kind == 4 && return Choose(:change, instruction(depth - 1), instruction(depth - 1))
            kind == 5 && return Repeat(:n, instruction(depth - 1); index=:i)
            Sequence(instruction(depth - 1), instruction(depth - 1))
        end
        scheduled, flagged, refused = 0, 0, String[]
        for _ in 1:40
            method = MethodSpec(graph, Repeat(:n, Sequence(instruction(2), instruction(2)); index=:i))
            program = resolve_method(method; valid=(:x, :n, :i, :change, :b), outputs=(:a, :b), cache_mode=:auto)
            scheduled += 1
            flagged += !isempty(program.cache_flags)
            found = problems(program; strict=true)
            isempty(found) || push!(refused, string(method_text(method), "\n", sprint(showerror, ProgramCheckError(found))))
            # The text is complete: it names every instruction the program holds.
            @test count(==('\n'), program_text(program; quantities=false)) >= R._program_size(program).instructions
        end
        @test scheduled == 40 && flagged > 0
        @test isempty(refused)
    end
end
