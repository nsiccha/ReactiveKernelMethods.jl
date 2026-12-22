using Test
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

include("program_form_fixture.jl")

@kernel program_form_positive(n::Int) = begin
    result = n > 0
end
@kernel program_form_decrement(n::Int) = begin
    result = n - 1
end

@testset "checker of scheduled programs" begin
    R = ReactiveKernelMethods
    problems(program; kw...) = R._program_problems(program; kw...)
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
        @test p.at == "program[7].if_true[1]"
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
        @test occursin("at program[7].if_true[1], `copy (x, spare) = (double, x)`: copies `double`", text)
    end

    @testset "two instructions are swapped" begin
        # The loop adds to `total` before `set total = 0` has run.
        broken = program_form_fixture(order=(:reserve, :repeat, :start, :double, :peel, :while, :if))
        @test rules(broken) == [:read_unavailable]
        p = problem(broken, :read_unavailable)
        @test (p.quantity, p.at, p.instruction) == (:total, "program[2].repeat[1]", "update total = add(total, i)")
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
        @test Set(p.at for p in found) == Set(["program[5].first[1]", "program[5].body[1]", "program[7].if_true[1]"])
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
        @test (p.quantity, p.at, p.instruction) == (:value, "program[3].if_true[1]", "copy out = value")
        @test :merged_not_written in rules(broken)
    end

    @testset "a program with run-time cache flags" begin
        log = []
        traced(name, f) = BlackBoxKernel(name; native=NativeBinding((args...) -> (push!(log, name); f(args...))))
        graph = MethodGraph([Quantity(:x), Quantity(:n), Quantity(:change),
            Quantity(:a, (:x,), traced(:a, x -> x + 1)),
            Quantity(:b, (:a,), traced(:b, x -> 2x)),
            Quantity(:go, (:n,), PureKernel(program_form_positive; have=(:n,), want=:result))])
        decrement = Transition(:n, PureKernel(program_form_decrement; have=(:n,), want=:result), (:n,))
        loop = While(:go, Sequence(Choose(:change, SetValue(:x, 3.0), Sequence()), Materialize(:b), decrement))
        method = MethodSpec(graph, loop)
        program = resolve_method(method; valid=(:x, :n, :change), outputs=(:b, :a), cache_mode=:auto)
        @test !isempty(program.cache_flags)
        @test Set(last.(R._program_flags(program))) ⊆ Set([:a, :b, :go])
        @test check_program(program) === program
        text = program_text(program)
        @test occursin("cache flags:", text)
        @test all(flag -> occursin(String(flag), text), program.cache_flags)
        # A flag whose name does not say what it guards is an error, not a guess.
        renamed = R.ResolvedMethod(program.graph, program.inputs, program.outputs, program.body, (:mystery,))
        @test_throws "does not name the quantity it guards" program_text(renamed)
    end
end
