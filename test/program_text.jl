using Test
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

include("program_form_fixture.jl")

@testset "printed form of methods and scheduled programs" begin
    R = ReactiveKernelMethods

    @testset "every kind of instruction of a scheduled program" begin
        program = program_form_fixture()
        @test run_resolved(program, 1, 2, true) == (3, 8, 4)
        @test run_resolved(program, 1, 0, false) == (0, 1, 1)
        expected = """
            scheduled program
              inputs: x, n, go
              outputs: total, x, spare

            quantities
              stored: x, n, i, go, total, spare
              double = twice(x)
              more = below(total, n)

            program
              reserve spare like x  # the layout, and no value
              set total = 0
              compute double = twice(x)
              repeat n times, i = 1, 2, ...
                carried: i, total
                repeat:
                  update total = add(total, i)
              repeat n times, the first one apart
                carried: x
                merged: x, double
                first:  # trip 1, when n > 0
                  update x = twice(x)
                body:  # trips 2 to n
                  update x = twice(x)
                finish:  # after the last trip, when n > 0
                  compute double = twice(x)
                empty: (nothing)  # when n == 0
              while more
                carried: total, more
                while_test:  # runs before every test of more, the last one too
                  compute more = below(total, n)
                while_body:
                  update total = add(total, n)
              if go
                merged: x, spare
                if_true:
                  copy (x, spare) = (double, x)
                if_false:
                  copy spare = x"""
        @test program_text(program) == expected
        @test sprint(show, MIME"text/plain"(), program) == expected
        # The same text from a second print, and no list of equations on request.
        @test program_text(program) == program_text(program_form_fixture())
        short = program_text(program; quantities=false)
        @test !occursin("quantities", short)
        @test endswith(expected, last(split(short, "\n\n")))
        # The fixture holds a step of every kind.
        kinds = Set{Symbol}()
        function visit(x)
            kind = R._step_kind(x)
            push!(kinds, kind)
            kind === :sequence && foreach(visit, R._step_steps(x))
            kind in (:if, :repeat, :peel_repeat, :while) && foreach(region -> visit(last(region)), R._step_regions(x))
        end
        visit(program.body)
        @test kinds == Set(R._STEP_KINDS)
    end

    @testset "an instruction or kernel the printed form does not know is an error" begin
        program = program_form_fixture()
        strange = R.ResolvedMethod(program.graph, program.inputs, program.outputs,
            R.ResolvedSequence(R.ResolvedInstruction[ProgramFormUnknownStep()]))
        @test_throws "do not know" program_text(strange)
        @test_throws "do not know" check_program(strange)
        @test_throws "does not know" R._method_lines!(String[], program.graph, ProgramFormUnknownInstruction(), 1)
        @test_throws "does not know a kernel" R._call_lines([:y], :not_a_kernel, [:x])
    end

    @testset "every kind of instruction of a method" begin
        twice = program_form_kernel(:twice, x -> 2x)
        graph = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:n), Quantity(:i), Quantity(:go),
            Quantity(:double, (:x,), twice), Quantity(:other, (:y,), twice)])
        body = Sequence(
            Materialize(:double),
            Assign(:y, :x),
            Transition((:x,), twice, (:x,)),
            Publish((:x, :y), (:y, :x)),
            R.CopyFields((:y, :other), (:x, :double)),
            R.Supply(:double, :x, :other),
            SetValue(:go, true),
            Repeat(:n, Sequence(Transition((:x,), twice, (:x,))); index=:i),
            While(:go, Sequence(SetValue(:go, false)), Sequence(Materialize(:double))),
            While(:go, Sequence()),
            Choose(:go, Sequence(), Sequence(SetValue(:n, 0))),
        )
        expected = """
            method

            quantities
              stored: x, y, n, i, go
              double = twice(x)
              other = twice(y)

            body
              materialize double  # compute it unless it is current
              copy y = x
              update x = twice(x)
              copy (x, y) = (y, x)
              copy fields (y, other) = (x, double)  # a field with an equation is copied only if it is current
              supply double = other unless double or x is current
              set go = true
              repeat n times, i = 1, 2, ...
                repeat:
                  update x = twice(x)
              while go
                while_test:  # runs before every test of go, the last one too
                  materialize double  # compute it unless it is current
                while_body:
                  set go = false
              while go
                while_body: (nothing)
              if go
                if_true: (nothing)
                if_false:
                  set n = 0"""
        method = MethodSpec(graph, body)
        @test method_text(method) == expected
        @test sprint(show, MIME"text/plain"(), method) == expected
        @test method_text(MethodSpec(graph, Sequence())) == """
            method

            quantities
              stored: x, y, n, i, go
              double = twice(x)
              other = twice(y)

            body
              (nothing)"""
    end
end
