using Test
using ReactiveKernelMethods

include("program_form_fixture.jl")

@testset "printed form of methods and scheduled programs" begin
    R = ReactiveKernelMethods

    @testset "every kind of instruction of a scheduled program" begin
        program = program_form_fixture()
        @test run_resolved(program, 1, 2, true) == (3, 8, 4)
        @test run_resolved(program, 1, 0, false) == (0, 1, 1)
        expected = """
            scheduled program: 14 instructions
              inputs: x, n, go
              outputs: total, x, spare
              call sites: twice() 3, add() 2, below() 1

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
                body:
                  update total = add(total, i)
              repeat n times
                carried: x
                merged: x, double
                body:
                  update x = twice(x)
                finish:  # after the last trip, when n > 0
                  compute double = twice(x)
                empty: (nothing)  # when n == 0
              while more
                carried: total, more
                test:  # runs before every test of more, the last one too
                  compute more = below(total, n)
                body:
                  update total = add(total, n)
              if go
                merged: x, spare
                then:
                  copy (x, spare) = (double, x)
                else:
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
        # The first line and `call sites` count what the text shows.
        @test R._program_size(program) == (; instructions=14, sites=["twice()" => 3, "add()" => 2, "below()" => 1])
        twice_at(program) = [site.regions for site in resolved_kernel_sites(program) if site.kernel === :twice]
        @test twice_at(program) == [(), (:repeat => :n,), (:finish => :n,)]

        # The second counted loop of the fixture runs the same code on every
        # trip, and its two exits differ. Where the first trip runs other
        # code, the loop is printed with that trip apart.
        apart = program_form_fixture(first=R.ResolvedSequence(R.ResolvedPublish((:x,), (:double,))))
        @test run_resolved(apart, 1, 2, true) == (3, 8, 4)
        @test run_resolved(apart, 1, 0, false) == (0, 1, 1)
        lines = split(program_text(apart), '\n')
        start = findfirst(line -> occursin("the first one apart", line), lines)
        @test lines[start:start+8] == [
            "  repeat n times, the first one apart",
            "    carried: x",
            "    merged: x, double",
            "    first:  # trip 1, when n > 0",
            "      copy x = double",
            "    body:  # trips 2 to n",
            "      update x = twice(x)",
            "    finish:  # after the last trip, when n > 0",
            "      compute double = twice(x)"]
        @test R._program_size(apart) == (; instructions=15, sites=["twice()" => 3, "add()" => 2, "below()" => 1])
        @test twice_at(apart) == [(), (:body => :n,), (:finish => :n,)]
        @test check_program(apart) === apart
    end

    @testset "a kernel without a name is counted under what its call computes" begin
        twice = program_form_kernel(:twice, x -> 2x)
        graph = MethodGraph([Quantity(:bank), Quantity(:i), Quantity(:row), Quantity(:y, (:row,), twice)])
        slice = R.ResolvedCall((:row,), R._ReadSlice{1}(1), (:bank, :i))
        program = R.ResolvedMethod(graph, (:bank, :i), (:row, :y),
            R.ResolvedSequence(slice, R.ResolvedCompute(:y), slice, R.ResolvedCompute(:y)))
        @test R._program_size(program) == (; instructions=4, sites=["row" => 2, "twice()" => 2])
        @test startswith(program_text(program), """
            scheduled program: 4 instructions
              inputs: bank, i
              outputs: row, y
              call sites: row 2, twice() 2
            """)
        idle = R.ResolvedMethod(graph, (:bank, :i), (:row,), R.ResolvedSequence())
        @test startswith(program_text(idle), """
            scheduled program: 0 instructions
              inputs: bank, i
              outputs: row
              call sites: (none)
            """)
        single = R.ResolvedMethod(graph, (:bank, :i), (:row,), R.ResolvedSequence(slice))
        @test startswith(program_text(single), "scheduled program: 1 instruction\n")
    end

    @testset "an instruction or kernel the printed form does not know is an error" begin
        program = program_form_fixture()
        strange = R.ResolvedMethod(program.graph, program.inputs, program.outputs,
            R.ResolvedSequence(R.ResolvedInstruction[ProgramFormUnknownStep()]))
        @test_throws "do not know" program_text(strange)
        @test_throws "do not know" check_program(strange)
        @test_throws "does not know" R._method_lines!(String[], Dict{Symbol,Symbol}(), ProgramFormUnknownInstruction(), 1)
        @test_throws "does not know" R._method_size(ProgramFormUnknownInstruction())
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
            method: 15 instructions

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
                body:
                  update x = twice(x)
              while go
                test:  # runs before every test of go, the last one too
                  materialize double  # compute it unless it is current
                body:
                  set go = false
              while go
                body: (nothing)
              if go
                then: (nothing)
                else:
                  set n = 0"""
        method = MethodSpec(graph, body)
        @test method_text(method) == expected
        @test sprint(show, MIME"text/plain"(), method) == expected
        @test method_text(MethodSpec(graph, Sequence())) == """
            method: 0 instructions

            quantities
              stored: x, y, n, i, go
              double = twice(x)
              other = twice(y)

            body
              (nothing)"""
    end

    @testset "a copy too long for one line has one pair on each line" begin
        long = [Symbol("a_quantity_with_a_long_name_", j) for j in 1:4]
        kept = [Symbol("its_saved_copy_", j) for j in 1:4]
        graph = MethodGraph(Quantity.([long; kept]))
        pairs = join(("      $(kept[j]) = $(long[j])" for j in 1:4), "\n")
        program = R.ResolvedMethod(graph, Tuple(long), Tuple(kept),
            R.ResolvedSequence(R.ResolvedPublish(Tuple(kept), Tuple(long))))
        @test endswith(program_text(program), "program\n  copy in parallel:\n" * pairs)
        method = MethodSpec(graph, Sequence(Publish(Tuple(kept), Tuple(long)), R.CopyFields(Tuple(kept), Tuple(long))))
        @test endswith(method_text(method), "body\n  copy in parallel:\n" * pairs *
            "\n  copy fields in parallel:  # a field with an equation is copied only if it is current\n" * pairs)
        # One name is one line whatever its length, and a short copy stays on one line.
        @test endswith(program_text(R.ResolvedMethod(graph, Tuple(long), (kept[1],),
            R.ResolvedSequence(R.ResolvedPublish((kept[1],), (long[1],))))), "  copy $(kept[1]) = $(long[1])")
        @test all(length(line) <= 100 for line in split(program_text(program), '\n'))
    end

    @testset "a local of an update method is printed under its name in the source" begin
        twice = program_form_kernel(:twice, x -> 2x)
        # As the compiler names the locals `total`, `double` and `done` of `step!`,
        # and the local `n` of two calls of `walk!`.
        total, double, done = Symbol("#step!_3_total"), Symbol("#step!_3_double"), Symbol("#step!_3_done")
        first_n, second_n = Symbol("#walk!_4_n"), Symbol("#walk!_9_n")
        graph = MethodGraph([Quantity(:x), Quantity(:done), Quantity(total), Quantity(done), Quantity(first_n),
            Quantity(second_n), Quantity(double, (total,), twice)])
        program = R.ResolvedMethod(graph, (:x,), (double, first_n), R.ResolvedSequence(
            R.ResolvedCall((total,), twice, (:x,)),
            R.ResolvedCompute(double),
            R.ResolvedConst(done, true),
            R.ResolvedIf(done, R.ResolvedSequence(R.ResolvedPublish((first_n,), (total,))),
                R.ResolvedSequence(R.ResolvedPublish((first_n,), (double,))), (first_n,))))
        # `total` and `double` are the only quantities of their name. `done` is
        # also a name the author gave a quantity, and `n` is a local of two calls.
        expected = """
            scheduled program: 6 instructions
              inputs: x
              outputs: double, #walk!_4_n
              call sites: twice() 2

            quantities
              stored: x, done, total, #step!_3_done, #walk!_4_n, #walk!_9_n
              double = twice(total)

            program
              update total = twice(x)
              compute double = twice(total)
              set #step!_3_done = true
              if #step!_3_done
                merged: #walk!_4_n
                then:
                  copy #walk!_4_n = total
                else:
                  copy #walk!_4_n = double"""
        @test program_text(program) == expected
        @test check_program(program) === program
        plain = program_text(program; graph_names=true)
        @test occursin("update #step!_3_total = twice(x)", plain)
        @test replace(plain, "#step!_3_total" => "total", "#step!_3_double" => "double") == expected
        method = MethodSpec(graph, Sequence(
            Transition((total,), twice, (:x,)),
            Materialize(double),
            SetValue(done, true),
            Choose(done, Sequence(Assign(first_n, total)), Sequence(Publish((first_n, second_n), (double, total))))))
        @test endswith(method_text(method), """
            body
              update total = twice(x)
              materialize double  # compute it unless it is current
              set #step!_3_done = true
              if #step!_3_done
                then:
                  copy #walk!_4_n = total
                else:
                  copy (#walk!_4_n, #walk!_9_n) = (double, total)""")
        @test replace(method_text(method; graph_names=true), "#step!_3_total" => "total", "#step!_3_double" => "double") ==
            method_text(method)
    end

    # A branch that leaves a quantity current on one arm only once made
    # `resolve_method` copy the rest of the block into both arms. A branch in
    # that rest was copied with it and split again, so `k` such branches in a
    # row gave a program that doubled with every branch: 5, 14, 34, 78, 174, 382
    # instructions for `k` from 1 to 6, with the last kernel, `sum`, called at
    # 2^k places. Every path reads every term, so each is now computed once,
    # ahead of the branches, and the program has one instruction more than
    # there are branches.
    @testset "branches in a row leave a program as large as its method" begin
        function branches_in_a_row(k)
            conditions, values = [Symbol(:c, j) for j in 1:k], [Symbol(:a, j) for j in 1:k]
            graph = MethodGraph([Quantity(:x); Quantity.(conditions);
                [Quantity(values[j], (:x,), program_form_kernel(Symbol(:f, j), x -> x + j)) for j in 1:k];
                Quantity(:b, Tuple(values), program_form_kernel(:sum, +))])
            method = MethodSpec(graph, Sequence(
                [Choose(conditions[j], Materialize(values[j]), Sequence()) for j in 1:k]..., Materialize(:b)))
            method, resolve_method(method; valid=(:x, conditions...), outputs=(:b,))
        end
        cases = [branches_in_a_row(k) for k in 1:6]
        sizes = [R._program_size(program) for (_, program) in cases]
        @test [R._method_size(method.body) for (method, _) in cases] == [3, 5, 7, 9, 11, 13]
        # Every kernel is called at one place.
        @test [counted.instructions for counted in sizes] == [2, 3, 4, 5, 6, 7]
        @test [last(last(counted.sites)) for counted in sizes] == [1, 1, 1, 1, 1, 1]
        @test sizes[3].sites == ["f1()" => 1, "f2()" => 1, "f3()" => 1, "sum()" => 1]
        # Both first lines show it.
        @test startswith(method_text(first(cases[2])), "method: 5 instructions\n")
        @test startswith(program_text(last(cases[2])), """
            scheduled program: 3 instructions
              inputs: x, c1, c2
              outputs: b
              call sites: f1() 1, f2() 1, sum() 1
            """)
        # Every one of these programs is correct on every path.
        for (k, (_, program)) in enumerate(cases)
            @test check_program(program; strict=true) === program
            @test all(run_resolved(program, 1.0, chosen...) == (k + sum(1:k),)
                for chosen in Iterators.product(ntuple(_ -> (false, true), k)...))
        end
    end
end
