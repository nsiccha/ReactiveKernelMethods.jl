module ResolvedProcedureTests

# A scheduled program as ReactiveKernels' structured method form
# (`resolved_procedure`). The reference for every value is the interpreter
# `run_resolved`. The form's own interpreter and the kernel ReactiveKernels
# builds from the form must give its results.
using Test
using Libdl
using LinearAlgebra
using ReactiveKernelMethods
using ReactiveKernelsCpp
using ReactiveKernelMethods: @kernel, PureKernel, BlackBoxKernel, NativeBinding, MappedKernel, MethodGraph,
    Quantity, resolved_procedure, resolved_kernel, run_resolved
import ReactiveKernels
using ReactiveKernels: prepare

const RKM = ReactiveKernelMethods
const Procedures = ReactiveKernels.Procedures

include("portable_output_fixture.jl")

@kernel form_add(x, delta) = begin
    result = x + delta
end
@kernel form_under(x, limit) = begin
    result = x < limit
end
@kernel form_pair(x, y) = begin
    result = 10 * x + y
end
@kernel form_shift(x, delta) = begin
    result = x .+ delta
end
@kernel form_scale(row, scale) = begin
    result = row .* scale
end
@kernel form_sum(row) = begin
    total = sum(row)
end
@kernel form_spring(q, stiffness) = begin
    energy = stiffness * q * q / 2
    force = -stiffness * q
end
@kernel form_ends(q, stiffness) = begin
    result = (stiffness * q * q / 2, -stiffness * q)
end
# Two results, and one that is a tuple of the two.
@kernel form_low_and_high(x) = begin
    low = x / 2
    high = x + low
    ends = (low, high)
end
# A kernel that declares the types of its inputs, with a value `w` of its own.
@kernel form_moved(x::Vector{Float64}, h::Float64) = begin
    w = x .+ h
end
@kernel form_total(z, w) = begin
    result = sum(z) + w
end
@kernel form_nine(x) = begin
    a1 = x + 1
    a2 = x + 2
    a3 = x + 3
    a4 = x + 4
    a5 = x + 5
    a6 = x + 6
    a7 = x + 7
    a8 = x + 8
    a9 = x + 9
end
# Twenty-four results: three times as many as the package has a tuple kernel of its own for.
@eval @kernel form_many(x) = begin
    $((:($(Symbol(:b, i)) = x + $i) for i in 1:24)...)
end
# Kernels that take several results as one value and read two of them, as a
# statement `y = r[1] + r[2]` of a method text does.
@kernel form_two_of(r) = begin
    result = r[1] + r[2]
end
@kernel form_ends_of(r) = begin
    result = r[1] + r[24]
end
# A state, and two updates that keep the results of a function of `bindings`
# under one name and read them by position.
@kernel form_place(x) = begin
    twice = 2.0 * x
end
@kernel form_reads!(s) = begin
    r = results(s.x)
    y = r[1] + r[2]
    return y
end
@kernel form_names!(s) = begin
    a1, a2, a3, a4, a5, a6, a7, a8, a9 = results(s.x)
    y = a1 + a9
    return y
end
@kernel form_reads_either!(s, direct) = begin
    if direct
        r = results(s.x)
    else
        r = results(s.twice)
    end
    y = r[2]
    z = r[1]
    return y, z
end
@kernel form_entry(row, i) = begin
    result = row[i]
end
@kernel form_grid(col, n) = begin
    m = zeros(eltype(col), length(col), n)
    k = length(col)
end

# A target of HMC.
@kernel form_gaussian(position, control) = begin
    logdensity = -dot(position, control .* position) / 2
    gradient = -(control .* position)
end

pure(spec, have; want=:result) = PureKernel(spec; have, want)
seq(xs...) = RKM.ResolvedSequence(xs...)
call(outputs, kernel, inputs) = RKM.ResolvedCall(outputs, kernel, inputs)
graph(names...) = MethodGraph(Quantity[Quantity(n) for n in names])
example(; values...) = (; values...)

# Results as the interpreter gives them: a tuple in the order of the outputs.
in_order(result, outputs) = length(outputs) == 1 ? (result,) : Tuple(result)
by_form(lowered, args...; externals=(;)) =
    in_order(Procedures.interpret(lowered.procedure, args...; externals), lowered.procedure.outputs)
by_kernel(program, proto, args...; kwargs...) =
    in_order(prepare(resolved_kernel(program, proto; kwargs...); want=:result)(args...), program.outputs)
# Both routes against the interpreter, for a method without open calls.
function agrees(program, proto, args...)
    expected = run_resolved(program, args...)
    isequal(by_form(resolved_procedure(program, proto), args...), expected) &&
        isequal(by_kernel(program, proto, args...), expected)
end

# The form of a transition on the values given by name, in the order of its inputs.
by_form_of(transition, given) = (lowered = resolved_procedure(transition);
    by_form(lowered, map(n -> getproperty(given, n), lowered.procedure.inputs)...))

# Whether a block says where storage is reused. `cut_at` and `batched` take
# only a procedure that does not.
states_storage(block) = any(block) do s
    s isa Procedures.Copy || (s isa Procedures.ReplaceSlice && s.in_place) ||
        any(states_storage, Procedures.blocks(s))
end
plain(n) = occursin(r"^[A-Za-z][A-Za-z0-9_]*$", String(n))
# Whether a printed source is a C++17 translation unit as it stands. The
# compiler's messages go to this process's output.
function compiles(source::AbstractString)
    cxx = something(Sys.which("clang++-21"), Sys.which("c++"))
    mktempdir() do dir
        write(joinpath(dir, "unit.cpp"), source)
        success(run(ignorestatus(`$cxx -std=c++17 -O1 -fno-exceptions -c $dir/unit.cpp -o $dir/unit.o`)))
    end
end

# What a printed source gives for one number, for a method of one number in
# and one number out: its status and its result.
function by_cpp(source::AbstractString, name::Symbol, x::Float64)
    cxx = something(Sys.which("clang++-21"), Sys.which("c++"))
    mktempdir() do dir
        library = joinpath(dir, "unit." * Libdl.dlext)
        write(joinpath(dir, "unit.cpp"), source)
        run(`$cxx -std=c++17 -shared -fPIC -O1 $dir/unit.cpp -o $library`)
        handle = Libdl.dlopen(library)
        try
            out = Ref(NaN)
            status = ccall(Libdl.dlsym(handle, name), Cint, (Cdouble, Ref{Cdouble}), x, out)
            (Int(status), out[])
        finally
            Libdl.dlclose(handle)
        end
    end
end

# The calls that the text of a procedure holds, by the names of what they call.
called(block) = reduce(vcat, ([s isa Procedures.Call ? [Procedures.callee_name(s.callee)] : Symbol[];
    map(called, Procedures.blocks(s))...] for s in block); init=Symbol[])

# The steps of a sampler printed as C++, called from a C program.
module StepsInC
using ReactiveKernelMethods: cpp_source, cpp_header
include("portable_c_host.jl")
# Whether each call of `s` on the values `given[k]`, by name, gives the results `wanted[k]`.
function gives(s, given, wanted)
    decl, body = String[], IOBuffer()
    for (k, want) in enumerate(wanted)
        println(body, "static void case_$k(void) {\n  stepped_inputs in = {0};\n  stepped_outputs out = {0};")
        assign!(body, decl, "in", given[k])
        buffers!(body, decl, "out.rk_result", want)
        println(body, "  int status = stepped(&in, &out);\n  printf(\"case $k status %d\\n\", status);")
        emit_print(body, "$k out", "out.rk_result", want)
        println(body, "}")
    end
    host = host_program(decl, String(take!(body)), ["case_$k" for k in eachindex(wanted)])
    lines = output_lines(compile_and_run(cpp_source(s; name=:stepped), cpp_header(s; name=:stepped), host))
    [lines[("case", "$k")] == "status 0" && all(n -> parity(lines, k, "out.$n", want[n]), keys(want))
        for (k, want) in enumerate(wanted)]
end
end

const ADD = pure(form_add, (:x, :delta))
const UNDER = pure(form_under, (:x, :limit))
const PAIR = pure(form_pair, (:x, :y))
const SHIFT = pure(form_shift, (:x, :delta))

@testset "one step for each instruction, in order" begin
    g = graph(:x, :y, :delta, :count, :i, :take, :limit, :running, :result)
    swap = RKM.ResolvedPublish((:x, :y), (:y, :x))
    branch = RKM.ResolvedIf(:take, seq(swap), seq(), (:x, :y))
    loop = RKM.ResolvedRepeat(:count, :i, seq(branch, RKM.ResolvedConst(:count, 0)), (:x, :y, :i, :count))
    p = RKM.ResolvedMethod(g, (:x, :y, :count, :take), (:result,), seq(loop, call((:result,), PAIR, (:x, :y))))
    proto = example(x=1.0, y=2.0, count=3, take=true)
    lowered = resolved_procedure(p, proto)
    @test map(typeof, lowered.procedure.body) == [Procedures.Repeat, Procedures.Call]
    @test lowered.procedure.inputs == [:x, :y, :count, :take]
    @test all(n -> lowered.names[n] === n, (:x, :y, :count, :take, :i, :result))
    for count in 0:4, take in (false, true)
        @test agrees(p, proto, 1.0, 2.0, count, take)
    end
    @test_throws ArgumentError Procedures.interpret(lowered.procedure, 1.0, 2.0, -1, true)

    # What the test of a while assigns is visible when its body never runs.
    advance = seq(call((:x,), ADD, (:x, :delta)))
    loop = RKM.ResolvedWhile(seq(call((:running,), UNDER, (:x, :limit))), :running, advance, (:x, :running))
    p = RKM.ResolvedMethod(g, (:x, :delta, :limit), (:x, :running), seq(loop))
    proto = example(x=0.0, delta=0.5, limit=2.0)
    @test only(resolved_procedure(p, proto).procedure.body) isa Procedures.While
    for x in (0.0, 2.0, 3.0)
        @test agrees(p, proto, x, 0.5, 2.0)
    end

    # A loop whose first pass differs: the count is captured before the first
    # pass assigns it, and a count of zero runs only the empty arm.
    opening = seq(RKM.ResolvedConst(:count, 0), call((:x,), ADD, (:x, :delta)))
    peeled = RKM.ResolvedPeelRepeat(:count, :i, opening, advance, (:x, :i),
        seq(RKM.ResolvedConst(:x, -1.0)), advance, (:x, :count))
    p = RKM.ResolvedMethod(g, (:x, :delta, :count), (:x,), seq(peeled))
    proto = example(x=0.0, delta=0.5, count=3)
    lowered = resolved_procedure(p, proto)
    @test map(typeof, lowered.procedure.body) == [Procedures.Assign, Procedures.Positive, Procedures.If]
    # The two names the converter adds are no names of the program.
    added = setdiff([v.name for v in lowered.procedure.variables], values(lowered.names))
    @test length(added) == 2 && all(plain, added)
    for count in 0:4
        @test agrees(p, proto, 0.0, 0.5, count)
    end
end

@testset "a round that is the same code every time stands once" begin
    # A round makes `last`, which has no value before the loop, and `finish`
    # reads it. The round also writes the count, which is read once.
    g = graph(:x, :delta, :count, :i, :last)
    round() = seq(call((:last,), ADD, (:x, :delta)), call((:x,), ADD, (:last, :delta)), RKM.ResolvedConst(:count, 0))
    function looped(first_round)
        loop = RKM.ResolvedPeelRepeat(:count, :i, first_round, round(), (:x, :i, :last, :count),
            seq(RKM.ResolvedConst(:x, -1.0)), seq(call((:x,), PAIR, (:x, :last))), (:x, :i, :count))
        RKM.ResolvedMethod(g, (:x, :delta, :count, :i), (:x, :i, :count), seq(loop))
    end
    proto = example(x=0.0, delta=0.5, count=3, i=-5)
    # The second has one instruction more in its first round, which changes no value.
    for (first_round, n_calls) in ((round(), 3), (seq(RKM.ResolvedConst(:count, 0), round().instructions...), 5))
        p = looped(first_round)
        lowered = resolved_procedure(p, proto)
        @test length(called(lowered.procedure.body)) == n_calls
        for count in 0:4
            @test agrees(p, proto, 1.0, 0.5, count, -5)
        end
        @test_throws ArgumentError Procedures.interpret(lowered.procedure, 1.0, 0.5, -1, -5)
    end
end

@testset "a step of HMC has its target at one place" begin
    position, momentum, control = [0.25, -0.5], [0.5, 0.375], [1.0, 2.0]
    evaluations = Ref(0)
    gaussian(q, c) = (-dot(q, c .* q) / 2, -(c .* q))
    counted(q, c) = (evaluations[] += 1; gaussian(q, c))
    hmc(target; options...) = hamiltonian_monte_carlo(target; position, momentum, control, uniform=0.2,
        step_size=0.125, n_steps=3, options...)
    cached = gaussian(position, control)
    # Without the cached pair, a step evaluates the target once before its loop.
    for (options, n_places) in (((; cached), 1), ((;), 2))
        s = hmc(counted; options...)
        lowered = resolved_procedure(s)
        @test count(==(:value_and_gradient), called(lowered.procedure.body)) == n_places
        closed = hmc(PureKernel(form_gaussian; have=(:position, :control), want=(:logdensity, :gradient)); options...)
        given = [merge(closed.inputs, (; n_steps)) for n_steps in (0, 1, 2, 5)]
        wanted = map(given) do values
            arguments = map(n -> values[n], s.program.inputs)
            evaluations[] = 0
            want = run_resolved(s.program, arguments...)
            n_evaluations, evaluations[] = evaluations[], 0
            @test n_evaluations == values.n_steps + n_places - 1
            @test isequal(by_form(lowered, arguments...; externals=(; value_and_gradient=counted)), want)
            @test evaluations[] == n_evaluations
            NamedTuple{Tuple(lowered.procedure.output_names)}(want)
        end
        @test all(StepsInC.gives(closed, [NamedTuple{closed.program.inputs}(v) for v in given], wanted))
    end
end

@testset "the types of results come from the kernels" begin
    # Only the inputs have example values: no result, index or condition does.
    g = graph(:x, :delta, :count, :i, :total)
    body = seq(RKM.ResolvedRepeat(:count, :i, seq(call((:x,), SHIFT, (:x, :delta))), (:x, :i)),
        call((:total,), pure(form_sum, (:row,); want=:total), (:x,)))
    p = RKM.ResolvedMethod(g, (:x, :delta, :count), (:x, :total), body)
    proto = example(x=zeros(2), delta=1.0, count=2)
    q = resolved_procedure(p, proto).procedure
    @test Procedures.type_of(q, :x) === Vector{Float64} && Procedures.type_of(q, :total) === Float64
    @test Procedures.type_of(q, :i) === Int
    @test agrees(p, proto, [1.0, 2.0, 3.0], 0.5, 3)
    # Example values give types, never sizes or constants.
    other = resolved_procedure(p, example(x=ones(7), delta=42.0, count=9)).procedure
    @test [(v.name, v.type) for v in q.variables] == [(v.name, v.type) for v in other.variables]
    @test map(typeof, q.body) == map(typeof, other.body)
    @test_throws ArgumentError resolved_procedure(p, example(x=zeros(2), delta=1.0))
end

@testset "a source that is no input is held to its example value" begin
    # `moved` is a source that the program assigns before it reads it, so it
    # is no input and needs no example value.
    g = graph(:x, :delta, :moved, :total, :spare)
    body = seq(call((:moved,), SHIFT, (:x, :delta)), call((:total,), pure(form_sum, (:row,); want=:total), (:moved,)))
    p = RKM.ResolvedMethod(g, (:x, :delta), (:total,), body)
    proto = example(x=zeros(2), delta=1.0)
    # The inputs of the form, and the type of `moved` under an example of the
    # type the program assigns, are as they were before a source was held to
    # its example: these two say what the rule must leave alone. The refusals
    # below are what it adds.
    @test resolved_procedure(p, proto).procedure.inputs == [:x, :delta]
    @test agrees(p, proto, [1.0, 2.0], 0.5)
    # Where it has one, that is the type its caller means. An example of the
    # type the program assigns changes nothing. One of another type is refused
    # when the form is built, as it is for an input, in ReactiveKernels' words.
    right = merge(proto, (; moved=zeros(9)))
    @test Procedures.type_of(resolved_procedure(p, right).procedure, :moved) === Vector{Float64}
    @test agrees(p, right, [1.0, 2.0], 0.5)
    other = merge(proto, (; moved=zeros(Float32, 2)))
    @test_throws "`moved` is declared Vector{Float32}" resolved_procedure(p, other)
    @test_throws "`moved` is declared Vector{Float32}" resolved_kernel(p, other)
    entered = RKM.ResolvedMethod(g, (:x, :delta, :moved), (:total,), body)
    @test_throws "a name has one type" resolved_procedure(entered, other)
    # An example value of a source that no step assigns declares nothing.
    @test agrees(p, merge(right, (; spare=1)), [1.0, 2.0], 0.5)
    # The index of a loop is an `Int`, whatever its example is and whatever integer its count is.
    looped = RKM.ResolvedMethod(graph(:x, :delta, :count, :i), (:x, :delta, :count), (:x,),
        seq(RKM.ResolvedRepeat(:count, :i, seq(call((:x,), SHIFT, (:x, :delta))), (:x, :i))))
    counted = example(x=zeros(2), delta=1.0, count=2, i=0x01)
    @test Procedures.type_of(resolved_procedure(looped, counted).procedure, :i) === Int
    @test agrees(looped, counted, [1.0, 2.0], 0.5, 3)
    for T in (Int32, UInt8, Int)
        given = merge(counted, (; count=T(2)))
        @test Procedures.type_of(resolved_procedure(looped, given).procedure, :i) === Int
        @test agrees(looped, given, [1.0, 2.0], 0.5, T(3))
    end
    # A count that is an `Int` is read as it stands: the conversion is a step of the others alone.
    steps(T) = length(resolved_procedure(looped, merge(counted, (; count=T(2)))).procedure.body)
    @test (steps(Int32), steps(UInt8)) == (steps(Int) + 2, steps(Int) + 2)
end

@testset "a name that is not a plain identifier is spelled, and the map is returned" begin
    carry = Symbol("#carry")
    g = graph(carry, :v__carry, :delta, :total)
    body = seq(call((carry,), ADD, (carry, :delta)), call((:total,), ADD, (carry, :v__carry)))
    p = RKM.ResolvedMethod(g, (carry, :v__carry, :delta), (carry, :total), body)
    proto = NamedTuple{(carry, :v__carry, :delta)}((1.0, 0.0, 0.0))
    lowered = resolved_procedure(p, proto)
    # The spelling is numbered, because `v__carry` is a name of the program.
    @test lowered.names[carry] === :v__carry_2
    @test lowered.names[:v__carry] === :v__carry && lowered.names[:total] === :total
    @test allunique(values(lowered.names)) && all(plain, values(lowered.names))
    q = lowered.procedure
    @test q.inputs == [:v__carry_2, :v__carry, :delta]
    @test q.outputs == [:v__carry_2, :total] && q.output_names == [:v__carry_2, :total]
    @test all(v -> plain(v.name), q.variables)
    @test agrees(p, proto, 1.0, 10.0, 0.5)
    # The kernel takes the inputs by position, and names its result by the map.
    result = prepare(resolved_kernel(p, proto); want=:result)(1.0, 10.0, 0.5)
    @test keys(result) == (lowered.names[carry], :total)
    @test result[lowered.names[carry]] == 1.5 && result.total == 11.5
    # A public name given for an output is kept.
    named = resolved_procedure(p, proto; output_names=(:carried, :total))
    @test named.procedure.output_names == [:carried, :total]
    # ReactiveKernels calls the result of the kernel `result`. An input of that name is the port `v_result`, a field
    # of the result keeps the name, and the procedure has no other name for either.
    reserved = RKM.ResolvedMethod(graph(:result, :delta), (:result, :delta), (:result, :delta),
        seq(call((:result,), ADD, (:result, :delta))))
    given = example(result=0.0, delta=0.0)
    @test by_form(resolved_procedure(reserved, given), 1.0, 2.0) == (3.0, 2.0)
    @test resolved_procedure(reserved, given).names[:result] === :result
    spec = resolved_kernel(reserved, given)
    @test Tuple(spec.have_names) == (:v_result, :delta)
    @test prepare(spec; want=:result)(1.0, 2.0) === (; result=3.0, delta=2.0)
    @test prepare(resolved_kernel(reserved, given; outputs=(:result,)); want=:result)(1.0, 2.0) === 3.0
    # An input with that spelling keeps it, and the other is numbered.
    both = RKM.ResolvedMethod(graph(:result, :v_result, :total), (:result, :v_result), (:total,),
        seq(call((:total,), ADD, (:result, :v_result))))
    spec = resolved_kernel(both, example(result=0.0, v_result=0.0))
    @test Tuple(spec.have_names) == (:v_result_2, :v_result)
    @test prepare(spec; want=:result)(1.0, 2.0) === 3.0
    # The name that ReactiveKernels gives the kernel stays refused as an input.
    named = RKM.ResolvedMethod(graph(:method_kernel, :delta), (:method_kernel, :delta), (:method_kernel,),
        seq(call((:method_kernel,), ADD, (:method_kernel, :delta))))
    @test_throws "collides with a generated name" resolved_kernel(named, example(method_kernel=0.0, delta=0.0))
end

@testset "several results under one name, and one result taken apart" begin
    g = graph(:q, :stiffness, :joint, :energy, :force, :lone)
    spring = pure(form_spring, (:q, :stiffness); want=(:energy, :force))
    proto = example(q=0.0, stiffness=0.0)
    # Two results kept as one value are a tuple, and their fields are read by kernels.
    kept = RKM.ResolvedMethod(g, (:q, :stiffness), (:joint, :energy, :force),
        seq(call((:joint,), spring, (:q, :stiffness)), call((:force,), RKM._tuple_part(2), (:joint,)),
            call((:energy,), RKM._tuple_part(1), (:joint,))))
    @test run_resolved(kept, 2.0, 3.0) == ((6.0, -6.0), 6.0, -6.0)
    @test Procedures.type_of(resolved_procedure(kept, proto).procedure, :joint) === Tuple{Float64,Float64}
    @test agrees(kept, proto, 2.0, 3.0)
    # A joint that the method reads only through its fields is those fields:
    # one call with two outputs, and an assignment for each read. No tuple is
    # built, and the joint is no name of the procedure.
    fields = RKM.ResolvedMethod(g, (:q, :stiffness), (:energy, :force),
        seq(call((:joint,), spring, (:q, :stiffness)), call((:force,), RKM._tuple_part(2), (:joint,)),
            call((:energy,), RKM._tuple_part(1), (:joint,))))
    named = resolved_procedure(fields, proto)
    @test map(typeof, named.procedure.body) == [Procedures.Call, Procedures.Assign, Procedures.Assign]
    @test length(named.procedure.body[1].outputs) == 2
    @test !any(v -> v.name === named.names[:joint], named.procedure.variables)
    @test agrees(fields, proto, 2.0, 3.0)
    # A second procedure that calls a kernel takes the callee the kernel has,
    # and the callee reuses the PureKernel's already-prepared kernel.
    @test resolved_procedure(fields, proto).procedure.body[1].callee === named.procedure.body[1].callee
    @test Procedures.callable(named.procedure.body[1].callee, (;)) === spring.prepared
    # The joint of a loop, as HMC keeps its target's value and gradient: it is
    # assigned before the loop and in it, one field is read in the loop and
    # both after it. The scheduler's list names the joint; the form's check is
    # given the fields.
    looped = graph(:q, :stiffness, :count, :joint, :energy, :force)
    pass = seq(call((:force,), RKM._tuple_part(2), (:joint,)), call((:q,), ADD, (:q, :force)),
        call((:joint,), spring, (:q, :stiffness)))
    stepped = RKM.ResolvedMethod(looped, (:q, :stiffness, :count), (:energy, :force, :q),
        seq(call((:joint,), spring, (:q, :stiffness)), RKM.ResolvedRepeat(:count, nothing, pass, (:q, :joint, :force)),
            call((:energy,), RKM._tuple_part(1), (:joint,)), call((:force,), RKM._tuple_part(2), (:joint,))))
    counted = example(q=0.0, stiffness=0.0, count=0)
    @test run_resolved(stepped, 2.0, 3.0, 2) == (96.0, -24.0, 8.0)
    for count in (0, 1, 2)
        @test agrees(stepped, counted, 2.0, 3.0, count)
    end
    hinted = resolved_procedure(stepped, counted; hints=true).procedure
    @test !any(c -> startswith(String(Procedures.callee_name(c)), "tuple_of"), Procedures.callees(hinted))
    @test isequal(in_order(Procedures.interpret(hinted, 2.0, 3.0, 2), hinted.outputs), (96.0, -24.0, 8.0))
    # One result for each output needs no tuple.
    apart = RKM.ResolvedMethod(g, (:q, :stiffness), (:energy, :force),
        seq(call((:energy, :force), spring, (:q, :stiffness))))
    @test length(resolved_procedure(apart, proto).procedure.body) == 1
    @test agrees(apart, proto, 2.0, 3.0)
    # One result that is a tuple, taken apart by the call.
    ends = RKM.ResolvedMethod(g, (:q, :stiffness), (:energy, :force),
        seq(call((:energy, :force), pure(form_ends, (:q, :stiffness)), (:q, :stiffness))))
    @test run_resolved(ends, 2.0, 3.0) == (6.0, -6.0)
    @test agrees(ends, proto, 2.0, 3.0)
    # One WANT name is one value, also when it is given in a tuple.
    lone = RKM.ResolvedMethod(g, (:q, :stiffness), (:lone,),
        seq(call((:lone,), pure(form_spring, (:q, :stiffness); want=(:energy,)), (:q, :stiffness))))
    @test run_resolved(lone, 2.0, 3.0) == (6.0,)
    @test length(resolved_procedure(lone, proto).procedure.body) == 1
    @test agrees(lone, proto, 2.0, 3.0)
    # Results and outputs that do not match are refused, as the interpreter fails.
    mismatched = RKM.ResolvedMethod(g, (:q, :stiffness), (:energy,),
        seq(call((:energy, :force, :lone), spring, (:q, :stiffness))))
    @test_throws ArgumentError resolved_procedure(mismatched, proto)
    # A field that is read into an array which the method then updates by
    # slices stays a field read of a tuple. As an assignment it would be a
    # second name for that array, and ReactiveKernels copies an array with a
    # second name at every write.
    filled = RKM.ResolvedMethod(graph(:col, :n, :joint, :buf, :k), (:col, :n), (:buf, :k),
        seq(call((:joint,), pure(form_grid, (:col, :n); want=(:m, :k)), (:col, :n)),
            call((:buf,), RKM._tuple_part(1), (:joint,)), call((:k,), RKM._tuple_part(2), (:joint,)),
            call((:buf,), RKM._ReplaceSlice{2}(1), (:buf, :n, :col))))
    columns = example(col=zeros(2), n=1)
    grid = resolved_procedure(filled, columns).procedure
    @test any(c -> Procedures.callee_name(c) === :tuple_of_2, Procedures.callees(grid))
    @test isempty(Procedures.slice_copies(grid))
    @test run_resolved(filled, [1.0, 2.0], 2) == ([0.0 1.0; 0.0 2.0], 2)
    @test agrees(filled, columns, [1.0, 2.0], 2)
    # Nine results under one name: read through their fields they are nine
    # names, the ninth as the others.
    nine = pure(form_nine, (:x,); want=(:a1, :a2, :a3, :a4, :a5, :a6, :a7, :a8, :a9))
    wide = graph(:x, :joint, :first, :eighth)
    through = RKM.ResolvedMethod(wide, (:x,), (:first, :eighth),
        seq(call((:joint,), nine, (:x,)), call((:first,), RKM._tuple_part(1), (:joint,)),
            call((:eighth,), RKM._tuple_part(8), (:joint,))))
    @test run_resolved(through, 1.0) == (2.0, 9.0)
    @test agrees(through, example(x=0.0), 1.0)
    past = RKM.ResolvedMethod(graph(:x, :joint, :ninth), (:x,), (:ninth,),
        seq(call((:joint,), nine, (:x,)), call((:ninth,), RKM._tuple_part(9), (:joint,))))
    ninth = resolved_procedure(past, example(x=0.0))
    @test map(typeof, ninth.procedure.body) == [Procedures.Call, Procedures.Assign]
    @test by_form(ninth, 1.0) == (10.0,)
    # Kept as one value they are a tuple, whatever their number. The package
    # has a kernel that builds the tuple of two to eight values, and one for
    # more values is made where a method needs it.
    whole = RKM.ResolvedMethod(wide, (:x,), (:joint,), seq(call((:joint,), nine, (:x,))))
    as_tuple = resolved_procedure(whole, example(x=0.0)).procedure
    @test any(c -> Procedures.callee_name(c) === :tuple_of_9, Procedures.callees(as_tuple))
    @test Procedures.type_of(as_tuple, :joint) === NTuple{9,Float64}
    @test run_resolved(whole, 1.0) == (ntuple(i -> 1.0 + i, 9),)
    @test agrees(whole, example(x=0.0), 1.0)
    # A statement of a method text that reads `r[1] + r[2]` is one kernel that
    # takes the nine results as one value. The tuple is built for it, and the
    # C++ of the method gives the same number.
    summed = RKM.ResolvedMethod(graph(:x, :joint, :sum), (:x,), (:sum,),
        seq(call((:joint,), nine, (:x,)), call((:sum,), pure(form_two_of, (:r,)), (:joint,))))
    @test run_resolved(summed, 1.0) == (5.0,)
    @test agrees(summed, example(x=0.0), 1.0)
    @test by_cpp(ReactiveKernelMethods.cpp_source(summed, example(x=0.0); name=:nine_under_one_name),
        :nine_under_one_name, 1.0) == (0, 5.0)
    # Twenty-four results: kept as one value, and the first and the last read.
    many = pure(form_many, (:x,); want=ntuple(i -> Symbol(:b, i), 24))
    all_kept = RKM.ResolvedMethod(graph(:x, :joint), (:x,), (:joint,), seq(call((:joint,), many, (:x,))))
    as_many = resolved_procedure(all_kept, example(x=0.0)).procedure
    @test any(c -> Procedures.callee_name(c) === :tuple_of_24, Procedures.callees(as_many))
    @test Procedures.type_of(as_many, :joint) === NTuple{24,Float64}
    @test run_resolved(all_kept, 1.0) == (ntuple(i -> 1.0 + i, 24),)
    @test agrees(all_kept, example(x=0.0), 1.0)
    first_and_last = RKM.ResolvedMethod(graph(:x, :joint, :sum), (:x,), (:sum,),
        seq(call((:joint,), many, (:x,)), call((:sum,), pure(form_ends_of, (:r,)), (:joint,))))
    @test run_resolved(first_and_last, 1.0) == (27.0,)
    @test agrees(first_and_last, example(x=0.0), 1.0)
    @test by_cpp(ReactiveKernelMethods.cpp_source(first_and_last, example(x=0.0); name=:many_under_one_name),
        :many_under_one_name, 1.0) == (0, 27.0)
end

# Up to 0.1.96, by reading, the first four were called malformed, although the interpreter runs them.
@testset "the checker on a call with another number of results than quantities" begin
    function found(want, places)
        program = RKM.ResolvedMethod(graph(:x, :one, :two, :three), (:x,), places,
            seq(call(places, pure(form_low_and_high, (:x,); want), (:x,))))
        problems = RKM._program_problems(program)
        @test problems == RKM._program_problems(program; all_facts=true)
        Symbol[p.rule for p in problems]
    end
    # Several quantities take the parts of one result, and one quantity has several results as a tuple.
    @test isempty(found(:ends, (:one, :two)))
    @test isempty(found((:ends,), (:one, :two)))
    @test isempty(found((:low, :high), (:one,)))
    @test isempty(found((:low, :high, :ends), (:one,)))
    @test isempty(found((:low, :high), (:one, :two)))
    # Two results have no parts for three quantities.
    @test :malformed in found((:low, :high), (:one, :two, :three))
    # The converter still knows the binding when it substitutes the graph
    # for an open call. Neither its output ports nor our slots name that call.
    two = pure(form_low_and_high, (:x,); want=(:low, :high))
    box = BlackBoxKernel(:bounds; native=NativeBinding(identity))
    places = (:one, :two, :three)
    for (kernel, bindings, who) in ((two, (;), "the kernel"), (box, (; bounds=two), "the binding `bounds`"))
        program = RKM.ResolvedMethod(graph(:x, places...), (:x,), places, seq(call(places, kernel, (:x,))))
        @test_throws "the call assigns 3 values but $who returns 2 results" resolved_procedure(program, (; x=2.0); bindings)
    end
    # Results under names are one named tuple: one quantity takes it, and two do not.
    @test isempty(found((; low=:low, high=:high), (:one,)))
    @test :malformed in found((; low=:low, high=:high), (:one, :two))
end

@testset "an update reads more than eight results of a function by position" begin
    # The text keeps the nine results under the name `r`. `y = r[1] + r[2]` is
    # one kernel that takes `r` as one value, so the form builds the tuple of
    # nine, and the C++ of the method gives the same number.
    bindings = (; results=pure(form_nine, (:x,); want=(:a1, :a2, :a3, :a4, :a5, :a6, :a7, :a8, :a9)))
    nine = ntuple(_ -> 0.0, 9)
    s = compile_state_transition(form_place, form_reads!, (; x=1.0); bindings, outputs=(:y,),
        hints=(; r=nine, y=0.0))
    @test transition!(prepare_julia(s); x=1.0).y == 5.0
    @test any(c -> Procedures.callee_name(c) === :tuple_of_9, Procedures.callees(resolved_procedure(s).procedure))
    @test by_form_of(s, (; x=1.0)) == (5.0,)
    @test by_cpp(cpp_source(s), :transition, 1.0) == (0, 5.0)
    # The same with the name assigned in both arms of a branch. Its C++ has
    # two results; it is compiled and not run.
    s = compile_state_transition(form_place, form_reads_either!, (; x=1.0, direct=true); bindings,
        outputs=(:y, :z), hints=(; r=nine, y=0.0, z=0.0))
    done = transition!(prepare_julia(s); x=1.0, direct=true)
    @test (done.y, done.z) == (3.0, 2.0)
    @test any(c -> Procedures.callee_name(c) === :tuple_of_9, Procedures.callees(resolved_procedure(s).procedure))
    @test by_form_of(s, (; x=1.0, direct=true)) == (3.0, 2.0)
    @test compiles(cpp_source(s))
    # Each result under a name of its own is one call with nine results: the
    # form builds no tuple for it.
    s = compile_state_transition(form_place, form_names!, (; x=1.0); bindings, outputs=(:y,), hints=(; y=0.0))
    @test transition!(prepare_julia(s); x=1.0).y == 12.0
    @test !any(c -> startswith(String(Procedures.callee_name(c)), "tuple_of"),
        Procedures.callees(resolved_procedure(s).procedure))
    @test by_form_of(s, (; x=1.0)) == (12.0,)
    @test by_cpp(cpp_source(s), :transition, 1.0) == (0, 12.0)
end

@testset "a kernel's own value does not replace a value of the method with its name" begin
    # ReactiveKernels 0.2.261 repaired this: a kernel that declares a type and
    # is called in a loop wrote its values into its caller's of the same name.
    # The procedure keeps the method's names, so a method's `w` now stands
    # beside the `w` of a kernel it calls. Here the method computes `w`, a
    # number, calls the kernel whose `w` is a vector in a loop, and reads its
    # own `w` after it.
    moved = PureKernel(form_moved; have=(:x, :h), want=:w)
    g = graph(:z, :h, :offset, :w, :count, :result)
    loop = RKM.ResolvedRepeat(:count, nothing, seq(call((:z,), moved, (:z, :h))), (:z,))
    p = RKM.ResolvedMethod(g, (:z, :h, :offset, :count), (:result,),
        seq(call((:w,), ADD, (:h, :offset)), loop, call((:result,), pure(form_total, (:z, :w)), (:z, :w))))
    proto = example(z=zeros(2), h=0.0, offset=0.0, count=0)
    @test only(run_resolved(p, [1.5, 3.0], 1.0, 149.0, 2)) == 158.5
    for count in (0, 1, 2)
        @test agrees(p, proto, [1.5, 3.0], 1.0, 149.0, count)
    end
end

@testset "a name has one type, and a store writes a value of the entries' type" begin
    # A number stored in an entry of another floating-point type is converted
    # first, as Julia converts on a store, where both example values are given.
    g = graph(:counts, :i, :n, :k)
    stored = RKM.ResolvedMethod(g, (:counts, :i, :n), (:counts,),
        seq(call((:counts,), RKM._ReplaceSlice{1}(1), (:counts, :i, :n))))
    for (counts, n) in ((zeros(3), 7), (zeros(Float32, 3), 2.5))
        proto = example(counts=counts, i=1, n=n)
        q = resolved_procedure(stored, proto).procedure
        @test map(typeof, q.body) == [Procedures.Literal, Procedures.Call, Procedures.ReplaceSlice]
        @test Procedures.type_of(q, q.body[3].value) === eltype(counts)
        @test only(run_resolved(stored, copy(counts), 2, n)) == setindex!(copy(counts), n, 2)
        @test agrees(stored, proto, copy(counts), 2, n)
    end
    # A value of the entries' type is stored as it is.
    @test map(typeof, resolved_procedure(stored, example(counts=zeros(3), i=1, n=0.0)).procedure.body) ==
        [Procedures.ReplaceSlice]
    # So is a row of another floating-point type converted: `bank[i, :] = row`
    # with `Float64` entries and a `Float32` row.
    rows = RKM.ResolvedMethod(graph(:bank, :i, :row), (:bank, :i, :row), (:bank,),
        seq(call((:bank,), RKM._ReplaceSlice{1}(1), (:bank, :i, :row))))
    single = example(bank=zeros(2, 3), i=1, row=zeros(Float32, 3))
    banked = resolved_procedure(rows, single).procedure
    @test map(typeof, banked.body) == [Procedures.Literal, Procedures.Call, Procedures.ReplaceSlice]
    @test Procedures.type_of(banked, banked.body[3].value) === Vector{Float64}
    @test only(run_resolved(rows, zeros(2, 3), 2, Float32[1.5, 2.5, 3.5])) == [0.0 0.0 0.0; 1.5 2.5 3.5]
    @test agrees(rows, single, zeros(2, 3), 2, Float32[1.5, 2.5, 3.5])
    # A row of the entries' type is stored as it is.
    @test map(typeof, resolved_procedure(rows, example(bank=zeros(2, 3), i=1, row=zeros(3))).procedure.body) ==
        [Procedures.ReplaceSlice]
    # Without an example value for the number, its type is the kernel's result,
    # and ReactiveKernels refuses the store. So it does a fraction for an
    # entry that is an integer, which Julia stores only where it is whole.
    computed = RKM.ResolvedMethod(g, (:counts, :i, :k), (:counts,),
        seq(call((:n,), ADD, (:k, :i)), call((:counts,), RKM._ReplaceSlice{1}(1), (:counts, :i, :n))))
    @test_throws "in an entry of" resolved_procedure(computed, example(counts=zeros(3), i=1, k=1))
    @test only(run_resolved(computed, zeros(3), 2, 4)) == [0.0, 6.0, 0.0]
    @test agrees(computed, example(counts=zeros(3), i=1, k=1, n=0), zeros(3), 2, 4)
    @test_throws "in an entry of" resolved_procedure(stored, example(counts=zeros(Int, 3), i=1, n=2.0))
    # A name that is given a literal and then a value of another type has two
    # types. With an example value the literal is held to that value's type.
    t = graph(:total, :x)
    summed(start) = RKM.ResolvedMethod(t, (:x,), (:total,),
        seq(RKM.ResolvedConst(:total, start), call((:total,), ADD, (:total, :x))))
    @test only(run_resolved(summed(0), 2.5)) == 2.5
    @test_throws "a name has one type" resolved_procedure(summed(0), example(x=0.0))
    @test_throws "sets `total` to the constant `0`" resolved_procedure(summed(0), example(x=0.0, total=0.0))
    @test agrees(summed(0.0), example(x=0.0, total=0.0), 2.5)
    # A kernel's result has one concrete type for the types of its arguments.
    # An entry of a vector of `Real` has none.
    e = graph(:row, :i, :value)
    entry = RKM.ResolvedMethod(e, (:row, :i), (:value,),
        seq(call((:value,), pure(form_entry, (:row, :i)), (:row, :i))))
    @test_throws "is not one concrete type" resolved_procedure(entry, example(row=Real[1, 2.0], i=1))
end

@testset "indexed storage is one slice step, and storage is ReactiveKernels' decision" begin
    g = graph(:bank, :level, :scale, :row, :total)
    # Zero-based row read, scaled, written back to the same row.
    body = seq(call((:row,), RKM._ReadSlice{1}(0), (:bank, :level)),
        call((:row,), pure(form_scale, (:row, :scale)), (:row, :scale)),
        call((:bank,), RKM._ReplaceSlice{1}(0), (:bank, :level, :row)),
        call((:total,), pure(form_sum, (:row,); want=:total), (:row,)))
    p = RKM.ResolvedMethod(g, (:bank, :level, :scale), (:bank, :total, :row), body)
    proto = example(bank=zeros(2, 3), level=0, scale=1.0)
    q = resolved_procedure(p, proto).procedure
    @test map(typeof, q.body) == [Procedures.ReadSlice, Procedures.Call, Procedures.ReplaceSlice, Procedures.Call]
    @test (q.body[1].dimension, q.body[1].origin) == (1, 0) == (q.body[3].dimension, q.body[3].origin)
    @test Procedures.SLICE_RANGE in Procedures.error_sites(q)
    # The hand-over says nothing about storage; the transform does.
    @test !states_storage(q.body)
    @test states_storage(Procedures.update_in_place(q).body)
    bank = [1.0 2 3; 4 5 6]
    for level in (0, 1)
        @test agrees(p, proto, bank, level, 2.0)
    end
    @test bank == [1.0 2 3; 4 5 6]
    @test_throws ArgumentError Procedures.interpret(q, bank, 2, 2.0)
end

@testset "a runtime-cache slot is reserved without a size" begin
    g = graph(:x, :delta, :take, :slot)
    written = RKM.ResolvedIf(:take, seq(call((:slot,), SHIFT, (:x, :delta))), seq(call((:slot,), SHIFT, (:x, :x))),
        (:slot,))
    like = RKM.ResolvedMethod(g, (:x, :delta, :take), (:slot,), seq(RKM.ResolvedPlaceholder(:slot, :x), written))
    proto = example(x=zeros(2), delta=1.0, take=true)
    q = resolved_procedure(like, proto).procedure
    @test first(q.body) isa Procedures.Reserve && first(q.body).like === :x && first(q.body).size === nothing
    @test agrees(like, proto, [1.0, 2.0], 0.5, true) && agrees(like, proto, [1.0, 2.0], 0.5, false)
    # Without a value of its layout, the slot takes the type of its example.
    alone = RKM.ResolvedMethod(g, (:x, :delta, :take), (:slot,), seq(RKM.ResolvedPlaceholder(:slot), written))
    @test_throws ArgumentError resolved_procedure(alone, proto)
    @test agrees(alone, merge(proto, (; slot=zeros(9))), [1.0, 2.0], 0.5, true)
end

@testset "a mapped kernel is a mapped call" begin
    g = graph(:rows, :scale, :scaled, :qs, :stiffness, :energies, :forces)
    columns = MappedKernel(pure(form_scale, (:row, :scale)); mapped=(true, false))
    p = RKM.ResolvedMethod(g, (:rows, :scale), (:scaled,), seq(call((:scaled,), columns, (:rows, :scale))))
    proto = example(rows=zeros(2, 2), scale=1.0)
    @test only(Procedures.callees(resolved_procedure(p, proto).procedure)) isa Procedures.Mapped
    @test run_resolved(p, [1.0 2; 3 4], 2.0) == ([2.0 4; 6 8],)
    @test agrees(p, proto, [1.0 2; 3 4], 2.0)
    # The kernel runs the mapped call as a loop over the slices, which C++ takes.
    @test compiles(ReactiveKernelMethods.cpp_source(p, proto; name=:mapped_columns))
    # Each field of a mapped tuple is stacked, and the call takes them apart.
    each = MappedKernel(pure(form_ends, (:q, :stiffness)); mapped=(true, false))
    p = RKM.ResolvedMethod(g, (:qs, :stiffness), (:energies, :forces),
        seq(call((:energies, :forces), each, (:qs, :stiffness))))
    proto = example(qs=zeros(2), stiffness=1.0)
    @test run_resolved(p, [1.0, 2.0], 3.0) == ([1.5, 6.0], [-3.0, -6.0])
    @test agrees(p, proto, [1.0, 2.0], 3.0)
end

@testset "a black box stays an open call, however many there are" begin
    calls = Ref(0)
    shift(x, d) = (calls[] += 1; x .+ d)
    oracle = BlackBoxKernel(:shift; native=NativeBinding(shift))
    double = BlackBoxKernel(:double; native=NativeBinding(x -> 2 .* x))
    g = graph(:x, :delta, :count, :y)
    loop = RKM.ResolvedRepeat(:count, nothing, seq(call((:x,), oracle, (:x, :delta))), (:x,))
    p = RKM.ResolvedMethod(g, (:x, :delta, :count), (:x,), seq(loop, call((:x,), double, (:x,))))
    proto = example(x=zeros(2), delta=1.0, count=2)
    lowered = resolved_procedure(p, proto)
    # Building calls nothing.
    @test calls[] == 0
    left_open = Procedures.externals(lowered.procedure)
    @test [c.name for c in left_open] == [:shift, :double]
    @test left_open[1].inputs == [Vector{Float64}, Float64] && left_open[1].outputs == [Vector{Float64}]
    externals = (; shift, double=x -> 2 .* x)
    @test by_form(lowered, [1.0, 2.0, 3.0], 0.5, 3; externals) == run_resolved(p, [1.0, 2.0, 3.0], 0.5, 3)
    # One kernel needs every call closed, and says which one is not.
    @test_throws "needs an RK graph binding for shift" resolved_kernel(p, proto)
    @test_throws ArgumentError resolved_kernel(p, proto; bindings=(; shift=identity, double=identity))
    # A binding closes its call and leaves the other open.
    half = resolved_procedure(p, proto; bindings=(; shift=SHIFT))
    @test [c.name for c in Procedures.externals(half.procedure)] == [:double]
    # An open call has one signature under its name, from the example values.
    twice = RKM.ResolvedMethod(g, (:x, :delta), (:x, :delta),
        seq(call((:x,), oracle, (:x, :delta)), call((:delta,), oracle, (:delta, :delta))))
    @test_throws "two signatures" resolved_procedure(twice, proto)
    unknown = RKM.ResolvedMethod(g, (:x, :delta), (:y,), seq(call((:y,), oracle, (:x, :delta))))
    @test_throws "needs an example value for y" resolved_procedure(unknown, proto)
end

@testset "a method with one host function, cut at it, is one kernel" begin
    # The carried value has a name only the method text would give it: the cut
    # procedure takes and returns it, so its name has to be a port.
    state = Symbol("#state")
    calls = Ref(0)
    shift(x, d) = (calls[] += 1; x .+ d)
    oracle = BlackBoxKernel(:shift; native=NativeBinding(shift))
    g = graph(state, :delta, :count)
    body = seq(call((state,), oracle, (state, :delta)), call((state,), pure(form_scale, (:row, :scale)), (state, :delta)))
    p = RKM.ResolvedMethod(g, (state, :delta, :count), (state,), seq(RKM.ResolvedRepeat(:count, nothing, body, (state,))))
    proto = NamedTuple{(state, :delta, :count)}((zeros(2), 1.0, 2))
    # This test set took 84.6 s in its first run. Each part is timed, and the
    # times are printed, so that a run says where they go.
    seconds = Pair{String,Float64}[]
    function timed(f, part)
        local value
        spent = @elapsed(value = f())
        i = findfirst(s -> first(s) == part, seconds)
        i === nothing ? push!(seconds, part => spent) : (seconds[i] = part => last(seconds[i]) + spent)
        value
    end
    lowered = timed(() -> resolved_procedure(p, proto), "the form")
    cut = timed(() -> Procedures.cut_at(lowered.procedure, :shift), "the cut")
    @test cut.callee.name === :shift && isempty(Procedures.externals(cut.procedure))
    @test all(plain, cut.procedure.inputs)
    closed = timed(() -> Procedures.update_in_place(cut.procedure), "the storage")
    kernel = timed(() -> prepare(ReactiveKernels.KernelSpec(closed); want=:result), "the kernel")
    for count in (0, 1, 4)
        calls[] = 0
        expected = timed(() -> only(run_resolved(p, [1.0, 2.0, 3.0], 0.5, count)), "the interpreter's runs")
        made = calls[]
        calls[] = 0
        @test timed(() -> Procedures.run_cut(kernel, cut, shift, [1.0, 2.0, 3.0], 0.5, count),
            "the cut kernel's runs") == expected
        @test calls[] == made == count
    end
    # The route ReactiveKernels names for C++ with kernels and one host call.
    source = timed("the C++ source") do
        ReactiveKernels.cpp_source(ReactiveKernels.KernelSpec(closed); want=:result, runtime=:portable,
            name=:shift_cut)
    end
    @test source isa String && occursin("shift_cut", source)
    # The printed source is a C++17 translation unit as it stands.
    @test timed(() -> compiles(source), "the C++ compiler")
    @info "A method cut at one host call, seconds: " *
        join((string(part, " ", round(spent; digits=1)) for (part, spent) in seconds), ", ")
end

@testset "a method with two host functions, one in the test of a loop, is cut at both" begin
    # The shape of Riemannian HMC's implicit step: one host call decides
    # whether the loop goes on, and its body makes another.
    tests, moves = Ref(0), Ref(0)
    below(x, limit) = (tests[] += 1; sum(x) < limit)
    shift(x, d) = (moves[] += 1; x .+ d)
    more = BlackBoxKernel(:below; native=NativeBinding(below))
    move = BlackBoxKernel(:shift; native=NativeBinding(shift))
    g = graph(:x, :delta, :limit, :running)
    loop = RKM.ResolvedWhile(seq(call((:running,), more, (:x, :limit))), :running,
        seq(call((:x,), move, (:x, :delta))), (:x, :running))
    p = RKM.ResolvedMethod(g, (:x, :delta, :limit), (:x,), seq(loop))
    proto = example(x=zeros(2), delta=1.0, limit=1.0, running=true)
    lowered = resolved_procedure(p, proto)
    @test only(lowered.procedure.body) isa Procedures.While
    cut = Procedures.cut_at(lowered.procedure, :below, :shift)
    @test [c.callee.name for c in cut.calls] == [:below, :shift]
    @test isempty(Procedures.externals(cut.procedure))
    closed = Procedures.update_in_place(cut.procedure)
    kernel = prepare(ReactiveKernels.KernelSpec(closed); want=:result)
    # No pass, one pass, and six.
    for limit in (0.0, 4.0, 9.0)
        tests[] = moves[] = 0
        expected = only(run_resolved(p, [1.0, 2.0], 0.5, limit))
        made = (tests[], moves[])
        tests[] = moves[] = 0
        @test Procedures.run_cut(kernel, cut, (; below, shift), [1.0, 2.0], 0.5, limit) == expected
        @test (tests[], moves[]) == made
        @test made[1] == made[2] + 1
    end
    @test compiles(ReactiveKernels.cpp_source(ReactiveKernels.KernelSpec(closed); want=:result, runtime=:portable,
        name=:implicit_cut))
end

@testset "the scheduler's lists are passed for the form to check" begin
    g = graph(:x, :delta, :count)
    loop(carried) = RKM.ResolvedMethod(g, (:x, :delta, :count), (:x,),
        seq(RKM.ResolvedRepeat(:count, nothing, seq(call((:x,), ADD, (:x, :delta))), carried)))
    proto = example(x=0.0, delta=0.5, count=3)
    @test only(resolved_procedure(loop((:x,)), proto; hints=true).procedure.body).carried == [:x]
    @test only(resolved_procedure(loop(()), proto).procedure.body).carried === nothing
    # A list that lacks a name the loop carries is refused by ReactiveKernels.
    @test_throws Procedures.ProcedureError resolved_procedure(loop(()), proto; hints=true)
end

@testset "a transition gives its form under its public output names" begin
    s = halving_transition()
    lowered = resolved_procedure(s)
    @test lowered.procedure.output_names == [:accepted, :tries, :step]
    @test Procedures.interpret(lowered.procedure, 1.0, 3) == (; accepted=true, tries=3, step=0.125)
    @test resolved_procedure(s; outputs=(:tries, :step)).procedure.output_names == [:tries, :step]
    @test_throws ArgumentError resolved_procedure(s; outputs=:unknown)
    @test_throws ArgumentError resolved_procedure(s.program, s.prototypes; output_names=(:a, :b))
end

end
