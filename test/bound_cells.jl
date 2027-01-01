using Test, ReactiveKernelMethods
import ReactiveKernelsJAX
import Enzyme
using DifferentiationInterface: AutoEnzyme
using ReactiveKernels: ad_value_and_gradient_kernel

# A comprehension whose cell calls a function of `bindings`, as `out = [twice(v[j]) for j in eachindex(v)]`. The cell can
# run over one or two ranges, read its index from an array, make a choice, and read the fields of a record. The value is
# that of the same line in Julia, in the interpreter, in compiled Julia and in JAX, where the cells are mapped and no
# loop is left.
module BoundCells
using ReactiveKernelMethods: @kernel

@kernel double(x) = begin
    y = 2x
end
@kernel triple(x) = begin
    y = 3x
end
@kernel both(x, w) = begin
    a = x + w
    b = x * w
    return a, b
end
# A kernel of this module under a name that `bindings` has too.
@kernel hidden(x) = begin
    y = 100x
end

const LINES = (
    one_range = :(out = [twice(v[j]) for j in eachindex(v)]),
    two_ranges = :(M = [twice(A[i, j]) for i in axes(A, 1), j in axes(A, 2)]),
    an_index = :(out = [twice(v[at[j]]) for j in eachindex(at)]),
    in_choice = :(out = [v[j] > 1 ? twice(v[j]) : v[j] for j in eachindex(v)]),
    record = quote
        terms = [pair(v[j], 1.5) for j in eachindex(v)]
        out = [t.a for t in terms] .+ 10 .* [t.b for t in terms]
    end,
    record_two_ranges = quote
        terms = [pair(A[i, j], v[j]) for i in axes(A, 1), j in axes(A, 2)]
        M = [t.a for t in terms] .+ 10 .* [t.b for t in terms]
    end,
    record_at_an_index = quote
        terms = [pair(v[at[j]], A[1, j]) for j in eachindex(at)]
        out = [t.a for t in terms] .- [t.b for t in terms]
    end,
    sum_in_the_cell = :(out = [sum([twice(A[i, j]) for i in axes(A, 1)]) for j in axes(A, 2)]),
    two_functions = :(out = [twice(v[j]) + thrice(v[j]) for j in eachindex(v)]),
    of_a_call = :(out = [twice(thrice(v[j])) for j in eachindex(v)]),
    beside_the_module = :(out = [hidden(v[j]) + double(v[j]) for j in eachindex(v)]))
for (name, line) in pairs(LINES)
    @eval @kernel $name(v, A, at, out, M) = begin
        go!() = begin
            $line
        end
    end
    @eval $(Symbol(:julia_, name))((; v, A, at, out, M), (; twice, thrice, pair, hidden)) = begin
        $line
        (; out, M)
    end
end

# Sums over such cells, for a derivative in `c`.
@kernel square_plus(x) = begin
    y = x * x + 1
end
@kernel products(x, w) = begin
    a = x * w
    b = x + w * w
    return a, b
end
@kernel sums(v, A, at) = begin
    one_range(; c) = begin
        cells = [f(c[j]) for j in eachindex(c)]
        total = sum(v .* cells)
        return total
    end
    at_an_index(; c) = begin
        cells = [at[j] > 1 ? f(c[at[j]]) : c[at[j]] for j in eachindex(at)]
        total = sum(v .* cells)
        return total
    end
    two_ranges(; c) = begin
        pairs = [pair(A[i, j], c[j]) for i in axes(A, 1), j in axes(A, 2)]
        total = sum([p.a for p in pairs] .* [p.b for p in pairs])
        return total
    end
end
# What stays refused: a call that stands in a generator, and not in the cell of a comprehension.
@kernel refused(v, total) = begin
    summed!() = begin
        total = sum(twice(x) for x in v)
    end
    stacked!() = begin
        total = sum([twice(x) for x in v])
    end
    a_generator!() = begin
        v = [sum(twice(x * y) for x in v) for y in v]
    end
end
end

@testset "a function of `bindings` in the cell of a comprehension" begin
    C = BoundCells
    inputs = (; v=[1.0, 2.0, 3.0], A=[1.0 2.0 3.0; 4.0 5.0 6.0], at=[3, 1, 2], out=zeros(3), M=zeros(2, 3))
    bindings = (; twice=C.double, thrice=PureKernel(C.triple; have=(:x,), want=:y),
        pair=PureKernel(C.both; have=(:x, :w), want=(; a=:a, b=:b)), hidden=C.double)
    in_julia = (; twice=x -> 2x, thrice=x -> 3x, pair=(x, w) -> (; a=x + w, b=x * w), hidden=x -> 2x)
    of(name) = name in (:two_ranges, :record_two_ranges) ? :M : :out
    build(state, output, inputs, bindings) = compile_state_transition(state, :go!, inputs; outputs=(output,),
        bindings)
    # The functions that the lines of a case call.
    called(name) = NamedTuple{Tuple(f for f in keys(bindings) if occursin("$f(", string(C.LINES[name])))}(bindings)
    both_values(s) = (only(values(run!(s))), only(values(transition!(prepare_julia(s)))))
    # `beside_the_module` calls `double` by its name in Julia, where a kernel is no function.
    expected(name) = name === :beside_the_module ? 4 .* inputs.v :
        getfield(getfield(C, Symbol(:julia_, name))(deepcopy(inputs), in_julia), of(name))
    @testset "$name" for name in keys(C.LINES)
        s = build(getfield(C, name), of(name), deepcopy(inputs), called(name))
        value = expected(name)
        @test value != getfield(inputs, of(name))
        @test both_values(s) == (value, value)
        @test check_program(s) === s
        text = sprint(io -> write(io, jax_source(s)))
        @test occursin("vmap", text)
        @test !any(loop -> occursin(loop, text), ("fori_loop", "while_loop", "lax.scan", "lax.map"))
    end
    # The equations of a kernel stand in the loop over the cells, which writes into the method's own array.
    bytes(c) = (transition!(c); transition!(c); @allocated transition!(c))
    @testset "$name allocates nothing" for name in keys(C.LINES)
        c = prepare_julia(build(getfield(C, name), of(name), deepcopy(inputs), called(name)))
        # Before 0.2.525, ReactiveKernels makes a new array at every call where the kernel in the cell takes two arguments, for
        # a kernel of the module too.
        before = pkgversion(ReactiveKernelMethods.ReactiveKernels) < v"0.2.525"
        @test Base.invokelatest(bytes, c) == 0 broken=(before && name in (:record_two_ranges, :record_at_an_index))
    end
    # A binding that takes some of a kernel's results, or gives them other names, calls the kernel that was prepared for it.
    @testset "the results of a binding: $want" for want in ((; a=:a, b=:b), (; a=:b, b=:a))
        s = build(C.record_two_ranges, :M, deepcopy(inputs), (; pair=PureKernel(C.both; have=(:x, :w), want)))
        sums, products = inputs.A .+ inputs.v', inputs.A .* inputs.v'
        value = want.a === :a ? sums .+ 10 .* products : products .+ 10 .* sums
        @test both_values(s) == (value, value)
    end
    # One text gives two methods that call different functions, in either order.
    @testset "the function is that of the build" for (twice, factor) in ((C.triple, 3), (C.double, 2), (C.triple, 3))
        s = build(C.one_range, :out, deepcopy(inputs), (; twice))
        @test both_values(s) == (factor .* inputs.v, factor .* inputs.v)
    end
    # Whatever its cell calls, a comprehension is no equation of a state.
    @test_throws "a kernel update cannot use `[twice(v[j]) for j = eachindex(v)]` on the right of a state equation" @eval C begin
        @kernel of_a_state(v, out) = begin
            cells = [twice(v[j]) for j in eachindex(v)]
            go!() = begin
                out = cells .+ 1
            end
        end
    end
    @test_throws "the cell of a comprehension calls twice, a function given in `bindings`, and holds a generator; write the generator " *
        "as a comprehension" compile_state_transition(C.refused, :a_generator!, (; inputs.v, total=0.0); outputs=(:v,),
        bindings=(; twice=C.double))
    # The value and the slope in `c`, which are written out here.
    @testset "the derivative through the cells: $name" for (name, value, slope) in (
            (:one_range, (v, A, c) -> sum(v .* (c .^ 2 .+ 1)), (v, A, c) -> 2 .* v .* c),
            (:at_an_index, (v, A, c) -> v[1] * (c[3]^2 + 1) + v[2] * c[1] + v[3] * (c[2]^2 + 1),
                (v, A, c) -> [v[2], 2 * v[3] * c[2], 2 * v[1] * c[3]]),
            (:two_ranges, (v, A, c) -> sum(A[i, j] * c[j] * (A[i, j] + c[j]^2) for i in 1:2, j in 1:3),
                (v, A, c) -> [sum(A[i, j]^2 + 3 * A[i, j] * c[j]^2 for i in 1:2) for j in 1:3]))
        v, c = [0.5, -1.0, 2.0], [0.3, -0.7, 1.1]
        functions = name === :two_ranges ? (; pair=PureKernel(C.products; have=(:x, :w), want=(; a=:a, b=:b))) : (; f=C.square_plus)
        kernel = resolved_kernel(compile_state_transition(C.sums, name, (; v, inputs.A, inputs.at, c); outputs=(:total,),
            bindings=functions))
        slope_of = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active=:c, want=:result)
        total, gradient = Base.invokelatest(slope_of, v, inputs.A, inputs.at, c)
        @test total ≈ value(v, inputs.A, c)
        @test gradient ≈ slope(v, inputs.A, c)
    end
    # A function of Julia that is no kernel. ReactiveKernels translates a simple one for JAX, and refuses one that holds a
    # value of its own.
    @testset "a function that is no kernel" begin
        offset = 0.5
        s = build(C.one_range, :out, deepcopy(inputs), (; twice=x -> 2x + offset))
        @test both_values(s) == ([2.5, 4.5, 6.5], [2.5, 4.5, 6.5])
        @test_throws "has no JAX translation" jax_source(s)
        s = build(C.one_range, :out, deepcopy(inputs), (; twice=x -> 2x))
        @test both_values(s) == ([2.0, 4.0, 6.0], [2.0, 4.0, 6.0])
        @test occursin("vmap", sprint(io -> write(io, jax_source(s))))
    end
    @testset "refused: $update" for update in (:summed!, :stacked!)
        @test_throws "write the bound call to twice as a direct field equation or inside an if statement" compile_state_transition(
            C.refused, update, (; inputs.v, total=0.0); outputs=(:total,), bindings=(; twice=C.double))
    end

    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run these methods in JAX"
    else
        written(x::AbstractVector) = "[" * join(x, ", ") * "]"
        written(x::AbstractMatrix) = "[" * join((written(row) for row in eachrow(x)), ", ") * "]"
        mktempdir() do dir
            open(joinpath(dir, "cases.py"), "w") do io
                println(io, "GIVEN = {", join(("\"$n\": $(written(x))" for (n, x) in pairs(inputs)), ", "), "}")
                println(io, "EXPECTED = {", join(("\"$n\": $(written(expected(n)))" for n in keys(C.LINES)), ", "), "}")
            end
            for name in keys(C.LINES)
                write(joinpath(dir, "$name.py"), jax_source(build(getfield(C, name), of(name), deepcopy(inputs), called(name))))
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__, "bound_cells.py")) $dir`; stdout, stderr))
        end
    end
end
