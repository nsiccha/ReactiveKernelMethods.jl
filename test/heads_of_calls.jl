using Test, ReactiveKernelMethods
import ReactiveKernels

# What is called can be an expression, as `scaled(u)` in `scaled(u)(v)`. A method computes no function from a value of its
# own, so a line with a quantity in what is called is refused where the method is built, in an update and in an equation.
# The module below has a value under the name of each quantity: without the refusal the line would read that one, and give
# another number than Julia. A line whose called expression reads the module's names alone is built, and so is every line in
# a kernel without methods. The lines stand in a plain function with the same arguments too, which has Julia's value.
module HeadsOfCalls
using ReactiveKernelMethods: @kernel

# The module's values of the names of three quantities, and two names that only the module has.
const u, k, n = 100.0, 1, 50.0
const K, J = 3.0, 2
const steps = ((a, b) -> a + b, (a, b) -> a * b)
scaled(a) = b -> a * b

# The line, Julia's value, and what the refusal names: the call, and the quantity in what it calls.
const REFUSED = (
    returned_function = (:(x = scaled(u)(v)), 12.0, :(scaled(u)(v)), :u),
    of_table = (:(x = steps[k](u, v)), 12.0, :(steps[k](u, v)), :k),
    written_out = (:(x = (y -> y * u)(v)), 12.0, :((y -> y * u)(v)), :u),
    of_broadcast = (:(x = sum((y -> y * u).(w))), 48.0, :((y -> y * u).(w)), :u),
    # The line reads the quantity itself as well.
    of_broadcast_beside = (:(x = sum((y -> y * u).(w) .+ u)), 56.0, :((y -> y * u).(w)), :u),
    of_array = (:(x = sum((i -> 2 .* w)(1))), 24.0, :((i -> 2 .* w)(1)), :w),
    of_array_beside = (:(x = sum((i -> 2 .* w)(1)) + w[1]), 28.0, :((i -> 2 .* w)(1)), :w),
    in_a_choice = (:(x = v > 0.0 ? scaled(u)(v) : 0.0), 12.0, :(scaled(u)(v)), :u))
const BUILT = (
    # The argument of the function has the name of the quantity.
    own_name = (:(x = (u -> u + 1.0)(v)), 4.0),
    # These read the module's names alone.
    module_function = (:(x = scaled(K)(v)), 9.0),
    module_table = (:(x = steps[J](u, v)), 12.0),
    module_broadcast = (:(x = sum((y -> y * K).(w))), 36.0))
for (name, (line,)) in (pairs(REFUSED)..., pairs(BUILT)...)
    @eval @kernel $name(u, k, v, w, x) = begin
        go!() = begin
            $line
        end
    end
    # The same as an equation of a state.
    @eval @kernel $(Symbol(:equation_, name))(u, k, v, w, x) = begin
        made = $(line.args[2])
        go!() = begin
            x = made
        end
    end
    @eval $(Symbol(:julia_, name))(u, k, v, w, x) = begin
        $line
        x
    end
end

# A step in what is called, and one among the arguments of such a call.
@kernel beside_steps(n, x) = begin
    tick!() = begin
        n += 1.0
        return n
    end
    in_the_head!() = begin
        x = scaled(tick!())(n)
    end
    after_the_head!() = begin
        x = scaled(n)(tick!())
    end
    after_a_written_function!() = begin
        x = (y -> y * n)(tick!())
    end
end

# Kernels without methods, whose arguments have the names of the module's values.
@kernel plain_function(u, v) = begin
    out = scaled(u)(v)
end
@kernel plain_table(u, k, v) = begin
    out = steps[k](u, v)
end
@kernel plain_written(u, v) = begin
    out = (y -> y * u)(v)
end
@kernel calls_plain(a, v, x) = begin
    function!() = begin
        made = zero(v)
        made = plain_function(a, v)
        x = made
    end
    table!() = begin
        made = zero(v)
        made = plain_table(a, 2, v)
        x = made
    end
    written!() = begin
        made = zero(v)
        made = plain_written(a, v)
        x = made
    end
end
end

@testset "a value of the method in what is called" begin
    H = HeadsOfCalls
    inputs = (; u=4.0, k=2, v=3.0, w=[4.0, 8.0], x=0.0)
    build(state, update, given) = compile_state_transition(state, update, deepcopy(given); outputs=(:x,))
    both_values(method) = only(values(run!(method))), only(values(transition!(prepare_julia(method))))
    computed_from(call, name) = "the function that `$(ReactiveKernelMethods._statement_said(call))` calls is computed from " *
        "`$name`, a value of the method here. The build computes no function from a value. Write the function's text in the " *
        "place of the call, or call a function of the module that takes `$name` as an argument"
    @testset "refused: $name" for (name, (_, value, call, quantity)) in pairs(H.REFUSED)
        @test getfield(H, Symbol(:julia_, name))(values(deepcopy(inputs))...) == value
        @test_throws computed_from(call, quantity) build(getfield(H, name), :go!, inputs)
        @test_throws computed_from(call, quantity) build(getfield(H, Symbol(:equation_, name)), :go!, inputs)
    end
    @testset "built: $name" for (name, (_, value)) in pairs(H.BUILT)
        @test getfield(H, Symbol(:julia_, name))(values(deepcopy(inputs))...) == value
        @test both_values(build(getfield(H, name), :go!, inputs)) == (value, value)
        @test both_values(build(getfield(H, Symbol(:equation_, name)), :go!, inputs)) == (value, value)
    end
    @testset "beside a step" begin
        beside(update) = build(H.beside_steps, update, (; n=1.0, x=0.0))
        @test_throws "is computed with `tick!`, a function of the method here" beside(:in_the_head!)
        @test_throws computed_from(:(scaled(n)(tick!())), :n) beside(:after_the_head!)
        @test_throws computed_from(:((y -> y * n)(tick!())), :n) beside(:after_a_written_function!)
    end
    @testset "a kernel without methods, $update" for (update, kernel, given) in ((:function!, H.plain_function, (; u=4.0, v=3.0)),
            (:table!, H.plain_table, (; u=4.0, k=2, v=3.0)), (:written!, H.plain_written, (; u=4.0, v=3.0)))
        @test ReactiveKernels.prepare(kernel; have=keys(given), want=:out)(values(given)...) == 12.0
        @test both_values(build(H.calls_plain, update, (; a=4.0, v=3.0, x=0.0))) == (12.0, 12.0)
    end
end
