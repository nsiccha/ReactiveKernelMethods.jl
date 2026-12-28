using Test, ReactiveKernelMethods

# A chained comparison, as `0.0 < a < b`. Julia's parser gives it as one expression, with the operators among the operands.
# Every line below is the line of an update, and that of a plain function with the same arguments, whose value the update
# has to give.
module ChainedComparisons
using ReactiveKernelMethods: @kernel

below(u, v) = u < v
const LINES = (
    in_choice = :(x = 0.0 < a < b ? 1.0 : 2.0),
    in_condition = :(if 0.0 < a < b
        x = 1.0
    else
        x = 2.0
    end),
    with_a_name = quote
        inside = 0.0 < a < b
        x = inside ? 1.0 : 2.0
    end,
    of_expressions = :(x = a - 1.0 < 2a <= a + b ? 1.0 : 2.0),
    of_four = :(x = 0.0 <= a < b < 3.0 ? 1.0 : 2.0),
    of_several_kinds = :(x = a == a <= b != 5.0 ? 1.0 : 2.0),
    of_a_field = :(x = 0.0 < p.lower < b ? 1.0 : 2.0),
    in_a_call = :(x = ifelse(0.0 < a < b, 1.0, 2.0)),
    beside_a_function = :(x = below(a, b) && 0.0 < a < b ? 1.0 : 2.0),
    of_entries = :(x = sum(0.0 < v < b ? v : 0.0 for v in w)),
    in_a_loop = quote
        for i in 1:3
            if a < w[i] < b
                x = x + w[i]
            end
        end
    end,
    of_an_array = :(x = sum(w .* (0.0 .< w .< b))),
    of_an_array_with_numbers = :(x = sum(ifelse.(a .<= w .< 2.0, w, 0.0))))
for (name, line) in pairs(LINES)
    @eval @kernel $name(a, b, p, w, x) = begin
        go!() = begin
            $line
        end
    end
    @eval $(Symbol(:julia_, name))(a, b, p, w, x) = begin
        $line
        x
    end
end
# In the equation of a state.
@kernel in_an_equation(a, b, x) = begin
    height = 0.0 < a < b ? a : b
    go!() = begin
        x = height
    end
end
end

@testset "a chained comparison has Julia's value" begin
    C = ChainedComparisons
    both_values(state, inputs) = begin
        method = compile_state_transition(state, :go!, inputs; outputs=(:x,))
        only(values(run!(method))), only(values(transition!(prepare_julia(method))))
    end
    # The chain holds, its first comparison does not, and its last does not.
    three(b) = (; b, p=(; lower=1.0), w=[0.5, 1.5, 2.5], x=0.0)
    @testset "$name, $a and $b" for name in keys(C.LINES), (a, b) in ((1.0, 2.0), (-1.0, 2.0), (1.0, 0.5))
        inputs = (; a, three(b)...)
        value = getfield(C, Symbol(:julia_, name))(values(deepcopy(inputs))...)
        @test both_values(getfield(C, name), deepcopy(inputs)) == (value, value)
    end
    for (a, b, value) in ((1.0, 2.0, 1.0), (-1.0, 2.0, 2.0), (1.0, 0.5, 0.5))
        @test both_values(C.in_an_equation, (; a, b, x=0.0)) == (value, value)
    end
end
