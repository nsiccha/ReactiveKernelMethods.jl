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
    of_an_array_with_numbers = :(x = sum(ifelse.(a .<= w .< 2.0, w, 0.0))),
    # The name has no shape but that of the comparison.
    of_a_mask = quote
        mask = 0.0 .< w .< b
        x = sum(w .* mask)
    end)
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
# A later operand is computed only where the comparisons before it hold. `limit` has no value for a negative `a`, and
# `rows` no entry 0 and none after its last. A method and the field of an entry stand in front of the line that reads them.
const SKIPPED = (
    last = :(x = 0.0 < a < limit() ? 1.0 : 2.0),
    in_the_middle = :(x = 0.0 < a < limit() < b ? 1.0 : 2.0),
    twice = :(x = 0.0 < a < limit() < b + limit() ? 1.0 : 2.0),
    of_an_expression = :(x = 0.0 < 2a < 4 * limit() ? 1.0 : 2.0),
    in_condition = :(if 0.0 < a < limit()
        x = 1.0
    else
        x = 2.0
    end),
    of_an_entry = :(x = 0 < k < rows[k].mu ? 1.0 : 2.0),
    of_an_entry_after = :(x = 0 < k < 3 < rows[k].mu ? 1.0 : 2.0),
    # The build knows the length and takes one arm.
    of_a_choice = quote
        inside = 0.0 < a < (length(w) > 0 ? sqrt(a) : b)
        x = inside ? 1.0 : 2.0
    end,
    of_a_choice_in_a_line = :(x = 0.0 < a < (length(w) > 0 ? sqrt(a) : b) < 9.0 ? 1.0 : 2.0),
    of_a_choice_with_a_method = :(x = 0.0 < a < (length(w) > 0 ? limit() : b) ? 1.0 : 2.0),
    # What the `let` binds comes to stand in front of the line too.
    inside_a_let = :(x = let v = 2a; 0.0 < v < 4 * limit() end ? 1.0 : 2.0))
for (name, line) in pairs(SKIPPED)
    @eval @kernel $(Symbol(:skips_, name))(a, b, k, w, rows, x) = begin
        limit() = sqrt(a)
        go!() = begin
            $line
        end
    end
    @eval $(Symbol(:julia_skips_, name))(a, b, k, w, rows, x) = begin
        limit() = sqrt(a)
        $line
        x
    end
end
# A function of `bindings` in a later operand, with a method behind it and as the last, and a chain with operators of both
# kinds.
@kernel bound_chain(a, b, x) = begin
    limit() = 4.0 + sqrt(a)
    go!() = begin
        x = 0.0 < a < given(b) < limit() ? 1.0 : 2.0
    end
end
# The last operand is such a call of a method's value, and the `if` statement to write where it is one of a name alone.
@kernel bound_last(a, b, x) = begin
    limit() = 4.0 + sqrt(a)
    of_a_method!() = begin
        x = 0.0 < a < given(limit()) ? 1.0 : 2.0
    end
    with_an_if!() = begin
        if 0.0 < a
            top = given(b)
            x = a < top ? 1.0 : 2.0
        else
            x = 2.0
        end
    end
end
@kernel refused_chain(a, b, x) = begin
    of_bindings!() = begin
        x = 0.0 < a < given(b) ? 1.0 : 2.0
    end
    of_both_kinds!() = begin
        inside = 0.0 < a .< b
        x = inside ? 1.0 : 2.0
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
    # Beside these, `k = 3` is past the last entry, and only one of the texts asks for that before it reads the entry.
    skipped = [(name, a, k) for name in keys(C.SKIPPED) for (a, k) in ((0.25, 1), (4.0, 2), (-1.0, 0), (-1.0, -1))]
    @testset "a later operand is skipped: $name, $a, $k" for (name, a, k) in [skipped; (:of_an_entry_after, 0.25, 3)]
        numbers = (; a, b=0.75, k, w=[1.0])
        value = getfield(C, Symbol(:julia_skips_, name))(numbers..., [(; mu=5.0), (; mu=1.0)], 0.0)
        @test both_values(getfield(C, Symbol(:skips_, name)), (; numbers..., rows=(; mu=[5.0, 1.0]), x=0.0)) == (value, value)
    end
    inputs = (; a=1.0, b=2.0, x=0.0)
    @test_throws "write the bound call to given as a direct field equation or inside an if statement" compile_state_transition(
        C.refused_chain, :of_bindings!, inputs; outputs=(:x,), bindings=(; given=b -> 2b))
    @test_throws "cannot infer sampler layout for inside" compile_state_transition(C.refused_chain, :of_both_kinds!, inputs;
        outputs=(:x,))
    # The chain holds, its first comparison does not, and its last does not.
    @testset "a function of `bindings` before a method, $a and $b" for (a, b, value) in
            ((1.0, 2.0, 1.0), (-1.0, 2.0, 2.0), (1.0, 3.0, 2.0))
        method = compile_state_transition(C.bound_chain, :go!, (; a, b, x=0.0); outputs=(:x,), bindings=(; given=b -> 2b))
        @test (only(values(run!(method))), only(values(transition!(prepare_julia(method))))) == (value, value)
    end
    @testset "a function of `bindings` last: $update, $a" for update in (:of_a_method!, :with_an_if!), (a, value) in
            ((1.0, 1.0), (-1.0, 2.0), (100.0, 2.0))
        method = compile_state_transition(C.bound_last, update, (; a, b=2.0, x=0.0); outputs=(:x,), bindings=(; given=b -> 2b))
        @test (only(values(run!(method))), only(values(transition!(prepare_julia(method))))) == (value, value)
    end
    # An equation of a state gives an entry no name of its own there, since it would be read on every path.
    @test_throws "`(rows[k]).mu` stands inside a larger expression; give the entry a name first" Core.eval(C,
        :(@kernel entry_in_an_equation(k, rows, x) = begin
            ok = 0 < k < rows[k].mu
            go!() = (x = ok ? 1.0 : 2.0)
        end))
    for (a, b, value) in ((1.0, 2.0, 1.0), (-1.0, 2.0, 2.0), (1.0, 0.5, 0.5))
        @test both_values(C.in_an_equation, (; a, b, x=0.0)) == (value, value)
    end
end
