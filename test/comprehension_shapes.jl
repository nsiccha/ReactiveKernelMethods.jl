using Test, ReactiveKernelMethods

# A name that a comprehension alone gives its value, as `picked = [d[p[k]] for k in eachindex(p)]`, has the shape of the
# ranges and the type of the cell. Every line below is that of a method, which returns the name, and that of Julia.
module ComprehensionShapes
using ReactiveKernelMethods: @kernel

const LINES = (
    of_entries = :(made = [2 * d[k] for k in eachindex(d)]),
    at_an_index = :(made = [d[p[k]] for k in eachindex(p)]),
    over_an_array = :(made = [x + 1 for x in d]),
    two_ranges = :(made = [A[i, j] + d[j] for i in axes(A, 1), j in axes(A, 2)]),
    over_all_entries = :(made = [A[i] for i in eachindex(A)]),
    of_conditions = :(made = [d[k] > 1 for k in eachindex(d)]),
    of_whole_numbers = :(made = [p[k] + 1 for k in eachindex(p)]),
    with_a_number = :(made = [d[k] > 1 ? d[k] : 0.0 for k in eachindex(d)]),
    with_a_typed_zero = :(made = [on[k] && p[k] > 1 ? d[p[k]] : zero(eltype(d)) for k in eachindex(p)]),
    with_a_typed_one = :(made = [on[k] ? d[k] : one(eltype(A)) for k in eachindex(d)]),
    of_another = quote
        doubled = [2 * d[k] for k in eachindex(d)]
        made = [doubled[k] + d[k] for k in eachindex(doubled)]
    end,
    with_a_named_zero = quote
        none = zero(eltype(d))
        made = [on[k] ? d[k] : none for k in eachindex(d)]
    end)
for (name, line) in pairs(LINES)
    @eval @kernel $name(d, p, on, A) = begin
        go() = begin
            $line
            return made
        end
    end
    @eval $(Symbol(:julia_, name))(d, p, on, A) = begin
        $line
        made
    end
end
# The run gives `n`, so the build cannot know how long this is.
@kernel counted(d, n) = begin
    go() = begin
        made = [2.0 * k for k in 1:n]
        return made
    end
end
end

@testset "a comprehension has the shape of its ranges" begin
    C = ComprehensionShapes
    @testset "$name, $T" for name in keys(C.LINES), T in (Float64, Float32)
        inputs = (; d=T[1, 2, 3], p=[3, 1, 2], on=[true, false, true], A=T[1 2 3; 4 5 6])
        name === :with_a_number && T === Float32 && continue    # its arms are numbers of two types
        value = getfield(C, Symbol(:julia_, name))(inputs...)
        s = compile_state_transition(getfield(C, name), :go, inputs; outputs=(:made,))
        for made in (only(values(run!(s))), only(values(transition!(prepare_julia(s)))))
            @test made == value
            @test typeof(made) === typeof(value)
        end
    end
    @test_throws "cannot infer sampler layout for made" compile_state_transition(C.counted, :go, (; d=[1.0], n=2);
        outputs=(:made,))
end
