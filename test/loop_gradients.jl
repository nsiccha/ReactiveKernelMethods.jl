module LoopGradients

# The gradient of a log density with a loop whose step reads the array of the pass before in another order than it fills
# the new one. ReactiveKernels up to 0.2.404 filled that array in place, so from the second pass on a step read entries
# that it had already written, and the value and the gradient were wrong without an error. The pinned commit has the
# repair. Every number is compared with the closed form.
using Test, ReactiveKernelMethods
using ReactiveKernels: @kernel, @traceable, prepare, prepare_nonallocating, ad_value_and_gradient_kernel
using DifferentiationInterface: AutoEnzyme
import Enzyme
import ReactiveKernelMethods as RKM

const Given = NamedTuple{(:weights, :passes),Tuple{Vector{Float64},Int}}
@traceable function reversed(x, n)
    v = copy(x)
    for _ in 1:n
        v = view(v, length(v):-1:1) .+ 1.0
    end
    v
end
@traceable function transposed(x, n)
    m = copy(reshape(x, 2, 2))
    for _ in 1:n
        m = transpose(m) .+ 1.0
    end
    vec(m)
end
@kernel reversed_density(position::Vector{Float64}, given::Given) = begin
    moved = reversed(position, given.passes)
    logdensity::Float64 = -sum(given.weights .* moved .* moved) / 2
end
@kernel transposed_density(position::Vector{Float64}, given::Given) = begin
    moved = transposed(position, given.passes)
    logdensity::Float64 = -sum(given.weights .* moved .* moved) / 2
end
const REVERSED = ad_value_and_gradient_kernel(reversed_density, AutoEnzyme(); active=:position, want=:logdensity)
const TRANSPOSED = ad_value_and_gradient_kernel(transposed_density, AutoEnzyme(); active=:position, want=:logdensity)
@kernel reversed_target(position, given) = begin
    joint = REVERSED(position, given)
    logdensity = joint[1]
    gradient = joint[2]
end
@kernel transposed_target(position, given) = begin
    joint = TRANSPOSED(position, given)
    logdensity = joint[1]
    gradient = joint[2]
end

# After n passes the array is the position moved n times, plus n, and moving it twice gives it back.
function closed_form(move, x, (; weights, passes))
    moves(y) = isodd(passes) ? move(y) : y
    moved = moves(x) .+ passes
    -sum(weights .* moved .^ 2) / 2, -moves(weights .* moved)
end
agrees((value, gradient), (v, g)) = isapprox(value, v; rtol=1e-12) && isapprox(gradient, g; rtol=1e-12)

const HAVE, WANT = (:position, :given), (:logdensity, :gradient)
@testset "a density whose loop reads its array $label" for (label, target, move) in (
        ("in reverse", reversed_target, reverse),
        ("transposed", transposed_target, x -> vec(permutedims(reshape(x, 2, 2)))))
    positions = ([0.3, -0.4, 0.2, 0.7], [1.1, 0.6, -0.9, 0.25])
    given(passes) = (; weights=[0.5, 1.0, 2.0, 1.5], passes)
    example = first(positions)
    program = prepare_nonallocating(prepare(target; want=WANT), copy(example), given(2))
    call = RKM.ResolvedCall(WANT, PureKernel(target; have=HAVE, want=WANT), HAVE)
    method = RKM.ResolvedMethod(MethodGraph([Quantity(name) for name in (HAVE..., WANT...)]), HAVE, WANT,
        RKM.ResolvedSequence(call))
    compiled = prepare_julia(method, (; position=copy(example), given=given(2), logdensity=0.0, gradient=zero(example)))
    # The storage of a call is used again by the next one.
    for passes in (2, 1, 2), x in positions
        expected = closed_form(move, x, given(passes))
        @test agrees(program(copy(x), given(passes)), expected)
        @test agrees(transition!(compiled, (nothing, zero(x)), nothing; inputs=(copy(x), given(passes))), expected)
    end
end

end
