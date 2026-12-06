# A NUTS target whose gradient nobody writes: the model is a log density alone,
# and ReactiveKernels' `ad_value_and_gradient_kernel` (RK 0.1.553 and later)
# gives its value and gradient inside the target's body. Each backend's own AD
# supplies the derivative: DifferentiationInterface with Enzyme natively,
# static Enzyme in the emitted C++. An emitted model such as EpiNow2's becomes
# the target of the emitted transition this way (snag portable-nuts-ta-e6ba139e).
#
# `control` is a record of the model's data, here a location vector, degrees of
# freedom and a precision vector: a product of Student-t densities. The
# portable-entry tests include this file in their own modules.
using ReactiveKernels: ad_value_and_gradient_kernel
using DifferentiationInterface: AutoEnzyme
import Enzyme

const StudentControl = NamedTuple{(:location, :dof, :precision),Tuple{Vector{Float64},Float64,Vector{Float64}}}
@kernel student_lp(position::Vector{Float64}, control::StudentControl) = begin
    lp = begin
        s = 0.0
        for i in 1:length(position)
            z = position[i] - control.location[i]
            s -= (control.dof + 1.0) / 2.0 * log(1.0 + control.precision[i] * z * z / control.dof)
        end
        s
    end
end
const STUDENT_VALUE_AND_GRADIENT = ad_value_and_gradient_kernel(student_lp, AutoEnzyme();
    active=:position, want=:lp)
@kernel student_target(position, control) = begin
    vg = STUDENT_VALUE_AND_GRADIENT(position, control)
    logdensity = vg[1]
    gradient = vg[2]
end
const AD_TARGET = PureKernel(student_target; have=(:position, :control), want=(:logdensity, :gradient))

# The closed forms, against which the AD value and gradient are checked.
function student(q, c)
    z = q .- c.location
    (-sum((c.dof + 1) / 2 .* log.(1 .+ c.precision .* z .^ 2 ./ c.dof)),
     -(c.dof + 1) .* c.precision .* z ./ (c.dof .+ c.precision .* z .^ 2))
end
student_control(rng, d) = (location=randn(rng, d), dof=2.0 + 3.0 * rand(rng), precision=0.5 .+ rand(rng, d))
