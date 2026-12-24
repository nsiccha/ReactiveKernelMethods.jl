# Targets and helpers that test/lbfgs_method.jl and test/pathfinder_method.jl share. Each includes this file into
# its own module; it is no test file of its own.

# ℓ(θ) = -(θ - m)ᵀP(θ - m) / 2 for control = [P m].
function gaussian(x, control)
    n = length(x)
    residual = x .- view(control, :, n + 1)
    gradient = -(view(control, :, 1:n) * residual)
    dot(residual, gradient) / 2, gradient
end
model(P, m) = hcat(P, m)
spherical(v, m) = model(Matrix(I / v, length(m), length(m)), m)

# The precision of a Gaussian with standard deviations from 0.5 to 2 and the correlations 0.5^|i - j|.
function correlated(n)
    scales = [2.0^(2 * (i - 1) / (n - 1) - 1) for i in 1:n]
    correlation = [0.5^abs(i - j) for i in 1:n, j in 1:n]
    Symmetric(inv(Diagonal(scales) * correlation * Diagonal(scales)))
end

# ℓ(θ) = -θᵀPθ / 2 as a kernel, for the forms that print the target with the method.
@kernel quadratic(x, control) = begin
    value = -dot(x, control * x) / 2
    score = .-(control * x)
    return value, score
end

# The same, finite only where θ₁ > -1. A start drawn from [-2, 2] is drawn again for one stream in four.
@kernel cut_quadratic(x, control) = begin
    inside = -dot(x, control * x) / 2
    value = ifelse(x[1] > -1, inside, oftype(inside, -Inf))
    score = .-(control * x)
    return value, score
end

# What a start that is drawn must be: the `n` uniform numbers of the stream from `counter` on, on [-radius, radius].
uniform_start(key, counter; radius=2.0, n=N) =
    radius .* (2 .* ReactiveKernels.random_uniforms(key, counter, n) .- 1)

# The constructors on a target, which they take in the keyword `value_and_gradient`.
lbfgs(target; settings...) = lbfgs_method(; value_and_gradient=target, settings...)
finite_start(target; settings...) = finite_start_method(; value_and_gradient=target, settings...)
pathfinder(target; settings...) = pathfinder_method(; value_and_gradient=target, settings...)

# A result whose arrays stay when the prepared method runs again.
kept(result) = map(x -> x isa AbstractArray ? copy(x) : x, result)
# The interpreter and compiled Julia, each as a function of the inputs of a call.
ways(method, prepared=prepare_julia(method)) =
    (kwargs -> kept(run!(method; kwargs...)), kwargs -> kept(transition!(prepared; kwargs...)))

# The static schedule, the JAX module and the C++ source and header of a method: the program that was built is
# checked, the method resolves again without a cache flag and with no scratch quantity named, and each front end
# emits the method under its name.
function holds_forms(name, method)
    @test check_program(method) === method
    @test resolve_method(method.method; valid=keys(method.inputs), outputs=method.outputs) isa
        ReactiveKernelMethods.ResolvedMethod
    @test occursin("def transition", jax_source(method))
    @test occursin(String(name), cpp_source(method; name))
    @test occursin(String(name), cpp_header(method; name))
end

const N = 5
const START = [3.0, -1.0, 0.5, 2.0, -4.0]
const MODE = [1.0, 2.0, -3.0, 0.25, 0.0]
