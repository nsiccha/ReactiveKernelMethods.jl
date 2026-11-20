using ReactiveKernelMethods, LinearAlgebra

q = [0.25, -0.5]
draw = [0.5, 0.375]
joint(q, _) = (-dot(q, q) / 2, -q)
function geometry(q, control)
    d = length(q)
    G = Matrix{eltype(q)}(I, d, d) + q*q'
    dG = [(i == k)*q[j] + (j == k)*q[i] for i in 1:d, j in 1:d, k in 1:d]
    G, dG
end
sampler = riemannian_hmc(joint, geometry; position=q, noise=draw, uniform=0.2,
    step_size=0.125, n_steps=3, cached=joint(q, ()))
native = prepare_julia(sampler)
result = transition!(native)
println(result)
