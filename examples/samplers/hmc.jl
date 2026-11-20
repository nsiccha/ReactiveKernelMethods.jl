using ReactiveKernelMethods, LinearAlgebra

q = [0.25, -0.5]
draw = [0.5, 0.375]
joint(q, _) = (-dot(q, q) / 2, -q)
sampler = hamiltonian_monte_carlo(joint; position=q, momentum=draw, uniform=0.2,
    step_size=0.125, n_steps=3, cached=joint(q, ()))
native = prepare_julia(sampler)
result = transition!(native)
println(result)
