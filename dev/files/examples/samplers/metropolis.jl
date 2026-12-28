using ReactiveKernelMethods, LinearAlgebra

q = [0.25, -0.5]
draw = [0.5, 0.375]
joint(q, _) = (-dot(q, q) / 2, -q)
density(q, control) = first(joint(q, control))
sampler = metropolis_hastings(density; position=q, noise=draw, scale=1.0,
    uniform=0.2, cached_logdensity=density(q, ()))
native = prepare_julia(sampler)
result = transition!(native)
println(result)
