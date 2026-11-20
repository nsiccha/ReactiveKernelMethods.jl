using ReactiveKernelMethods
using LinearAlgebra: dot

# Unit mass and a standard normal target: ∇logπ(q) = -q.
@sampler function harmonic_trajectory(q, p, dt, steps)
    @derived force = -q
    for _ in 1:steps
        p = @. p + (dt / 2) * force
        q = @. q + dt * p
        p = @. p + (dt / 2) * force
    end
    energy = (dot(q, q) + dot(p, p)) / 2
    return q, p, energy
end

if abspath(PROGRAM_FILE) == @__FILE__
    sampler = harmonic_trajectory([0.25, -0.5], [1.0, 0.0], 0.1, 4)
    native = prepare_julia(sampler)
    @show transition!(native)
    dir = isempty(ARGS) ? pwd() : only(ARGS)
    mkpath(dir)
    write(joinpath(dir, "harmonic_trajectory.py"), jax_source(sampler))
    open(joinpath(dir, "harmonic_trajectory.jl"), "w") do io
        Base.show_unquoted(io, julia_expr(native))
        println(io)
    end
end
