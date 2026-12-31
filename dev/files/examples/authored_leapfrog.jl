using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
using LinearAlgebra: dot

# Unit mass and a standard normal target.
@kernel harmonic_phasepoint(q, p) = begin
    dham_dpos = q
    dham_dmom = p
    energy = (dot(q, q) + dot(p, p)) / 2
end

@kernel leapfrog!(point; dt) = begin
    @. point.p -= (dt / 2) * point.dham_dpos
    @. point.q += dt * point.dham_dmom
    @. point.p -= (dt / 2) * point.dham_dpos
end

@kernel integrate!(point; dt, steps) = begin
    for _ in 1:steps
        leapfrog!(point; dt)
    end
end

function harmonic_trajectory(q, p, dt, steps)
    compile_state_transition(harmonic_phasepoint, integrate!, (; q, p, dt, steps);
        outputs=(:q, :p, :energy))
end

if abspath(PROGRAM_FILE) == @__FILE__
    import ReactiveKernelsJAX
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
