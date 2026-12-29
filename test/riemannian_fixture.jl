# Freeze the two equations from b33fce76 for the before/after comparison.
# Use the same kernels for the metric, target and rest of the trajectory.
@kernel separate_solves!(z; step_size, max_iterations, tolerance) = begin
    half_step = step_size / 2
    q0, p0 = z.position, z.momentum
    # p = p0 - ε/2 ∂H/∂q(q0, p)
    converged = false
    for _ in 0:max_iterations
        p = p0 .- half_step .* z.dH_dq
        residual = maximum(abs.(p .- z.momentum))
        isnan(residual) && return false
        converged = residual <= tolerance
        converged && break
        z.momentum = p
    end
    converged || return false
    # q = q0 + ε/2 (∂H/∂p(q0, p) + ∂H/∂p(q, p))
    v0 = z.velocity
    converged = false
    for _ in 0:max_iterations
        q = q0 .+ half_step .* (v0 .+ z.velocity)
        residual = maximum(abs.(q .- z.position))
        isnan(residual) && return false
        converged = residual <= tolerance
        converged && break
        z.position = q
    end
    converged || return false
    z.momentum = z.momentum .- half_step .* z.dH_dq
    return isfinite(z.logdensity) & all(isfinite.(z.momentum))
end
