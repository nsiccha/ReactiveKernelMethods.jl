# Kick, drift, and kick at the new position, for H(q, p) = -logdensity(q) + K(p).
@kernel leapfrog!(z; step_size) = begin
    z.momentum = z.momentum .+ (step_size / 2) .* z.gradient
    z.position = z.position .+ step_size .* z.velocity
    z.momentum = z.momentum .+ (step_size / 2) .* z.gradient
end
