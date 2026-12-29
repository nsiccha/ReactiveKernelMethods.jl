# Kick, drift, and kick at the new position. A builder holding w = Cᵀp binds
# `leapfrog! = _factor_leapfrog!`. Its phase point provides Cᵀg and C ∇K(w).
# Choose the field names here so an ordinary point has exactly its old reads.
for (step, force, drift) in ((:leapfrog!, :gradient, :velocity),
                             (:_factor_leapfrog!, :pulled_gradient, :pushed_velocity))
    @eval @kernel $step(z; step_size) = begin
        z.momentum = z.momentum .+ (step_size / 2) .* z.$force
        z.position = z.position .+ step_size .* z.$drift
        z.momentum = z.momentum .+ (step_size / 2) .* z.$force
    end
end
