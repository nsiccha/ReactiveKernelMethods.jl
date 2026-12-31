# A chain's position in its own frame and in the frame of the model.
@kernel replica(position, control, to_model, likelihood) = begin
    model_position, log_jacobian = to_model(position, control)
    log_likelihood = likelihood(model_position)
end

# Both positions represent the same model, but each temperature can have
# learned a different centring map. Only the model-frame likelihood enters
# detailed balance. The position crossing the edge enters its new frame.
@kernel _replica_pair(left, right, left_control, right_control, beta_left, beta_right, uniform) = begin
    x = replica(left, left_control, to_model, likelihood)
    y = replica(right, right_control, to_model, likelihood)

    exchange!() = begin
        log_ratio = _from_usable_pair((beta_right - beta_left) * (x.log_likelihood - y.log_likelihood),
            x.log_likelihood, y.log_likelihood, beta_left)
        # Each chain is offered the position of the other, so the larger of the two log likelihoods is asked.
        accepted = log(uniform) < _proposal_log_acceptance(log_ratio, max(x.log_likelihood, y.log_likelihood))
        if accepted
            left, right = from_model(y.model_position, left_control), from_model(x.model_position, right_control)
        end
    end
end

"""
    replica_exchange_pair(likelihood, to_model, from_model; left, right,
                          left_control, right_control, beta_left, beta_right, uniform)

One Metropolis exchange between neighboring inverse temperatures. `likelihood(q)`
is the model-frame log likelihood. `to_model(q, control)` returns a position and its
log Jacobian, and `from_model(q, control)` returns the sampler-frame position.
Only positions move. Supply a fresh uniform variate for each attempted exchange.

An exchange that would give a chain a position with a log likelihood of NaN or
`Inf` is refused. At `beta_left = 0` the left chain samples the prior and can
stand on such a position. Any other chain never leaves it, so the call refuses
it with an `ArgumentError`.

The exchange asks the log likelihood and not its gradient. So it can give a
chain a position with a finite log likelihood and a gradient that is not
finite, which the chain at `beta_left = 0` reaches by itself. A local step that
refuses such a start, as `hamiltonian_monte_carlo` does, would end the run: let
the chain sit out its step there until an exchange takes the position away, as
`ReplicaExchangeBundle` does. That bundle counts each such step as a divergence,
and by default its quorum leaves out a cold chain with divergences at more than
a tenth of its draws (`max_admitted_divergent_fraction`).
"""
function replica_exchange_pair(likelihood, to_model, from_model; left, right,
        left_control=similar(left, 0), right_control=similar(right, 0), beta_left, beta_right, uniform)
    T = eltype(left)
    T in (Float32, Float64) && eltype(right) === T || throw(ArgumentError("positions must share floating precision"))
    length(left) == length(right) || throw(DimensionMismatch("replica positions must have equal length"))
    0 <= beta_left < beta_right <= 1 || throw(ArgumentError("need 0 <= beta_left < beta_right <= 1"))
    inputs = (; left, right, left_control, right_control, beta_left=T(beta_left),
              beta_right=T(beta_right), uniform=_sampler_uniform(T(uniform)))
    hints = (; x_model_position=_LikeEntry(:left, left), x_log_jacobian=zero(T), x_log_likelihood=zero(T),
        from_model=_LikeEntry(:left, left))
    compile_state_transition(_replica_pair, :exchange!, inputs; bindings=(; likelihood, to_model, from_model),
                             hints, outputs=(:left, :right, :accepted, :log_ratio))
end

@kernel _replica_density(prior, likelihood, jacobian, beta) = begin
    density = prior + jacobian + ifelse(iszero(beta), zero(likelihood), beta * likelihood)
end

"""
    write_replica_exchange(directory, T=Float64; runtime_checks = :checkify)

Load the printer first (`using ReactiveKernelsJAX`).

Emit the local HMC, pair exchange and quorum kernels for `ReplicaExchangeBundle`
in the model export's precision. These modules can be shared by exports of the
same precision. Bind model evaluations and centring maps at run time.

`ReplicaExchangeBundle` maps these modules over temperatures and ladders, so
they are written with `runtime_checks = :checkify` (see
`jax_source(::ResolvedMethod)`), as the bundle they run with must be.
"""
function write_replica_exchange(directory, ::Type{T}=Float64; runtime_checks=:checkify) where {T<:Union{Float32,Float64}}
    _need_back_end(:jax, :write_replica_exchange)
    mkpath(directory)
    z, q = zero(T), zeros(T, 1)
    foreign(name) = BlackBoxKernel(name; native=NativeBinding((args...) -> error("bind the model to $name")))
    pair = replica_exchange_pair(foreign(:likelihood), foreign(:to_model), foreign(:from_model);
        left=q, right=q, beta_left=z, beta_right=one(T), uniform=T(0.5))
    local_step = hamiltonian_monte_carlo(foreign(:value_and_gradient); position=q,
        step_size=one(T), n_steps=1, control=T[], cached=(z, q))
    target = PureKernel(_replica_density; have=(:prior, :likelihood, :jacobian, :beta), want=:density,
        types=(prior=T, likelihood=T, jacobian=T, beta=T))
    stream = _stream_kernels(T)
    summary = PureKernel(_chain_summary; have=(:phase, :step_size, :divergences, :count, :estimate,
            :window_step, :previous_window_step),
        want=:summary, types=(phase=Int, step_size=T, divergences=Int, count=Int, estimate=Vector{T},
            window_step=T, previous_window_step=T))
    write(joinpath(directory, "replica_hmc.py"), jax_source(local_step; float_type=T, runtime_checks))
    write(joinpath(directory, "replica_pair.py"), jax_source(pair; float_type=T, runtime_checks))
    # The score's constants go out with its kernels: the runner keeps no copy.
    # They are joined to one string first: `write` of several arguments writes
    # a number as its raw bytes, not as its digits.
    score = CHAIN_SCORE_DEFAULTS
    constants = string("\nDTYPE = \"", T === Float64 ? "float64" : "float32", "\"\n",
        "SCORE = {\"blocks\": ", score.blocks, ", \"min_blocks\": ", score.min_blocks,
        ", \"block_ratio\": ", repr(Float64(score.block_ratio)), ", \"growth_cap\": ",
        repr(Float64(score.growth_cap)), "}\n")
    write(joinpath(directory, "replica_kernels.py"),
        jax_kernels((; target, stream.blocks, stream.mass, summary); runtime_checks) * constants)
    directory
end
