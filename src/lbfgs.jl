# L-BFGS for the maximum of a log density ℓ(θ) with the gradient g(θ) = ∇ℓ(θ).
#
# The text follows the mathematics of
#
# - Liu and Nocedal (1989), "On the limited memory BFGS method for large scale optimization", Mathematical
#   Programming 45: the method, and the gradient test ‖g‖ ≤ ε max(1, ‖θ‖);
# - Nocedal and Wright (2006), "Numerical Optimization", 2nd edition: the two-loop recursion (Algorithm 7.4), the
#   scalar first inverse Hessian (7.20) and the two conditions on a step (3.6);
# - Gilbert and Lemaréchal (1989), "Some numerical experiments with variable-storage quasi-Newton algorithms",
#   Mathematical Programming 45, (4.9): the diagonal first inverse Hessian, as Zhang, Carpenter, Gelman and Vehtari
#   (2022), "Pathfinder: parallel quasi-Newton variational inference", JMLR 23, use it in their Algorithm 3;
# - Lewis and Overton (2013), "Nonsmooth optimization via quasi-Newton methods", Mathematical Programming 141,
#   Algorithm 2.6: the search for a step that meets both conditions by doubling and bisection.
#
# The method maximizes, so a pair is s = θ⁺ - θ with y = g - g⁺: for the function -ℓ that is minimized these are
# the pair of the literature, and sᵀy > 0 where ℓ is concave along the step. H stands for the approximation of
# the inverse of -∇²ℓ that the stored pairs give on a first inverse Hessian. It is never formed: `direction!`
# applies it to the gradient. The first inverse Hessian is the diagonal `scale`, which the newest pair fits by the
# diagonal or by the scalar rule. A path with `scalar_path` takes the scalar of the newest pair, `gauge`, in its
# place and leaves `scale` to the reader of the pairs: Zhang et al. drive the path with the scalar and give the
# Gaussians of Pathfinder the diagonal.

# A start θ ~ Uniform(-r, r)ᴺ, drawn again until ℓ and g are finite there and at most `max_tries` times: the random
# initial values of Stan (Stan Reference Manual, "Initialization", with r = 2 and 100 tries), from which Zhang et
# al. (2022) start their paths. The first try stands before the loop: ℓ and g are then the values of an evaluation
# on every path, also where no later try follows.
@kernel _finite_start(position, control, rng, init_radius, max_tries) = begin
    draw_start!() = begin
        tries += 1
        position = init_radius .* (2 .* rand(rng, length(position)) .- 1)
        logdensity, gradient = target(position, control)
        finite = isfinite(logdensity) & all(isfinite.(gradient))
    end
    finite_start!() = begin
        tries = 0
        draw_start!()
        while !finite & (tries < max_tries)
            draw_start!()
        end
    end
end

# The place in the ring of pairs of the j-th newest one, where the newest pair stands at `newest` and the ring has
# `history_length` places. A function of the module, which the text of every state that reads the pairs calls with
# these three: a state's own function without `!` is a name of that state's text alone.
@traceable _ring_place(newest, j, history_length) = ifelse(newest < j, newest - j + 1 + history_length, newest - j + 1)

# `history_length` is a value of the build, given in `constants`, and no input of a call: the ring's arrays have the
# rows of the build, and a larger number at a call would index past them.
@kernel _lbfgs_path(position, control, history_length, max_iterations, max_trials, first_step,
        sufficient_increase, curvature, gradient_tolerance, relative_tolerance) = begin
    # ℓ and g at the first point.
    first_point!() = begin
        if random_start
            finite_start!()
            evaluations = tries
        else
            logdensity, gradient = target(position, control)
            finite = isfinite(logdensity) & all(isfinite.(gradient))
            evaluations = 1
        end
    end

    # H = I, no pair, and the gradient test at the first point.
    open_path!() = begin
        scale = zero.(position) .+ 1
        if scalar_path
            gauge = one(logdensity)
        end
        shift = zero(position)
        drop = zero(position)
        rate = zero(logdensity)
        pair = (; shift, drop, rate)
        history = Vector{typeof(pair)}(undef, history_length)
        weights = Vector{typeof(rate)}(undef, history_length)
        stored = 0
        newest = 0
        iterations = 0
        found = finite
        flat!()
        converged = finite & flat
        running = finite & !converged & (iterations < max_iterations)
    end

    start!() = begin
        first_point!()
        open_path!()
    end

    # The gradient test ‖g‖ ≤ `gradient_tolerance` max(1, ‖θ‖). With `chain_start` the path runs in the coordinates
    # θ = u / `unit` of the target's point u, and the test takes the size of u: that of θ is huge where a coordinate
    # is narrow and its mode is not zero, and the test would then end the path far from the maximum.
    flat!() = begin
        steep = sqrt(dot(gradient, gradient))
        if chain_start
            at_target = unit .* position
            flat = steep <= gradient_tolerance * max(1, sqrt(dot(at_target, at_target)))
        else
            flat = steep <= gradient_tolerance * max(1, sqrt(dot(position, position)))
        end
    end

    # The direction p = H g by the two-loop recursion. With ρᵢ = 1 / sᵢᵀyᵢ and q = g at first: from the newest pair
    # to the oldest, aᵢ = ρᵢ sᵢᵀq and q ← q - aᵢ yᵢ; then r = diag(α) q, or r = γ q for the scalar γ of a path
    # with `scalar_path`; then from the oldest pair to the newest, r ← r + (aᵢ - ρᵢ yᵢᵀr) sᵢ.
    direction!() = begin
        direction = gradient
        for j in 1:stored
            at = _ring_place(newest, j, history_length)
            kept = history[at]
            weight = kept.rate * dot(kept.shift, direction)
            weights[at] = weight
            direction = direction .- weight .* kept.drop
        end
        if scalar_path
            direction = gauge .* direction
        else
            direction = scale .* direction
        end
        for j in 1:stored
            at = _ring_place(newest, stored - j + 1, history_length)
            kept = history[at]
            weight = weights[at]
            direction = direction .+ (weight - kept.rate * dot(kept.drop, direction)) .* kept.shift
        end
    end

    # A step length t along p at which ℓ has risen enough, ℓ(θ + t p) ≥ ℓ(θ) + c₁ t gᵀp, and the slope has fallen
    # enough, g(θ + t p)ᵀp ≤ c₂ gᵀp. A t that fails the first is too long and bounds the search from above. A t
    # that meets the first and fails the second is too short and bounds it from below. The next t is the middle
    # of the two bounds, and twice the last t while nothing bounds the search from above. A value or a gradient
    # that is not finite fails the first condition. With a pair the first t is 1, the step of the quasi-Newton
    # method itself, which keeps its rate wherever that step meets both conditions (Nocedal and Wright, chapter 3,
    # "Initial step length"). Without a pair H has no scale, and the first t is the one that moves θ by the
    # distance `first_step`.
    search!() = begin
        slope = dot(gradient, direction)
        low = zero(slope)
        high = oftype(slope, Inf)
        trial = ifelse(stored == 0, first_step / sqrt(dot(direction, direction)), one(first_step))
        found = false
        trials = 0
        while !found & (trials < max_trials) & (slope > 0)
            trials += 1
            trial_position = position .+ trial .* direction
            if chain_start
                trial_logdensity, trial_gradient = target(unit .* trial_position, control)
                trial_gradient = unit .* trial_gradient
            else
                trial_logdensity, trial_gradient = target(trial_position, control)
            end
            rises = isfinite(trial_logdensity) & all(isfinite.(trial_gradient)) &
                (trial_logdensity >= logdensity + sufficient_increase * trial * slope)
            found = rises & (dot(trial_gradient, direction) <= curvature * slope)
            high = ifelse(rises, high, trial)
            low = ifelse(rises & !found, trial, low)
            trial = ifelse(found, trial, ifelse(isfinite(high), (low + high) / 2, 2 * trial))
        end
        evaluations += trials
    end

    # The pair (s, y) of the last step takes the place of the oldest one, and the first inverse Hessian diag(α) is
    # fitted to it. With a = yᵀdiag(α)y, b = sᵀy and c = sᵀdiag(α)⁻¹s the diagonal rule is
    # 1 / α⁺ₙ = a / (b αₙ) + yₙ² / b - a sₙ² / (b c αₙ²): the diagonal of the BFGS update of the matrix
    # (a / b) diag(α)⁻¹. Its first and last terms are a / (b αₙ) (1 - sₙ² / (c αₙ)), where sₙ² ≤ c αₙ. Rounding can
    # leave less than zero, whose logarithm Pathfinder takes, so the difference is held at zero. The scalar rule is
    # α⁺ₙ = γ = sᵀy / yᵀy in every coordinate. A pair with sᵀy ≤ 10⁻¹² yᵀy is not kept (Zhang et al., Algorithm 3):
    # with sᵀy ≤ 0 it would make H indefinite, and with a small positive sᵀy badly scaled.
    remember!() = begin
        curve = dot(shift, drop)
        bend = dot(drop, drop)
        if curve > 1e-12 * bend
            if diagonal
                a = dot(drop, scale .* drop)
                c = dot(shift, shift ./ scale)
                scale = 1 ./ (a ./ (curve .* scale) .* max.(1 .- shift .* shift ./ (c .* scale), 0) .+
                    drop .* drop ./ curve)
            else
                scale = zero.(scale) .+ curve / bend
            end
            if scalar_path
                gauge = curve / bend
            end
            rate = 1 / curve
            newest = ifelse(newest == history_length, 1, newest + 1)
            stored = min(stored + 1, history_length)
            history[newest] = (; shift, drop, rate)
            if chain_start
                since_dropped += 1
            end
        else
            if chain_start
                note_dropped!()
            end
        end
    end

    # One iteration from θ along p. The path ends when no step length meets both conditions, when
    # ‖g‖ ≤ `gradient_tolerance` max(1, ‖θ‖), when ℓ rose by at most `relative_tolerance` max(1, |ℓ|), and after
    # `max_iterations` iterations.
    advance!() = begin
        search!()
        if found
            shift = trial .* direction
            drop = gradient .- trial_gradient
            rise = trial_logdensity - logdensity
            position = trial_position
            logdensity = trial_logdensity
            gradient = trial_gradient
            remember!()
            iterations += 1
            flat!()
            converged = flat | (rise <= relative_tolerance * max(1, abs(logdensity)))
        end
        running = found & !converged & (iterations < max_iterations)
    end

    # θ at the end of the path, and p = H g there.
    maximize!() = begin
        start!()
        direction!()
        while running
            advance!()
            direction!()
        end
    end
end

# What the settings of a path, of a start that is drawn and of Pathfinder must hold, each under its name. This is
# the one place that says it. The constructors call it on the keywords they were given, and every call on its
# entry (`_checks_entry`), so a call refuses what the constructor refuses, in the same words. A record holds the
# names that its method has, and a name that it lacks is not asked for. Only numbers are held to these: a value
# that is no number is refused after them, by the constructor's conversion or, at a call, by `_number_as_built`,
# which both ways of running go through.
function _check_settings(x::NamedTuple)
    if haskey(x, :history_length) && x.history_length isa Real
        x.history_length >= 1 || throw(ArgumentError("history_length must be at least one pair"))
    end
    if haskey(x, :max_iterations) && x.max_iterations isa Real
        x.max_iterations >= 0 || throw(ArgumentError("max_iterations must be nonnegative"))
    end
    if haskey(x, :max_trials) && x.max_trials isa Real
        x.max_trials >= 1 || throw(ArgumentError("max_trials must be at least one"))
    end
    if haskey(x, :first_step) && x.first_step isa Real
        isfinite(x.first_step) && x.first_step > 0 ||
            throw(ArgumentError("first_step must be finite and positive"))
    end
    if haskey(x, :curvature) && x.curvature isa Real && x.sufficient_increase isa Real
        0 < x.sufficient_increase < x.curvature < 1 ||
            throw(ArgumentError("the conditions on a step need 0 < sufficient_increase < curvature < 1"))
    end
    if haskey(x, :gradient_tolerance) && x.gradient_tolerance isa Real && x.relative_tolerance isa Real
        x.gradient_tolerance >= 0 && x.relative_tolerance >= 0 ||
            throw(ArgumentError("a tolerance must be nonnegative"))
    end
    if haskey(x, :init_radius) && x.init_radius isa Real
        isfinite(x.init_radius) && x.init_radius > 0 ||
            throw(ArgumentError("init_radius must be finite and positive"))
    end
    if haskey(x, :max_tries) && x.max_tries isa Real
        x.max_tries >= 1 || throw(ArgumentError("max_tries must be at least one"))
    end
    if haskey(x, :n_draws_elbo) && x.n_draws_elbo isa Real
        x.n_draws_elbo >= 1 || throw(ArgumentError("n_draws_elbo must be at least one"))
    end
    if haskey(x, :n_paths) && x.n_paths isa Real
        x.n_paths >= 1 || throw(ArgumentError("n_paths must be at least one"))
    end
    if haskey(x, :max_batches) && x.max_batches isa Real
        x.max_batches >= 1 || throw(ArgumentError("max_batches must be at least one"))
    end
    nothing
end

# Checks and examples that the constructors of a path share. `history_length` is checked here and is no setting of
# a call: the constructors give it in `constants`, since the pairs have the rows of the build in every form.
function _lbfgs_settings(::Type{T}, position, history_length, max_iterations, max_trials, first_step,
        sufficient_increase, curvature, gradient_tolerance, relative_tolerance) where T
    isempty(position) && throw(ArgumentError("a position without coordinates has no maximum to find"))
    _check_settings((; history_length, max_iterations, max_trials, first_step, sufficient_increase, curvature,
        gradient_tolerance, relative_tolerance))
    (; max_iterations=Int(max_iterations), max_trials=Int(max_trials),
        first_step=T(first_step), sufficient_increase=T(sufficient_increase), curvature=T(curvature),
        gradient_tolerance=T(gradient_tolerance), relative_tolerance=T(relative_tolerance))
end

# The constant `diagonal` of the texts, from the setting `first_inverse_hessian` of a builder.
function _first_is_diagonal(first_inverse_hessian::Symbol)
    first_inverse_hessian in (:diagonal, :scalar) ||
        throw(ArgumentError("first_inverse_hessian is :diagonal or :scalar, not $(repr(first_inverse_hessian))"))
    first_inverse_hessian === :diagonal
end

# A stream for the draws of a method, which are 64-bit numbers.
function _check_stream(::Type{T}, rng, purpose) where T
    rng isa NamedTuple{(:key, :counter),Tuple{Int64,Int64}} ||
        throw(ArgumentError("$purpose needs a stream, `rng = random_stream(key)`; a Julia generator goes to " *
            "`transition!(prepared, rng)`"))
    T === Float64 || throw(ArgumentError("a stream draws 64-bit numbers and the position is $T"))
    nothing
end

# The entry and the states of the start: the given position, or a uniform draw around zero from the stream `rng`.
function _lbfgs_start(position::Vector{T}, rng, init_radius, max_tries) where T
    isnothing(init_radius) && return (;), (), (; random_start=false)
    _check_stream(T, rng, "a start that is drawn")
    _check_settings((; init_radius, max_tries))
    (; rng, init_radius=T(init_radius), max_tries=Int(max_tries)), (_finite_start,), (; random_start=true)
end

# The names of the settings among these inputs of a build: every one but the stream.
_settings_of(inputs::NamedTuple...) = filter(!=(:rng), keys(merge(inputs...)))

const _LBFGS_OUTPUTS = (:position, :logdensity, :gradient, :direction, :converged, :iterations, :evaluations,
    :finite)

"""
    lbfgs_method(; logdensity, ad_backend, position, ...)
    lbfgs_method(; value_and_gradient, position, control = (), history_length = 6, max_iterations = 1000,
                 first_inverse_hessian = :diagonal, first_step = 1, sufficient_increase = 1e-4, curvature = 0.9,
                 max_trials = 64, gradient_tolerance = sqrt(eps), relative_tolerance = 100eps,
                 rng = nothing, init_radius = nothing, max_tries = 100)

The maximum of a log density by L-BFGS as a `SamplerTransition`: one text that `run!` interprets, `prepare_julia`
compiles, `jax_source` emits as a JAX module and `cpp_source` with `cpp_header` as C++.
`value_and_gradient(position, control)` returns the log density and its gradient, as it does for
[`hamiltonian_monte_carlo`](@ref), and a JAX module takes its implementation with
`module.bind(value_and_gradient = ...)`. `position` is the example and the default start. The settings are inputs
of the transition, so a call can change them without a new build; `history_length` and `first_inverse_hessian`
are fixed when the method is built. They are no inputs of `run!` and `transition!`, which refuse `history_length`
at a call by name, nor of the JAX module and the C++ entry, whose texts hold the number of pairs as a number: the
pairs are stored in arrays that have the rows of the build. `run!` and `transition!` hold a setting of a call to
what this constructor asks of it, and refuse it in the same words; they convert it as this constructor does, so
`first_step = 1` is taken by a method for `Float64` as for `Float32`. The JAX module and the C++ source take the
numbers they are given.
The number of coordinates is fixed when the method is built as well: `run!` and `transition!` refuse a `position`
of another length with a `DimensionMismatch` that names it. `control` is not held to the build: the method only
hands it to the target, the interpreter takes one of any size, and
`prepare_julia(method; data = (:control,))` lets each compiled call give a control of another length.

To have the method take the gradient, give a `logdensity` kernel and `ad_backend` in place of
`value_and_gradient`, as for [`hamiltonian_monte_carlo`](@ref). The model's data go in `control`.

The results are `position`, `logdensity` and `gradient` at the end of the path, `direction`, `converged`,
`iterations`, `evaluations`, the number of calls of `value_and_gradient`, and `finite`, which is false where the
path had no start with a finite value and gradient. `direction` is the inverse Hessian approximation of the stored
pairs applied to the gradient, so `position .+ direction` is the quasi-Newton estimate of the maximum from the
last point.

- **Direction.** The two-loop recursion of Nocedal and Wright (2006, Algorithm 7.4) over the last
  `history_length` pairs of a step and the fall of the gradient along it. The pairs are a ring of `history_length`
  stored entries with a count of the live ones.
- **First inverse Hessian.** `:diagonal` is the diagonal update of Gilbert and Lemaréchal (1989), as in Algorithm 3
  of Zhang et al. (2022); `:scalar` is `sᵀy / yᵀy` of the newest pair (Nocedal and Wright (7.20)).
- **Step length.** The first length that meets the sufficient-increase condition with the constant
  `sufficient_increase` and the curvature condition with the constant `curvature` (Nocedal and Wright (3.6)),
  found by doubling and bisection (Lewis and Overton 2013, Algorithm 2.6) in at most `max_trials` trials. The
  first trial is the quasi-Newton step itself, the length 1. Before the first pair the direction is the gradient,
  and the first trial moves the position by the distance `first_step`. A value or gradient that is not finite
  counts as too long a step.
- **End.** The path ends when the norm of the gradient is at most `gradient_tolerance * max(1, norm(position))`
  (Liu and Nocedal 1989), when the log density rose by at most `relative_tolerance * max(1, abs(logdensity))`,
  when no step length met both conditions, or after `max_iterations` iterations. `converged` is true for the first
  two. A start at which the value or the gradient is not finite ends the path before its first iteration, with
  `finite` and `converged` false and the gradient there as `direction`.
- **Start.** With `init_radius = r` and a stream `rng = random_stream(key)` the start is drawn uniformly from
  `[-r, r]` in every coordinate, again until value and gradient are finite and at most `max_tries` times
  ([`finite_start_method`](@ref)); the result then also holds `tries` and the stream `rng` after the draws, and
  `finite` is false when no try was. A call takes its stream as `rng = random_stream(key)` or one key from a Julia
  generator, `transition!(prepared, generator)`. Without `init_radius` the path starts at `position` and the
  method draws nothing: a call with a generator is refused, in words that say so.

    ascent = lbfgs_method(; value_and_gradient, position)
    prepared = prepare_julia(ascent)
    best = transition!(prepared; position = start)

A prepared call lends its result arrays: `transition!` writes them into one of two buffers in turn, so the second
call after it overwrites them. Copy what you keep of several paths, as
`[deepcopy(transition!(prepared; position = start)) for start in starts]`. No result of a prepared call holds an
array that the call was given. `run!` has no such buffers and copies no input: a path without an iteration returns
as `position` the very array it was given, or the method's own where the call gave none.

The element type of `position` is `Float64` or `Float32`. A start that is drawn needs `Float64`.
"""
function lbfgs_method(; value_and_gradient=nothing, logdensity=nothing, ad_backend=nothing,
        position::AbstractVector{T}, control=(), history_length::Integer=6,
        max_iterations::Integer=1000, first_inverse_hessian::Symbol=:diagonal, first_step=1,
        sufficient_increase=1e-4, curvature=0.9, max_trials::Integer=64,
        gradient_tolerance=sqrt(eps(eltype(position))), relative_tolerance=100eps(eltype(position)), rng=nothing,
        init_radius=nothing, max_tries::Integer=100) where {T<:Union{Float32,Float64}}
    joint = _method_target("lbfgs_method", value_and_gradient, logdensity, ad_backend, T, typeof(control))
    q = Vector{T}(position)
    settings = _lbfgs_settings(T, q, history_length, max_iterations, max_trials, first_step, sufficient_increase,
        curvature, gradient_tolerance, relative_tolerance)
    diagonal = _first_is_diagonal(first_inverse_hessian)
    isnothing(rng) || !isnothing(init_radius) ||
        throw(ArgumentError("`rng` is the stream of a start that is drawn; give `init_radius` with it"))
    start, starts, drawn = _lbfgs_start(q, rng, init_radius, max_tries)
    ascent = compile_state_transition((_lbfgs_path, starts...), :maximize!,
        (; position=q, control, settings..., start...);
        bindings=(; target=_sampler_binding(:value_and_gradient, joint)),
        constants=(; diagonal, scalar_path=false, chain_start=false,
            history_length=Int(history_length), drawn...),
        hints=(; target=_LikeEntry(:position, (zero(T), q))),
        outputs=drawn.random_start ? (_LBFGS_OUTPUTS..., :tries, :rng) : _LBFGS_OUTPUTS)
    # A call is held to what this constructor asks of its settings. A path whose start is drawn takes its stream's
    # key from a Julia generator at the call.
    ascent = _checks_entry(ascent, _check_settings; sized=(:position,), numbers=_settings_of(settings, start))
    drawn.random_start ? draws_from(ascent, :rng) : _refuses_generator(ascent, "this `lbfgs_method` was built " *
        "without `init_radius`, so it draws no start and takes no Julia generator; call it without one, or build " *
        "it with `init_radius` and `rng = random_stream(key)` for a start that is drawn")
end

"""
    finite_start_method(; logdensity, ad_backend, position, rng, ...)
    finite_start_method(; value_and_gradient, position, rng, control = (), init_radius = 2, max_tries = 100)

A start for an optimizer or a sampler as a `SamplerTransition`: `position` drawn uniformly from
`[-init_radius, init_radius]` in every coordinate, again until the log density and its gradient are finite there,
and at most `max_tries` times. These are Stan's random initial values (Stan Reference Manual, "Initialization").
`position` gives the number of coordinates, and `rng = random_stream(key)` is the stream of the draws. A call
takes its stream as `rng = random_stream(key)` or one key from a Julia generator,
`transition!(prepared, generator)`.

To have the method take the gradient, give a `logdensity` kernel and `ad_backend` in place of
`value_and_gradient`, as for [`hamiltonian_monte_carlo`](@ref). The model's data go in `control`.

The results are `position`, `logdensity`, `gradient`, `finite`, `tries` and the stream `rng` after the draws. A
prepared call lends its arrays, as that of [`lbfgs_method`](@ref) does.
`finite` is false when no try gave finite values; `position` is then the last try. `init_radius` and `max_tries`
are inputs of the transition, and `run!` and `transition!` refuse at a call the values that this constructor
refuses, and a `position` of another length than the build's.
"""
function finite_start_method(; value_and_gradient=nothing, logdensity=nothing, ad_backend=nothing,
        position::AbstractVector{Float64}, rng, control=(),
        init_radius=2, max_tries::Integer=100)
    joint = _method_target("finite_start_method", value_and_gradient, logdensity, ad_backend,
        Float64, typeof(control))
    q = Vector{Float64}(position)
    isempty(q) && throw(ArgumentError("a position without coordinates has no start to draw"))
    isnothing(init_radius) && throw(ArgumentError("init_radius is a number, the half width of the start"))
    start, starts, _ = _lbfgs_start(q, rng, init_radius, max_tries)
    drawn = compile_state_transition(starts, :finite_start!, (; position=q, control, start...);
        bindings=(; target=_sampler_binding(:value_and_gradient, joint)),
        hints=(; target=_LikeEntry(:position, (0.0, q))), outputs=(:position, :logdensity, :gradient, :finite, :tries, :rng))
    draws_from(_checks_entry(drawn, _check_settings; sized=(:position,), numbers=_settings_of(start)), :rng)
end
